"""Durable per-attempt reservations. Never resend a possibly billed request."""

import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from ..answer import strict_json
from ..chat import ChatCompletions
from ..guard import GuardedModel
from ..models import ModelClient, ModelConfig, sensitive
from ..offline import MockModel
from ..ollama import VERSION, Ollama, profile
from ..runner import canonical, digest, execute
from ..trace import recorded_reply, replay_trace
from .design import Job, included, models_for, pair_plan, seeds, study_id


@contextmanager
def journal(directory: Path, cfg, phase, *, create=False):
    """Use one private directory per study phase. Reporting is read-only."""
    path = directory / "observations.sqlite3"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("expected a private journal")
    mode = "rw" if create else "ro"
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)
    ) as db:
        binding = digest([phase, study_id(cfg)])
        if create:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS study (
                    id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    job TEXT PRIMARY KEY, run_id TEXT NOT NULL, checksum TEXT
                );
                CREATE TABLE IF NOT EXISTS calls (
                    job TEXT, position INTEGER, fingerprint TEXT NOT NULL,
                    reply TEXT, checksum TEXT, PRIMARY KEY(job, position)
                );
            """)
            with db:
                db.execute("INSERT OR IGNORE INTO study VALUES (1, ?)", (binding,))
        if db.execute("SELECT binding FROM study").fetchall() != [(binding,)]:
            raise ValueError("journal belongs to a different study or phase")
        if db.execute("SELECT 1 FROM calls WHERE reply IS NULL LIMIT 1").fetchone():
            raise ValueError("unresolved call, reconcile before resuming")
        yield db


def _observe(db, key, pos, config, messages, invoke):
    fingerprint = digest([key, pos, asdict(config), [asdict(m) for m in messages]])
    saved = db.execute(
        "SELECT fingerprint, reply, checksum FROM calls WHERE job=? AND position=?",
        (key, pos),
    ).fetchone()
    if saved:
        previous, data, checksum = saved
        if (
            not data
            or previous != fingerprint
            or digest([previous, data]) != checksum
            or sensitive(data)
        ):
            raise ValueError("unresolved or inconsistent observation")
        return recorded_reply(strict_json(data), config)
    if invoke is None:
        raise ValueError("missing observation")
    # Commit BEFORE dispatch. A crash or disk error leaves an unresolved row.
    # The unique key also prevents a concurrent worker from sending this call.
    with db:
        db.execute(
            "INSERT INTO calls VALUES (?, ?, ?, NULL, NULL)", (key, pos, fingerprint)
        )
    reply = invoke(messages)
    data = canonical(reply)
    if sensitive(data):
        raise ValueError("unsafe observation")
    with db:
        db.execute(
            "UPDATE calls SET reply=?, checksum=? WHERE job=? AND position=?",
            (data, digest([fingerprint, data]), key, pos),
        )
    return reply


def collect_pair(db, cfg, job: Job, adapter=None):
    """Replay a complete pair, or continue from the last committed M4 reply.

    The caller owns authorization and budget admission. No adapter is created
    on the reporting path. Local collection cannot instantiate a cloud client.
    """
    binding = db.execute("SELECT binding FROM study").fetchone()
    pool = seeds(cfg, job.phase)
    cell = cfg["cells"][job.cell]
    if (
        binding != (digest([job.phase, study_id(cfg)]),)
        or job.model not in models_for(cfg, job.phase)
        or job.seed not in pool
        or not included(cfg, job.phase, pool.index(job.seed), cell)
        or job.plan != pair_plan(cell, job.seed)
    ):
        raise ValueError("unexpected job")
    config = ModelConfig(name=job.model, **cfg["settings"])
    kind = MockModel if job.phase == "demo" else ChatCompletions
    metadata = {}
    if cfg["version"] == VERSION:
        kind = Ollama
        metadata = profile(cfg, job.model)
        if adapter is not None and (
            job.phase not in ("compat", "pilot")
            or type(adapter) is not Ollama
            or adapter.metadata != metadata
        ):
            raise ValueError("local model identity mismatch")
    public = {"adapter": kind.__name__, **asdict(config), **metadata}
    key = job.key
    invoke = None
    if adapter is not None:
        actual = asdict(adapter.config)
        if (
            kind is ChatCompletions
            and actual["endpoint"] == "https://api.openai.com/v1/chat/completions"
        ):
            actual["endpoint"] = None
        if type(adapter) is not kind or actual != asdict(config) or config.retries:
            raise ValueError("unexpected adapter or parameters")
        invoke = ModelClient(GuardedModel(adapter)).invoke
        with db:
            db.execute(
                "INSERT OR IGNORE INTO runs VALUES (?, ?, NULL)", (key, uuid4().hex)
            )
    state = db.execute(
        "SELECT run_id, checksum FROM runs WHERE job=?", (key,)
    ).fetchone()
    if not state or (not state[1] and invoke is None):
        raise ValueError("incomplete study")
    run_id, checksum = state
    position = 0

    def observed(messages):
        nonlocal position
        position += 1
        return _observe(
            db, key, position, config, messages, None if checksum else invoke
        )

    trace = execute(job.plan, public, observed, run_id)
    if metadata:
        replay_trace(trace)
    count = db.execute("SELECT count(*) FROM calls WHERE job=?", (key,)).fetchone()[0]
    if position != count or (checksum and checksum != trace["checksum"]):
        raise ValueError("trace does not match collected data")
    if not checksum:
        with db:
            db.execute(
                "UPDATE runs SET checksum=? WHERE job=?", (trace["checksum"], key)
            )
    return trace
