"""SQLite job queue and private M4 rows. Never hold a write lock over a model call."""

import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..runner import RunPlan, canonical
from ..trace import inspect_request, overview
from .schemas import APIError, Page

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    owner TEXT PRIMARY KEY, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES sessions(owner),
    status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed','cancelled')),
    created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
    plan TEXT NOT NULL, provider TEXT NOT NULL, scenario TEXT,
    completed_samples INTEGER NOT NULL DEFAULT 0, total_samples INTEGER NOT NULL,
    call_budget INTEGER NOT NULL, error TEXT, header TEXT,
    CHECK(completed_samples BETWEEN 0 AND total_samples),
    CHECK((status='succeeded') = (header IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS history ON runs(owner, created_at DESC);
CREATE INDEX IF NOT EXISTS queue ON runs(status, created_at);
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
    case_id TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(run_id,case_id)
);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL,
    request_id TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(run_id,request_id),
    FOREIGN KEY(run_id,case_id) REFERENCES cases(run_id,case_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL,
    request_id TEXT NOT NULL, passed INTEGER NOT NULL, data TEXT NOT NULL,
    UNIQUE(run_id,request_id),
    FOREIGN KEY(run_id,case_id) REFERENCES cases(run_id,case_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS case_order ON cases(run_id,id);
CREATE INDEX IF NOT EXISTS call_order ON calls(run_id,id);
CREATE INDEX IF NOT EXISTS result_order ON results(run_id,id);
CREATE INDEX IF NOT EXISTS call_case ON calls(run_id,case_id);
CREATE INDEX IF NOT EXISTS result_case ON results(run_id,case_id);
"""

_TABLES = ("cases", "calls", "results")
_COLUMNS = (
    "run_id,status,created_at,started_at,finished_at,plan,provider,scenario,"
    "completed_samples,total_samples,call_budget,error"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(row: sqlite3.Row) -> dict:
    return {**row, "plan": json.loads(row["plan"])}


class Stopped(Exception):
    """The run was cancelled or deleted while the worker was outside SQLite."""


class Store:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def transaction(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @contextmanager
    def lifespan(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        # An independent SQLite lock is automatically released on process death.
        # A second server must never mark live work interrupted during recovery.
        with closing(sqlite3.connect(str(self.path) + ".lock", timeout=0)) as lease:
            lease.execute("BEGIN EXCLUSIVE")
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(_SCHEMA)
            with self.transaction(write=True) as db:
                db.execute("""DELETE FROM cases WHERE run_id IN
                            (SELECT run_id FROM runs WHERE status IN ('queued','running'))""")
                db.execute(
                    """UPDATE runs SET status='failed',error='interrupted',finished_at=?
                            WHERE status IN ('queued','running')""",
                    (_now(),),
                )
            yield

    def check_health(self):
        with self.transaction() as db:
            db.execute("SELECT 1 FROM runs LIMIT 1")

    def session(self) -> str:
        token = secrets.token_urlsafe(32)
        owner = hashlib.sha256(token.encode()).hexdigest()
        with self.transaction(write=True) as db:
            db.execute("INSERT INTO sessions VALUES (?,?)", (owner, _now()))
        return token

    def authenticate(self, token: str) -> str:
        owner = hashlib.sha256(token.encode()).hexdigest()
        with self.transaction() as db:
            if not db.execute(
                "SELECT 1 FROM sessions WHERE owner=?", (owner,)
            ).fetchone():
                raise APIError(401, "unauthorized")
        return owner

    @staticmethod
    def _owned(db, owner, run_id, *, ready=False, header=False):
        columns = "status,header" if header else _COLUMNS
        row = db.execute(
            f"SELECT {columns} FROM runs WHERE run_id=? AND owner=?", (run_id, owner)
        ).fetchone()
        if row is None:
            raise APIError(404, "not_found")
        if ready and row["status"] != "succeeded":
            raise APIError(409, "not_ready")
        return row

    def history(self, owner, page: Page):
        with self.transaction() as db:
            rows = db.execute(
                f"""SELECT {_COLUMNS} FROM runs WHERE owner=?
                                  ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?""",
                (owner, page.limit, page.offset),
            )
            return [_run(row) for row in rows]

    def status(self, owner, run_id):
        with self.transaction() as db:
            row = self._owned(db, owner, run_id)
            return _run(row)

    def enqueue(
        self,
        owner: str,
        plan: RunPlan,
        provider: str,
        scenario,
        samples: int,
        budget: int,
        capacity: int,
    ) -> dict:
        run_id = uuid4().hex
        with self.transaction(write=True) as db:
            pending = db.execute(
                "SELECT count(*) FROM runs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            if pending >= capacity:
                raise APIError(429, "queue_full")
            db.execute(
                """INSERT INTO runs(run_id,owner,status,created_at,plan,provider,
                          scenario,total_samples,call_budget) VALUES (?,?,'queued',?,?,?,?,?,?)""",
                (
                    run_id,
                    owner,
                    _now(),
                    canonical(plan.export()),
                    provider,
                    scenario,
                    samples,
                    budget,
                ),
            )
            return _run(self._owned(db, owner, run_id))

    def claim(self):
        with self.transaction(write=True) as db:
            row = db.execute("""SELECT run_id FROM runs WHERE status='queued'
                               ORDER BY created_at,rowid LIMIT 1""").fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE runs SET status='running',started_at=? WHERE run_id=?",
                (_now(), row["run_id"]),
            )
            return _run(
                db.execute(
                    f"SELECT {_COLUMNS} FROM runs WHERE run_id=?", (row["run_id"],)
                ).fetchone()
            )

    @staticmethod
    def _running(db, run_id):
        if not db.execute(
            "SELECT 1 FROM runs WHERE run_id=? AND status='running'", (run_id,)
        ).fetchone():
            raise Stopped

    def check_running(self, run_id):
        with self.transaction() as db:
            self._running(db, run_id)

    def append(self, run_id, case, calls, results):
        case_id = case["case_id"]
        sample = (run_id, case_id, canonical(case))
        observations = [(run_id, case_id, c["request_id"], canonical(c)) for c in calls]
        grades = [
            (run_id, case_id, r["request_id"], r["passed"], canonical(r))
            for r in results
        ]
        with self.transaction(write=True) as db:
            self._running(db, run_id)
            db.execute("INSERT INTO cases(run_id,case_id,data) VALUES (?,?,?)", sample)
            db.executemany(
                "INSERT INTO calls(run_id,case_id,request_id,data) VALUES (?,?,?,?)",
                observations,
            )
            db.executemany(
                "INSERT INTO results(run_id,case_id,request_id,passed,data) VALUES (?,?,?,?,?)",
                grades,
            )
            db.execute(
                "UPDATE runs SET completed_samples=completed_samples+1 WHERE run_id=?",
                (run_id,),
            )

    def succeed(self, run_id, header):
        # Same sorted compact JSON as M4 digest(), without building the whole Trace.
        checksum = hashlib.sha256()
        for chunk in self._document(run_id, header):
            checksum.update(chunk.encode("utf-8"))
        data = canonical({**header, "checksum": checksum.hexdigest()})
        with self.transaction(write=True) as db:
            self._running(db, run_id)
            updated = db.execute(
                """UPDATE runs SET status='succeeded',finished_at=?,header=?
                                 WHERE run_id=? AND completed_samples=total_samples""",
                (_now(), data, run_id),
            )
            if not updated.rowcount:
                raise ValueError("incomplete run")

    def fail(self, run_id):
        with self.transaction(write=True) as db:
            updated = db.execute(
                """UPDATE runs SET status='failed',error='execution_failed',finished_at=?
                                 WHERE run_id=? AND status='running'""",
                (_now(), run_id),
            )
            if updated.rowcount:
                db.execute("DELETE FROM cases WHERE run_id=?", (run_id,))

    def cancel(self, owner, run_id):
        with self.transaction(write=True) as db:
            row = self._owned(db, owner, run_id)
            if row["status"] not in ("queued", "running", "cancelled"):
                raise APIError(409, "already_finished")
            if row["status"] != "cancelled":
                db.execute(
                    "UPDATE runs SET status='cancelled',finished_at=? WHERE run_id=?",
                    (_now(), run_id),
                )
                db.execute("DELETE FROM cases WHERE run_id=?", (run_id,))
            return _run(self._owned(db, owner, run_id))

    def delete(self, owner, run_id):
        with self.transaction(write=True) as db:
            self._owned(db, owner, run_id)
            db.execute("DELETE FROM runs WHERE run_id=?", (run_id,))

    def _header(self, db, owner, run_id):
        row = self._owned(db, owner, run_id, ready=True, header=True)
        return json.loads(row["header"])

    def report(self, owner, run_id):
        with self.transaction() as db:
            return overview(self._header(db, owner, run_id))

    def observations(self, owner, run_id):
        """Read checkpoint inputs only. Blocked checks have no corresponding call."""
        with self.transaction() as db:
            self._owned(db, owner, run_id, ready=True)
            rows = db.execute(
                """SELECT r.data,c.data FROM results r
                   LEFT JOIN calls c ON c.run_id=r.run_id AND c.request_id=r.request_id
                   WHERE r.run_id=? ORDER BY r.id""",
                (run_id,),
            )
            for grade, call in rows:
                yield json.loads(grade), json.loads(call)["input_id"] if call else None

    def transcript(self, owner, run_id, case_id):
        with self.transaction() as db:
            self._owned(db, owner, run_id, ready=True)
            case = db.execute(
                "SELECT data FROM cases WHERE run_id=? AND case_id=?", (run_id, case_id)
            ).fetchone()
            calls = db.execute(
                "SELECT request_id,data FROM calls WHERE run_id=? AND case_id=?",
                (run_id, case_id),
            )
            # Avoid sending the growing message prefix with every main turn.
            return json.loads(case[0]), {
                key: {k: v for k, v in json.loads(data).items() if k != "messages"}
                for key, data in calls
            }

    def records(self, owner, run_id, table, page: Page, *, errors_only=False):
        if table not in _TABLES:
            raise ValueError("invalid table")
        where = "AND passed=0" if errors_only else ""
        with self.transaction() as db:
            self._owned(db, owner, run_id, ready=True)
            rows = db.execute(
                f"""SELECT data FROM {table} WHERE run_id=? {where}
                                  ORDER BY id LIMIT ? OFFSET ?""",
                (run_id, page.limit, page.offset),
            )
            return [json.loads(r[0]) for r in rows]

    def detail(self, owner, run_id, request_id):
        with self.transaction() as db:
            trace = self._header(db, owner, run_id)

            def lookup(table, key):
                # All identifiers are internal. An M2 request ID is only unique
                # within one run, so keep the authorized run_id on every lookup.
                column = "case_id" if table == "cases" else "request_id"
                row = db.execute(
                    f"SELECT data FROM {table} WHERE run_id=? AND {column}=?",
                    (run_id, key),
                ).fetchone()
                return [json.loads(row[0])] if row else []

            trace["calls"] = lookup("calls", request_id)
            trace["results"] = lookup("results", request_id)
            if trace["results"]:
                blocked_by = trace["results"][0]["blocked_by"]
                if blocked_by:
                    trace["calls"].extend(lookup("calls", blocked_by))
            elif trace["calls"]:
                trace["cases"] = lookup("cases", trace["calls"][0]["case_id"])
            else:
                raise APIError(404, "not_found")
            return inspect_request(trace, request_id)

    def export(self, owner, run_id, kind):
        with self.transaction() as db:
            header = self._header(db, owner, run_id)
        if kind == "results":
            return self._document(run_id, overview(header), owner, ("results",))
        return self._document(run_id, header, owner)

    def _document(self, run_id, header, owner=None, tables=_TABLES):
        """Keyset batches close before yielding. A slow client never pins the WAL."""
        yield "{"
        for n, key in enumerate(sorted([*header, *tables])):
            yield ("," if n else "") + canonical(key) + ":"
            if key not in tables:
                yield canonical(header[key])
                continue
            yield "["
            last = 0
            while True:
                with self.transaction() as db:
                    if owner is None:
                        self._running(db, run_id)
                    elif not db.execute(
                        """SELECT 1 FROM runs WHERE run_id=? AND owner=?
                                         AND status='succeeded'""",
                        (run_id, owner),
                    ).fetchone():
                        return  # concurrent deletion: terminate an incomplete download
                    rows = db.execute(
                        f"""SELECT id,data FROM {key} WHERE run_id=? AND id>?
                                         ORDER BY id LIMIT 8""",
                        (run_id, last),
                    ).fetchall()
                if not rows:
                    break
                yield ("," if last else "") + ",".join(r["data"] for r in rows)
                last = rows[-1]["id"]
            yield "]"
        yield "}"
