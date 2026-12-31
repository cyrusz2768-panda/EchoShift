"""Collect the two registered local phases or reproduce the pilot without a server."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

from ..models import KEY_ENV, ModelError
from ..ollama import VERSION, Ollama
from ..trace import SafeParser, load_trace, save_trace
from .__main__ import render
from .analysis import report
from .design import LOCAL_CONFIG, jobs, load_config
from .figures import export_counts, figure
from .forecast import project
from .journal import collect_pair, journal

ROOT = Path("traces") / VERSION


def swap_mib():
    if sys.platform == "darwin":
        line = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True, env={}
        )
        match = re.search(r"used\s*=\s*([\d.]+)M", line)
        if match:
            return float(match[1])
    return None


def trace_file(path, trace):
    target = path / (trace["run_id"] + ".trace.json")
    if not target.exists():
        save_trace(trace, target)
    if load_trace(target) != trace:
        raise ValueError("trace mismatch")
    return target


def check_compat(cfg, root):
    with journal(root / "compat", cfg, "compat") as db:
        for job in jobs(cfg, "compat"):
            trace = collect_pair(db, cfg, job)
            # Check transport, persistence and grading, never select on accuracy.
            if (
                trace["summary"]["call_errors"]
                or len(trace["calls"]) != 2
                or sum(trace["summary"]["outcomes"].values()) != 2
                or any(not c["raw_answer"] for c in trace["calls"])
            ):
                raise ValueError("compatibility check failed")
            trace_file(root / "compat", trace)


def collect(cfg, phase, root=ROOT):
    if cfg["version"] != VERSION or phase not in ("compat", "pilot"):
        raise ValueError("expected a local feasibility run")
    if phase == "pilot":
        check_compat(cfg, root)
    path = root / phase
    with (
        journal(path, cfg, phase, create=True) as db,
        (path / "sessions.jsonl").open("a", encoding="utf-8") as stream,
    ):
        start = time.monotonic()
        before = swap_mib()
        for name, block in groupby(jobs(cfg, phase), key=lambda j: j.model):
            adapter = None
            then = time.monotonic()
            stamp = datetime.now(timezone.utc).isoformat()
            samples = []
            try:
                for job in block:
                    complete = db.execute(
                        "SELECT 1 FROM runs WHERE job=? AND checksum IS NOT NULL",
                        (job.key,),
                    ).fetchone()
                    if not complete:
                        current = swap_mib()
                        samples.append(current)
                        if (
                            current is not None
                            and before is not None
                            and current - before > 1024
                        ):
                            raise ValueError("swap increased by over 1 GiB")
                        if adapter is None:
                            candidate = Ollama(cfg, name)
                            candidate.verify()
                            adapter = candidate
                    trace = collect_pair(db, cfg, job, None if complete else adapter)
                    trace_file(path, trace)
                    summary = trace["summary"]
                    print(
                        job.key,
                        summary["calls"],
                        summary["outcomes"],
                        "replayed" if complete else "saved",
                        flush=True,
                    )
                    if summary["call_errors"] and not complete:
                        raise ValueError(
                            "check recorded model failure before continuing"
                        )
            finally:
                if adapter is not None:
                    try:
                        samples.append(swap_mib())
                    finally:
                        adapter.unload()
                    info = {
                        "model": name,
                        "started_utc": stamp,
                        "swap_mib": samples,
                        "swap_before": before,
                        "swap_after": swap_mib(),
                        "wall_s": round(time.monotonic() - then, 3),
                    }
                    stream.write(json.dumps(info) + "\n")
                    stream.flush()
                    print(info, flush=True)
        print("elapsed_s", round(time.monotonic() - start, 3))
    if phase == "compat":
        check_compat(cfg, root)


def analyze(cfg, root=ROOT):
    path = root / "pilot"
    with journal(path, cfg, "pilot") as db:
        data = report(db, cfg, "pilot")
        for model, arm in data["models"].items():
            calls = []
            seconds = {}
            for job in jobs(cfg, "pilot"):
                if job.model != model:
                    continue
                trace = collect_pair(db, cfg, job)
                trace_file(path, trace)
                calls.extend(trace["calls"])
                seconds[job.cell] = sum(c["elapsed_ms"] for c in trace["calls"]) / 1000
            observed = [c["runtime"] for c in calls if "runtime" in c]
            arm["telemetry"] = {
                "pairs_seconds": seconds,
                "mean_ms": sum(c["elapsed_ms"] for c in calls) / len(calls),
                "stop_reasons": Counter(c["finish_reason"] or "unknown" for c in calls),
                "observed_calls": len(observed),
                "max_tokens_per_call": max(
                    (c["usage"]["total_tokens"] for c in calls if c["usage"]),
                    default=None,
                ),
                "peak_bytes": max((r["size"] for r in observed), default=None),
                "peak_vram_bytes": max(
                    (r["size_vram"] for r in observed), default=None
                ),
                "duration_ns": {
                    k: sum(r[k] for r in observed) if observed else None
                    for k in (
                        "total_duration",
                        "eval_duration",
                        "prompt_eval_duration",
                        "load_duration",
                    )
                },
            }
    (path / "summary.json").write_text(render(data), encoding="utf-8")
    (path / "figure.svg").write_text(figure(data, cfg), encoding="utf-8")
    with (path / "counts.csv").open("w", encoding="utf-8", newline="") as stream:
        export_counts(data, stream)
    size = (path / "observations.sqlite3").stat().st_size + sum(
        p.stat().st_size for p in path.glob("*.trace.json")
    )
    public = {
        "protocol": VERSION,
        "phase": "pilot",
        "inference": False,
        "study_id": data["study_id"],
        "seeds": cfg["pilot_seeds"],
        "primary": data["primary"],
        "storage_bytes": size,
        "models": {
            name: {
                k: arm[k]
                for k in (
                    "calls",
                    "call_errors",
                    "usage",
                    "version_checks",
                    "baseline",
                    "all_conditions",
                    "telemetry",
                    "contrasts",
                )
            }
            for name, arm in data["models"].items()
        },
    }
    if all(m["telemetry"]["observed_calls"] == 40 for m in data["models"].values()):
        public["plans"] = project(data, size)
    (path / "pilot.json").write_text(render(public), encoding="utf-8")
    print(path, "summary.json / counts.csv / figure.svg")
    return data


def main(argv=None):
    # Inspect variable names only. Do not pass any model credentials to M4.
    if KEY_ENV in set(os.environ):
        raise SystemExit("请在无密钥的独立环境中运行本地实验")
    parser = SafeParser(prog="python -m echoshift.study.local", allow_abbrev=False)
    parser.add_argument("action", choices=("compat", "pilot", "report"))
    args = parser.parse_args(argv)
    try:
        cfg = load_config(LOCAL_CONFIG)
        if cfg["version"] != VERSION:
            raise ValueError("wrong study")
        if args.action != "report":
            collect(cfg, args.action)
        if args.action != "compat":
            analyze(cfg)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ModelError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as e:
        parser.error(
            f"{type(e).__name__}，请检查本地服务、模型摘要、资源和记录完整性，勿重发未决请求。"
        )


if __name__ == "__main__":
    main()
