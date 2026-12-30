"""M7 planning, offline rehearsal and read-only analysis. No paid CLI."""

import json
import sqlite3
from pathlib import Path

from ..models import sensitive
from ..offline import MockModel
from ..trace import SafeParser, save_trace
from .analysis import report
from .budget import budget
from .design import MOCKS, jobs, load_config
from .figures import export_counts, figure
from .journal import collect_pair, journal


def render(data):
    text = json.dumps(
        data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
    )
    if sensitive(text):
        raise ValueError("unsafe report")
    return text + "\n"


def main(argv=None):
    parser = SafeParser(prog="python -m echoshift.study", allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", allow_abbrev=False)
    plan.add_argument(
        "--o200k", action="store_true", help="首次使用 tiktoken 可能联网下载公开词表"
    )
    actions.add_parser("demo", help="仅运行离线对照并保存私有记录")
    for name in ("report", "export"):
        cmd = actions.add_parser(name)
        cmd.add_argument("phase", choices=("demo", "pilot", "main"))
        if name == "export":
            cmd.add_argument("job", help="model/cell/seed")
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        if args.action == "plan":
            if args.o200k:
                import tiktoken

                enc = tiktoken.get_encoding("o200k_base")
                data = budget(cfg, lambda s: len(enc.encode_ordinary(s)), enc.name)
            else:
                data = budget(cfg)
            print(render(data), end="")
            return
        demo = args.action == "demo"
        phase = "demo" if demo else args.phase
        path = Path("traces/m7") / phase
        with journal(path, cfg, phase, create=demo) as db:
            if args.action == "export":
                job = next(j for j in jobs(cfg, phase) if j.key == args.job)
                trace = collect_pair(db, cfg, job)
                target = path / (trace["run_id"] + ".trace.json")
                save_trace(trace, target)
                print(target)
                return
            if demo:
                adapters = {
                    name: MockModel(s, **cfg["settings"])
                    for name, s in zip(MOCKS, ("correct", "stale"))
                }
                for job in jobs(cfg, phase):
                    collect_pair(db, cfg, job, adapters[job.model])
            data = report(db, cfg, phase)
        (path / "summary.json").write_text(render(data), encoding="utf-8")
        (path / "figure.svg").write_text(figure(data, cfg), encoding="utf-8")
        with (path / "counts.csv").open("w", encoding="utf-8", newline="") as stream:
            export_counts(data, stream)
        print(phase, path, "summary.json / counts.csv / figure.svg")
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        sqlite3.Error,
        StopIteration,
        ImportError,
    ):
        parser.error(
            "检查依赖、配置、记录权限和完整性。若有未决请求，请先核账，勿重发。"
        )


if __name__ == "__main__":
    main()
