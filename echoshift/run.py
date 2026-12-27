"""Command-line entry point for M4 experiments."""

import json
from pathlib import Path
from typing import Optional

from .chat import ChatCompletions
from .models import ModelConfig, sensitive
from .offline import SCENARIOS, MockModel
from .runner import CHECKPOINTS, RunPlan, run
from .synthetic import Task
from .trace import SafeParser, overview, save_trace


def main(argv: Optional[list[str]] = None) -> None:
    parser = SafeParser(
        prog="python3 -m echoshift.run",
        description="运行成对评测并保存可离线回放的 Trace",
        allow_abbrev=False,
    )
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--length", type=int, nargs="+", default=[6])
    parser.add_argument("--distance", type=int, nargs="+", default=[1])
    tasks = [t.value for t in Task]
    parser.add_argument("--task", choices=tasks, nargs="+", default=tasks)
    parser.add_argument(
        "--checkpoint", choices=CHECKPOINTS, nargs="+", default=["final"]
    )
    parser.add_argument("--mode", choices=("fixed", "interactive"), default="fixed")
    parser.add_argument(
        "--context-turns", type=int, help="保留最近 N 轮，含当前用户发言"
    )
    parser.add_argument(
        "--output", type=Path, help="新建 JSON 文件，默认 traces/<run_id>.trace.json"
    )
    parser.add_argument("--adapter", choices=("mock", "chat"), default="mock")
    parser.add_argument(
        "--scenario", choices=SCENARIOS, help="离线模拟行为，默认 correct"
    )
    parser.add_argument("--model", help="真实模型名称")
    parser.add_argument("--endpoint", help="完整的 Chat Completions HTTPS 地址")
    parser.add_argument(
        "--allow-paid", action="store_true", help="明确授权本次运行调用可能收费的模型"
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="每次尝试的超时秒数"
    )
    parser.add_argument(
        "--retries", type=int, default=0, help="瞬时故障最多重试次数，0 至 3"
    )
    parser.add_argument("--max-response-bytes", type=int, default=65536)
    args = parser.parse_args(argv)
    try:
        plan = RunPlan(
            seeds=args.seed,
            lengths=args.length,
            distances=args.distance,
            tasks=args.task,
            checkpoints=args.checkpoint,
            mode=args.mode,
            context_turns=args.context_turns,
        )
        settings = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "timeout": args.timeout,
            "retries": args.retries,
            "max_response_bytes": args.max_response_bytes,
        }
        if args.adapter == "mock":
            if args.allow_paid or args.model or args.endpoint:
                parser.error("真实模型参数仅可用于 --adapter chat")
            model = MockModel(args.scenario or "correct", **settings)
        else:
            if args.scenario or not (args.allow_paid and args.model and args.endpoint):
                parser.error(
                    "真实调用必须指定 --allow-paid、--model、--endpoint，且不可使用 --scenario"
                )
            config = ModelConfig(name=args.model, endpoint=args.endpoint, **settings)
            model = ChatCompletions(config, allow_paid=args.allow_paid)
    except (TypeError, ValueError, OverflowError):
        parser.error(
            "请检查样本参数、模型配置及真实调用所需的 ECHOSHIFT_API_KEY 环境变量"
        )

    try:
        directory = args.output.parent if args.output else Path("traces")
        if args.output and (
            args.output.exists()
            or args.output.is_symlink()
            or sensitive(str(args.output))
        ):
            parser.error("请选择新的 Trace 文件路径")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        trace = run(plan, model)
        path = args.output or directory / f"{trace['run_id']}.trace.json"
        save_trace(trace, path)
    except (OSError, ValueError):
        parser.error("无法执行评测或安全地保存 Trace")
    print(
        json.dumps(
            {**overview(trace), "trace": str(path)},
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
