"""Export either model requests or evaluator-only references as JSON Lines."""

import argparse
import json
from itertools import product
from typing import Optional

from .protocol import Dialogue
from .synthetic import DATASET_VERSION, Pair, Task, expected, generate_pair, probe_after


def model_request(dialogue: Dialogue) -> dict[str, list[dict[str, str]]]:
    """Only the M1 transcript may cross the model boundary."""
    return {"messages": dialogue.model_messages(len(dialogue.turns))}


def _reference(
    pair: Pair, variant: str, case: Dialogue, checkpoint: str, probe: Dialogue
) -> dict:
    return {
        "version": DATASET_VERSION,
        "task": pair.task.value,
        "seed": pair.seed,
        "length": len(case.turns),
        "distance": len(case.turns) - pair.change_turn,
        "pair_id": pair.pair_id,
        "case_id": case.case_id,
        "variant": variant,
        "change_turn": pair.change_turn,
        "checkpoint": checkpoint,
        "question_turn": len(probe.turns),
        "expected": {
            str(key): None
            if fact is None
            else {
                "status": fact.status.value,
                "value": fact.value,
                "candidates": fact.candidates,
                "valid_from": fact.valid_from,
            }
            for key, fact in expected(probe).items()
        },
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m echoshift.generate",
        description="生成 EchoShift 合成样本，每行一个独立的模型请求（JSONL）",
        allow_abbrev=False,
    )
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="整数种子")
    parser.add_argument(
        "--length",
        type=int,
        nargs="+",
        default=[6],
        help="含最终提问的总轮数，至少 6 轮",
    )
    parser.add_argument(
        "--task", choices=[task.value for task in Task], help="默认全部任务"
    )
    parser.add_argument(
        "--distance", type=int, default=1, help="最终提问轮号减去关键轮号，默认 1"
    )
    parser.add_argument(
        "--checkpoint",
        choices=("before", "after", "final"),
        default="final",
        help="在关键轮前、关键轮后或主对话末尾提问，默认 final",
    )
    parser.add_argument(
        "--reference", action="store_true", help="仅输出评测端参考结果，禁止发送给模型"
    )
    args = parser.parse_args(argv)
    if any(len(set(values)) != len(values) for values in (args.seed, args.length)):
        parser.error("种子和长度各自不能重复")
    if min(args.length) < 6 or not 1 <= args.distance <= min(args.length) - 5:
        parser.error("每个长度至少为 6，距离须在 1 到长度减 5 之间")

    tasks = (Task(args.task),) if args.task else tuple(Task)
    for seed, length, task in product(args.seed, args.length, tasks):
        pair = generate_pair(task, seed=seed, length=length, distance=args.distance)
        for variant, case in (("A", pair.a), ("B", pair.b)):
            if args.checkpoint == "before":
                probe = probe_after(case, pair.change_turn - 1)
            elif args.checkpoint == "after":
                probe = probe_after(case, pair.change_turn)
            else:
                probe = case
            if args.reference:
                record = _reference(pair, variant, case, args.checkpoint, probe)
            else:
                record = model_request(probe)
            print(json.dumps(record, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
