"""Export either model requests or evaluator-only references as JSON Lines."""

import argparse
import hashlib
import json
from itertools import product
from typing import Optional

from .protocol import Dialogue
from .synthetic import DATASET_VERSION, Pair, Task, expected, generate_pair, probe_after


def model_request(dialogue: Dialogue) -> dict[str, list[dict[str, str]]]:
    """Only the M1 transcript may cross the model boundary."""
    return {"messages": dialogue.model_messages(len(dialogue.turns))}


def request_id(case_id: str, checkpoint: str, request: dict) -> str:
    """Evaluator-only binding. Identical before-probes still have distinct IDs."""
    payload = json.dumps(
        [case_id, checkpoint, request],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def checkpoint_dialogue(case: Dialogue, change_turn: int, checkpoint: str) -> Dialogue:
    if checkpoint == "before":
        return probe_after(case, change_turn - 1)
    if checkpoint == "after":
        return probe_after(case, change_turn)
    if checkpoint == "final":
        return case
    raise ValueError("invalid checkpoint")


def reference_sample(
    pair: Pair, variant: str, checkpoint: str
) -> tuple[Dialogue, dict]:
    """Keep the annotated prefix and its private export bound together."""
    case = {"A": pair.a, "B": pair.b}[variant]
    probe = checkpoint_dialogue(case, pair.change_turn, checkpoint)
    return probe, {
        "version": DATASET_VERSION,
        "request_id": request_id(case.case_id, checkpoint, model_request(probe)),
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
                "candidates": list(fact.candidates),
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
            if args.reference:
                _, record = reference_sample(pair, variant, args.checkpoint)
            else:
                record = model_request(
                    checkpoint_dialogue(case, pair.change_turn, args.checkpoint)
                )
            print(json.dumps(record, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
