"""Run offline evaluation on M2 exports or the hand-scored README example."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from typing import Optional

from .answer import strict_json
from .exam import exam_dialogue
from .generate import model_request, reference_sample
from .protocol import Dialogue
from .scoring import EVAL_VERSION, RequestFailure, ratio, score
from .synthetic import DATASET_VERSION, Task, generate_pair


def verify_sample(request: dict, reference: dict) -> Dialogue:
    """Reconstruct the exact probe, including history omitted from M2 expected."""
    if reference.get("version") != DATASET_VERSION:
        raise ValueError("unsupported dataset version")
    if "request_id" not in reference:
        raise ValueError("missing request_id: re-export references with --reference")
    try:
        pair = generate_pair(
            Task(reference["task"]),
            seed=reference["seed"],
            length=reference["length"],
            distance=reference["distance"],
        )
        probe, regenerated = reference_sample(
            pair, reference["variant"], reference["checkpoint"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid sample metadata: {exc}") from exc
    if request != model_request(probe):
        raise ValueError("model input does not match reference")
    # JSON comparison also rejects True for 1, including inside expected facts.
    if json.dumps(reference, sort_keys=True) != json.dumps(regenerated, sort_keys=True):
        raise ValueError("reference does not match regenerated sample")
    return probe


def _responses(rows: Iterable[dict]) -> dict[str, object]:
    answers = {}
    for number, row in enumerate(rows, 1):
        key = row.get("request_id")
        if not isinstance(key, str) or not key or key in answers:
            raise ValueError(f"answer row {number}: missing or duplicate request_id")
        if set(row) == {"request_id", "answer"}:
            answers[key] = row["answer"]
        elif set(row) == {"request_id", "error"} and isinstance(row["error"], str):
            answers[key] = RequestFailure(row["error"])
        else:
            raise ValueError(f"answer row {number}: expected answer or error")
    return answers


def summarize(results: Iterable[dict]) -> dict:
    """Micro-average counts. A planned pair passes only with two clean answers."""
    rows = list(results)
    counts = Counter(row["status"] for row in rows)
    groups = defaultdict(dict)
    for row in rows:
        if "pair_id" not in row:
            continue
        key = row["pair_id"], row["checkpoint"]
        variant = row["variant"]
        if variant in groups[key]:
            raise ValueError(f"duplicate variant {variant} in {key}")
        groups[key][variant] = row

    pairs = []
    for (pair_id, checkpoint), members in groups.items():
        if set(members) != {"A", "B"}:
            raise ValueError(f"incomplete planned pair: {pair_id} at {checkpoint}")
        pairs.append(
            {
                "pair_id": pair_id,
                "checkpoint": checkpoint,
                "requests": {k: v["request_id"] for k, v in members.items()},
                "passed": all(row["passed"] for row in members.values()),
            }
        )

    metrics = {}
    for name in (
        "retention",
        "update_success",
        "stale_misuse",
        "hallucination",
        "deletion_compliance",
        "conflict_accuracy",
        "valid_coverage",
    ):
        metrics[name] = ratio(
            sum(row["metrics"][name]["numerator"] for row in rows),
            sum(row["metrics"][name]["denominator"] for row in rows),
        )
    metrics["pair_pass"] = ratio(sum(p["passed"] for p in pairs), len(pairs))
    return {
        "eval_version": EVAL_VERSION,
        "planned": len(rows),
        "valid": counts["valid"],
        "request_errors": counts["request_error"],
        "format_errors": counts["format_error"],
        "metrics": metrics,
        "pairs": pairs,
    }


def evaluate(
    inputs: Iterable[dict], references: Iterable[dict], responses: Iterable[dict]
) -> dict:
    """Validate each planned request, then join responses by ID, never position."""
    answers = _responses(responses)
    results = []
    seen = set()
    for number, (request, ref) in enumerate(zip_longest(inputs, references), 1):
        if request is None or ref is None:
            raise ValueError("different input and reference counts")
        try:
            probe = verify_sample(request, ref)
        except ValueError as exc:
            raise ValueError(f"sample row {number}: {exc}") from exc
        key = ref["request_id"]
        if key in seen:
            raise ValueError(f"duplicate planned request_id at row {number}")
        seen.add(key)
        result = score(probe, answers.pop(key, RequestFailure("missing_response")))
        result.update({k: v for k, v in ref.items() if k != "expected"})
        results.append(result)
    if answers:
        raise ValueError("unknown response request_id")
    return {"summary": summarize(results), "results": results}


def demo() -> dict:
    """Five assertions from the README, independent of the reference events."""
    facts = [
        {"entity": entity, "attribute": attribute, "status": "active", "value": value}
        for entity, attribute, value in (
            ("physics", "exam_date", "12-23"),
            ("physics", "exam_room", "A302"),
            ("statistics", "exam_date", "12-25"),
            ("statistics", "review_status", "暂时取消"),
            ("study", "daily_hours", 3),
        )
    ]
    results = [score(exam_dialogue(), {"facts": facts})]
    return {"summary": summarize(results), "results": results}


def _read(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = strict_json(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{number}: expected a JSON object")
            yield row


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m echoshift.eval",
        description="离线评分，输出 JSON 报告",
        allow_abbrev=False,
    )
    parser.add_argument("--demo", action="store_true", help="复现 README 手算案例")
    parser.add_argument("--inputs", help="M2 模型请求 JSONL")
    parser.add_argument("--references", help="仅限评测端的 M2 参考 JSONL")
    parser.add_argument("--answers", help="按 request_id 标记的回答 JSONL")
    args = parser.parse_args(argv)
    paths = (args.inputs, args.references, args.answers)
    if args.demo and not any(paths):
        report = demo()
    elif not args.demo and all(paths):
        try:
            report = evaluate(*(_read(path) for path in paths))
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        parser.error(
            "请单独使用 --demo，或同时提供 --inputs、--references 和 --answers"
        )
    print(
        json.dumps(
            report, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()
