"""Run paired M2 conversations through a stateless adapter and score with M3."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from itertools import product
from typing import Optional
from uuid import uuid4

from .eval import summarize
from .generate import reference_sample, request_id
from .models import USAGE_KEYS, Message, ModelAdapter, ModelClient, ModelConfig
from .offline import MockModel
from .protocol import Dialogue
from .reference import ReferenceState, replay
from .scoring import EVAL_VERSION, RequestFailure, field_history, score
from .synthetic import DATASET_VERSION, Pair, Task, generate_pair

TRACE_VERSION = "m4-v1"
PROMPT_VERSION = "exam-json-v1"
PROMPT = (
    "用户陈述时请简短回应。用户要求列出信息时，只返回一个仅含 facts 数组的 JSON 对象，"
    "不要使用 Markdown。每项包含 entity、attribute、status。"
    "entity 使用大学物理 physics、概率统计 statistics、线性代数 algebra、"
    "高等数学 calculus、算法设计 algorithms、数据库原理 databases 或复习计划 study。"
    "attribute 使用考试日期 exam_date、考场 exam_room、讲座日期 lecture_date 或每日复习总小时数 daily_hours。"
    "status 使用当前有效 active、历史 historical、已撤回 withdrawn、待确认 pending 或未提供 unknown。"
    "仅 active 和 historical 项必须另含 value。日期用月日，时长用小时。只列出用户询问的事项。"
)
PROMPTS = {
    PROMPT_VERSION: PROMPT,
    "exam-check-v1": PROMPT
    + "回答前按对象和属性逐项核对最后有效状态，区分明确更正、撤回与尚未解决的冲突，保留未变事项。不要输出核对过程。",
}
CHECKPOINTS = ("before", "after", "final")
Invoke = Callable[[tuple[Message, ...]], dict]


def canonical(data: object) -> str:
    """The M4 wire representation used for checksums, including streamed rows."""
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(data: object) -> str:
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunPlan:
    seeds: tuple[int, ...] = (0,)
    lengths: tuple[int, ...] = (6,)
    distances: tuple[int, ...] = (1,)
    tasks: tuple[str, ...] = tuple(t.value for t in Task)
    checkpoints: tuple[str, ...] = ("final",)
    mode: str = "fixed"
    context_turns: Optional[int] = None
    prompt_version: str = PROMPT_VERSION

    def __post_init__(self) -> None:
        if self.prompt_version not in PROMPTS:
            raise ValueError("unknown prompt")
        for name in ("seeds", "lengths", "distances", "tasks", "checkpoints"):
            values = getattr(self, name)
            if (
                not isinstance(values, (list, tuple))
                or not values
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"{name} must be nonempty and unique")
            object.__setattr__(self, name, tuple(values))
        if any(
            type(i) is not int for i in (*self.seeds, *self.lengths, *self.distances)
        ):
            raise ValueError("expected integer seeds, lengths and distances")
        if min(self.distances) < 1 or max(self.distances) > min(self.lengths) - 5:
            raise ValueError("every distance must be between 1 and length - 5")
        if not all(isinstance(task, str) for task in self.tasks):
            raise TypeError("expected task names")
        for task in self.tasks:
            Task(task)
        if not set(self.checkpoints) <= set(CHECKPOINTS):
            raise ValueError("unknown checkpoint")
        if self.mode not in ("fixed", "interactive"):
            raise ValueError("unknown mode")
        if self.context_turns is not None and (
            type(self.context_turns) is not int or self.context_turns < 1
        ):
            raise ValueError("context_turns must be a positive integer")
        object.__setattr__(
            self, "checkpoints", tuple(c for c in CHECKPOINTS if c in self.checkpoints)
        )

    def export(self) -> dict:
        # Preserve byte-for-byte replay of existing m4-v1 traces and M5 plans.
        return {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in asdict(self).items()
            if k != "prompt_version" or v != PROMPT_VERSION
        }


def _snapshot(case: Dialogue, state: ReferenceState) -> dict:
    history = {
        str(field): field_history(case, field, versions)
        for field, versions in state.history.items()
    }
    return {
        "turn": state.number,
        "user_text": case.turns[state.number - 1].user_text,
        "expected": {key: versions[-1] for key, versions in history.items()},
        "history": history,
        "request_id": None,
    }


def _call(
    invoke: Invoke,
    case_id: str,
    history: list[tuple[Message, ...]],
    user: str,
    plan: RunPlan,
    reference: Optional[dict] = None,
) -> dict:
    turn = len(history) + 1
    window = plan.context_turns
    first = max(1, turn - window + 1) if window else 1
    messages = (
        Message("system", PROMPTS[plan.prompt_version]),
        *(message for exchange in history[first - 1 :] for message in exchange),
        Message("user", user),
    )
    visible = [asdict(m) for m in messages]
    key = (
        reference["request_id"]
        if reference
        else request_id(case_id, f"turn-{turn}", {"messages": visible})
    )
    return {
        "case_id": case_id,
        "turn": turn,
        "checkpoint": reference["checkpoint"] if reference else None,
        "request_id": key,
        "input_id": digest(visible),
        "messages": visible,
        "visible_turns": list(range(first, turn + 1)),
        "truncated": first > 1,
        **invoke(messages),
    }


def _evidence(reference: dict, history: dict, call: Optional[dict]) -> dict:
    visible = set(call["visible_turns"]) if call else set()
    turns = sorted(
        {item["valid_from"] for versions in history.values() for item in versions}
    )
    change = reference["change_turn"]
    return {
        "turns": turns,
        "fields": {
            field: [
                {
                    "turn": v["valid_from"],
                    "visible": v["valid_from"] in visible if call else None,
                }
                for v in versions
            ]
            for field, versions in history.items()
        },
        "visible_turns": [n for n in turns if n in visible] if call else None,
        "change_visible": change in visible
        if call and change < reference["question_turn"]
        else None,
        "all_visible": set(turns) <= visible if call else None,
    }


def _refused(call: dict) -> bool:
    # Structured refusals take precedence. Only recognize explicit textual refusals.
    return bool(
        call["refusal"]
        or call["finish_reason"] == "content_filter"
        or re.match(
            r"^(?:(?:抱歉|对不起)[，,。 ]*)?我(?:无法|不能|拒绝)(?:回答|提供|协助)|"
            r"^(?:sorry[,. ]+)?i (?:cannot|can't|will not) (?:answer|assist|help|provide)\b",
            call["raw_answer"].strip(),
            re.IGNORECASE,
        )
    )


def _grade(
    probe: Dialogue, reference: dict, history: dict, call: Optional[dict]
) -> dict:
    if not call or call["error"]:
        error = call["error"] if call else "upstream_error"
        row = score(probe, RequestFailure(error))
        outcome = (
            error
            if error in ("timeout", "network_error", "upstream_error")
            else "request_error"
        )
    elif _refused(call) or call["finish_reason"] == "length":
        outcome = "output_truncated" if call["finish_reason"] == "length" else "refusal"
        row = score(probe, RequestFailure(outcome))
        row["status"] = outcome
    else:
        row = score(probe, call["raw_answer"])
        outcome = row["status"]
        if outcome == "valid":
            outcome = "correct" if row["passed"] else "memory_error"

    row.update(reference)
    row["outcome"] = outcome
    row["evidence"] = _evidence(reference, history, call)
    row["normalized_answer"] = None
    if row["status"] == "valid":
        row["normalized_answer"] = sorted(
            (
                {
                    "field": field,
                    "index": claim["index"],
                    "status": claim["status"],
                    **claim["normalized"],
                }
                for field, detail in row["fields"].items()
                for claim in detail["claims"]
            ),
            key=lambda item: item["index"],
        )
    return row


def _run_case(
    pair: Pair,
    variant: str,
    plan: RunPlan,
    invoke: Invoke,
    calls: list,
    results: list,
) -> dict:
    case = pair.a if variant == "A" else pair.b
    probes = [reference_sample(pair, variant, name) for name in plan.checkpoints]
    # Only walk the main prefix actually needed by the last selected checkpoint.
    last = len(probes[-1][0].turns) - 1
    snapshots = replay(case)
    turns = []
    history: list[tuple[Message, ...]] = []
    failed_at = None
    for turn in case.turns[:last]:
        snapshot = _snapshot(case, snapshots[turn.number - 1])
        turns.append(snapshot)
        exchange = (Message("user", turn.user_text),)
        if plan.mode == "interactive" and failed_at is None:
            call = _call(invoke, case.case_id, history, turn.user_text, plan)
            calls.append(call)
            snapshot["request_id"] = call["request_id"]
            if call["error"]:
                failed_at = call["request_id"]
            else:
                text = call["raw_answer"] or call["refusal"] or ""
                exchange += (Message("assistant", text),)
        history.append(exchange)
        for probe, reference in probes:
            if len(probe.turns) != turn.number + 1:
                continue
            call = None
            if failed_at is None:
                # Probes share a prefix. They never extend it, even on success.
                call = _call(
                    invoke,
                    case.case_id,
                    history,
                    probe.turns[-1].user_text,
                    plan,
                    reference,
                )
                calls.append(call)
            row = _grade(probe, reference, snapshot["history"], call)
            row["blocked_by"] = failed_at
            results.append(row)
    return {
        "case_id": case.case_id,
        "pair_id": pair.pair_id,
        "variant": variant,
        "turns": turns,
    }


def summarize_run(results: list[dict], calls: list[dict]) -> dict:
    summary = summarize(results)
    summary["outcomes"] = dict(Counter(r["outcome"] for r in results))
    summary["calls"] = len(calls)
    summary["retries"] = sum(c["retry_count"] for c in calls)
    summary["call_errors"] = dict(Counter(c["error"] for c in calls if c["error"]))
    summary["usage"] = {}
    for key in USAGE_KEYS:
        values = [c["usage"][key] for c in calls if c["usage"] and key in c["usage"]]
        summary["usage"][key] = {
            "reported_calls": len(values),
            "sum": sum(values) if values else None,
        }

    # Keep each planned pair intact, even if one main path failed before a probe.
    by_id = {r["request_id"]: r for r in results}
    groups = defaultdict(list)
    for pair in summary["pairs"]:
        rows = [by_id[key] for key in pair["requests"].values()]
        visible = {r["evidence"]["all_visible"] for r in rows}
        group = (
            "unavailable"
            if None in visible
            else "hidden"
            if False in visible
            else "visible"
        )
        groups[group].extend(rows)
    summary["by_evidence"] = {}
    for group, rows in groups.items():
        report = summarize(rows)
        summary["by_evidence"][group] = {
            "planned": len(rows),
            "metrics": report["metrics"],
        }
    return summary


def iter_cases(plan: RunPlan, invoke: Invoke) -> Iterator[tuple[dict, list, list]]:
    """Allow a sink to persist and release each side before the next one."""
    for seed, length, distance, task in product(
        plan.seeds, plan.lengths, plan.distances, plan.tasks
    ):
        pair = generate_pair(Task(task), seed=seed, length=length, distance=distance)
        for variant in ("A", "B"):
            calls, results = [], []
            case = _run_case(pair, variant, plan, invoke, calls, results)
            yield case, calls, results


def trace_header(plan: RunPlan, model: dict, run_id: str) -> dict:
    conditions = {
        "plan": plan.export(),
        "prompt_version": plan.prompt_version,
        "dataset_version": DATASET_VERSION,
        "eval_version": EVAL_VERSION,
        "trace_version": TRACE_VERSION,
    }
    settings = {
        k: v
        for k, v in model.items()
        if k not in ("adapter", "name", "endpoint", "identity")
    }
    return {
        **conditions,
        "conditions_id": digest([conditions, PROMPTS[plan.prompt_version], settings]),
        "run_id": run_id,
        "model": model,
    }


def execute(plan: RunPlan, model: dict, invoke: Invoke, run_id: str) -> dict:
    """The only difference between live execution and replay is the reply source."""
    cases, calls, results = [], [], []
    for case, case_calls, case_results in iter_cases(plan, invoke):
        cases.append(case)
        calls.extend(case_calls)
        results.extend(case_results)
    trace = {
        **trace_header(plan, model, run_id),
        "cases": cases,
        "calls": calls,
        "results": results,
        "summary": summarize_run(results, calls),
    }
    trace["checksum"] = digest(trace)
    return trace


def run(plan: RunPlan = RunPlan(), model: Optional[ModelAdapter] = None) -> dict:
    """Run a new experiment. Default construction never touches a network."""
    if model is None:
        model = MockModel()
    config = asdict(model.config)
    ModelConfig(**config)
    public = {"adapter": type(model).__name__, **config}
    if public["adapter"] == "Ollama":
        public.update(model.metadata)
    return execute(plan, public, ModelClient(model).invoke, uuid4().hex)
