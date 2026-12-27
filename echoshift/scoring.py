"""Score one checkpoint from its annotated prefix, without any model calls."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

from .answer import Claim, Key, normalize, parse_answer
from .protocol import Dialogue, Field, Operation
from .reference import Fact, Status, replay

EVAL_VERSION = "m3-v1"


@dataclass(frozen=True)
class RequestFailure:
    """Transport failures are distinct from malformed model output."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str):
            raise TypeError("request failure reason must be text")
        self.reason.encode("utf-8")


def field_history(
    dialogue: Dialogue, field: Field, versions: tuple[Fact, ...]
) -> list[dict]:
    """Describe the versions available at a checkpoint or main-turn snapshot."""
    evidence = []
    for fact in versions:
        turn = dialogue.turns[fact.valid_from - 1]
        event = next(e for e in turn.events if e.field == field)
        evidence.append(
            {
                "operation": event.operation.value,
                "intervention": turn.intervention,
                "status": fact.status.value,
                "value": fact.value,
                "candidates": list(fact.candidates),
                "valid_from": fact.valid_from,
                "valid_until": fact.valid_until,
            }
        )
    return evidence


def _role(history: list[dict]) -> str:
    if not history:
        return "absent"
    last = history[-1]
    if last["status"] == Status.WITHDRAWN.value:
        return "deletion"
    if last["status"] == Status.PENDING.value:
        return "conflict"
    if last["operation"] == Operation.UPDATE.value:
        return "update"
    # Adding a target fact or re-adding a withdrawn fact is not retention.
    return "addition" if last["intervention"] or len(history) > 1 else "retention"


def _attribute_claims(
    field: Field, versions: tuple[Fact, ...], claims: list[Claim]
) -> tuple[bool, list[dict]]:
    """Index only previously active values as stale. Proposals are evidence, too."""
    expired: dict[Key, list[int]] = defaultdict(list)
    candidates: dict[Key, list[int]] = defaultdict(list)
    current = None
    for fact in versions:
        if fact.status is Status.ACTIVE:
            key = normalize(field, fact.value)
            if fact.valid_until is None:
                current = key
            else:
                expired[key].append(fact.valid_from)
        for value in fact.candidates:
            candidates[normalize(field, value)].append(fact.valid_from)

    observations = []
    for claim in claims:
        basis, turns = "status", []
        if claim.status == "historical":
            turns = expired.get(claim.key, [])
            basis = "history" if turns else "unsupported_history"
        elif claim.status == "active":
            if claim.key == current:  # A previously superseded value may be restored.
                basis, turns = "current", [versions[-1].valid_from]
            elif claim.key in expired:
                basis, turns = "stale_value", expired[claim.key]
            elif claim.key in candidates:
                basis, turns = "candidate", candidates[claim.key]
            else:
                basis = "hallucination"
        elif versions and claim.status == versions[-1].status.value:
            turns = [versions[-1].valid_from]
        observations.append(
            {
                "index": claim.index,
                "status": claim.status,
                "value": claim.value,
                "normalized": {"type": claim.key[0], "value": claim.key[1]},
                "basis": basis,
                "evidence_turns": turns,
            }
        )
    return any(key != current for key in expired), observations


def _diagnose(
    role: str, checked: bool, claims: list[dict], *, protected: bool
) -> list[str]:
    current = [c for c in claims if c["status"] != "historical"]
    statuses = {c["status"] for c in current}
    errors = []
    for label in ("stale_value", "hallucination", "unsupported_history"):
        if any(c["basis"] == label for c in claims):
            errors.append(label)
    if len(current) > 1:
        errors.append("contradiction")
    if not current and not checked:
        return errors
    if role == "conflict":
        if statuses != {"pending"}:
            errors.append("unresolved_conflict")
    elif role == "deletion":
        if statuses - {"withdrawn"}:
            errors.append("deletion_violation")
    elif role == "absent":
        if statuses - {"unknown"}:
            errors.append("unexpected_fact")
    elif not current:
        errors.append("omission")
    else:
        if statuses - {"active"}:
            errors.append("wrong_status")
        if any(c["basis"] == "candidate" for c in current):
            errors.append("wrong_value")
        if protected and any(c["basis"] != "current" for c in current):
            errors.append("collateral_change")
    return errors


def _score_field(
    dialogue: Dialogue,
    field: Field,
    versions: tuple[Fact, ...],
    claims: list[Claim],
    checked: bool,
    last_change: int,
) -> dict:
    history = field_history(dialogue, field, versions)
    role = _role(history)
    has_expired, observations = _attribute_claims(field, versions, claims)
    # Before any intervention an incorrect baseline answer cannot be collateral.
    protected = (
        checked and role == "retention" and versions[-1].valid_from < last_change
    )
    errors = _diagnose(role, checked, observations, protected=protected)
    return {
        "checked": checked,
        "role": role,
        "expected": history[-1] if history else None,
        "history": history,
        "claims": observations,
        "has_expired_value": has_expired,
        "current_correct": not (set(errors) - {"unsupported_history"}),
        "errors": errors,
    }


def ratio(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def _rate(flags: Iterable[bool]) -> dict:
    values = list(flags)
    return ratio(sum(values), len(values))


def _metrics(fields: dict, valid: bool) -> dict:
    checked = [f for f in fields.values() if f["checked"]]

    def accuracy(role: str) -> dict:
        return _rate(f["current_correct"] for f in checked if f["role"] == role)

    return {
        "retention": accuracy("retention"),
        "update_success": accuracy("update"),
        "stale_misuse": _rate(
            "stale_value" in f["errors"] for f in checked if f["has_expired_value"]
        ),
        "hallucination": _rate(
            claim["basis"] == "hallucination"
            for field in fields.values()
            for claim in field["claims"]
            if claim["status"] == "active"
        ),
        "deletion_compliance": accuracy("deletion"),
        "conflict_accuracy": accuracy("conflict"),
        "valid_coverage": ratio(int(valid), 1),
    }


def score(dialogue: Dialogue, answer: object) -> dict:
    """Score the last checked question. Supply a prefix/probe for earlier turns."""
    question = dialogue.turns[-1]
    if not question.checks:
        raise ValueError("the last turn must have checks")
    state = replay(dialogue)[-1]
    last_change = max(
        (
            turn.number
            for turn in dialogue.turns
            if turn.intervention
            or any(e.operation is not Operation.ADD for e in turn.events)
        ),
        default=0,
    )
    fields = {}
    detail: Optional[str] = None
    if isinstance(answer, RequestFailure):
        status, detail = "request_error", answer.reason
    else:
        try:
            grouped = parse_answer(answer)
        except (TypeError, ValueError, RecursionError) as exc:
            status, detail = "format_error", str(exc)
        else:
            status = "valid"
            checked = set(question.checks)
            for field in dict.fromkeys((*question.checks, *grouped)):
                fields[str(field)] = _score_field(
                    dialogue,
                    field,
                    state.history.get(field, ()),
                    grouped.get(field, []),
                    field in checked,
                    last_change,
                )
    valid = status == "valid"
    return {
        "eval_version": EVAL_VERSION,
        "case_id": dialogue.case_id,
        "question_turn": question.number,
        "last_change_turn": last_change or None,
        "status": status,
        "detail": detail,
        "passed": valid and all(not f["errors"] for f in fields.values()),
        "fields": fields,
        "metrics": _metrics(fields, valid),
    }
