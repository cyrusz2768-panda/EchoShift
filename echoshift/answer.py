"""Strict, reference-independent answer parsing and field-specific comparison."""

import json
import re
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Optional

from .protocol import Field, Value, validate_value, value_key

Key = tuple[str, Optional[Value]]
_DATE = re.compile(r"([0-9]{1,2})\s*[-/]\s*([0-9]{1,2})")
_CN_DATE = re.compile(r"([0-9]{1,2})\s*月\s*([0-9]{1,2})\s*日")
_DURATION = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(小时|h|分钟|min)", re.IGNORECASE)


def normalize(field: Field, value: Optional[Value]) -> Key:
    """Apply the same typed comparison key to claims, versions and candidates."""
    if isinstance(value, str):
        value = value.strip()
        if field.attribute in ("exam_date", "lecture_date"):
            match = _DATE.fullmatch(value) or _CN_DATE.fullmatch(value)
            if match:
                month, day = map(int, match.groups())
                try:
                    date(2000, month, day)  # Allow Feb 29 without assuming a year.
                except ValueError:
                    return value_key(value)
                return "date", f"{month:02d}-{day:02d}"
        if field.attribute == "daily_hours":
            duration = _DURATION.fullmatch(value)
            if duration:
                amount, unit = duration.groups()
                scale = 60 if unit.lower() in ("分钟", "min") else 1
                return "hours", str(Fraction(amount) / scale)
    if field.attribute == "daily_hours" and type(value) in (int, float):
        return "hours", str(Fraction(str(value)))
    return value_key(value)


def _unique_keys(items: list) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def strict_json(text: str) -> object:
    """Never accept a last-key-wins overwrite in a response or dataset row."""
    return json.loads(text, object_pairs_hook=_unique_keys)


@dataclass(frozen=True)
class Claim:
    index: int
    status: str
    value: Optional[Value]
    key: Key


def _claim(index: int, item: object) -> tuple[Field, Claim]:
    if not isinstance(item, dict):
        raise TypeError("expected a fact object")
    status = item.get("status")
    required = {"entity", "attribute", "status"}
    if status in ("active", "historical"):
        required.add("value")
    elif status not in ("withdrawn", "pending", "clarify", "unknown"):
        raise ValueError("unknown fact status")
    if set(item) != required:
        raise ValueError(f"expected exactly {sorted(required)}")
    field = Field(item["entity"], item["attribute"])
    value = item.get("value")
    if "value" in required:
        validate_value(value)
    if status == "clarify":
        status = "pending"
    return field, Claim(index, status, value, normalize(field, value))


def parse_answer(answer: object) -> dict[Field, list[Claim]]:
    """Validate the whole answer, keeping the first occurrence of each claim."""
    if isinstance(answer, str):
        answer = strict_json(answer)
    if not isinstance(answer, dict) or set(answer) != {"facts"}:
        raise ValueError("expected an object containing only facts")
    if not isinstance(answer["facts"], list):
        raise TypeError("facts must be an array")
    grouped: dict[Field, list[Claim]] = {}
    seen = set()
    for index, item in enumerate(answer["facts"]):
        try:
            field, claim = _claim(index, item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"facts[{index}]: {exc}") from exc
        identity = (field, claim.status, claim.key)
        if identity not in seen:
            seen.add(identity)
            grouped.setdefault(field, []).append(claim)
    return grouped
