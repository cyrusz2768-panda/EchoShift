"""Annotated dialogues and their model-visible messages."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Optional, Union

Value = Union[str, int, float, bool]


def _validate_text(text: str, name: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be non-empty text")
    # JSON escapes can decode to unpaired surrogates that break UTF-8 reports.
    text.encode("utf-8")


def validate_value(value: Value) -> None:
    if isinstance(value, str):
        _validate_text(value, "value")
    elif isinstance(value, float):
        if not isfinite(value):
            raise ValueError("numeric values must be finite")
    elif not isinstance(value, int):
        raise TypeError("expected a string, number or boolean")


def value_key(value: Optional[Value]) -> tuple[str, Optional[Value]]:
    """Keep JSON booleans distinct from numbers, but allow 1 == 1.0."""
    if value is None:
        return "none", None
    if isinstance(value, bool):
        return "boolean", value
    return ("text" if isinstance(value, str) else "number"), value


@dataclass(frozen=True)
class Field:
    """The exact object and attribute affected by an annotation."""

    entity: str
    attribute: str

    def __post_init__(self) -> None:
        for name, part in (("entity", self.entity), ("attribute", self.attribute)):
            _validate_text(part, name)
            if "." in part or part != part.strip():
                raise ValueError(f"invalid {name}: {part!r}")

    def __str__(self) -> str:
        return f"{self.entity}.{self.attribute}"


class Operation(Enum):
    ADD = "add"
    UPDATE = "update"
    RETRACT = "retract"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class Event:
    field: Field
    operation: Operation
    value: Optional[Value] = None
    candidates: tuple[Value, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.field, Field) or not isinstance(
            self.operation, Operation
        ):
            raise TypeError("expected a Field and an Operation")
        if isinstance(self.candidates, str):
            raise TypeError("pass candidates as a sequence of values")
        object.__setattr__(self, "candidates", tuple(self.candidates))

        if self.operation in (Operation.ADD, Operation.UPDATE):
            if self.value is None or self.candidates:
                raise ValueError("add and update require exactly one value")
            validate_value(self.value)
        elif self.operation is Operation.RETRACT:
            if self.value is not None or self.candidates:
                raise ValueError("retract takes no value or candidates")
        else:
            if self.value is not None or len(self.candidates) < 2:
                raise ValueError("conflict requires competing candidates and no value")
            for candidate in self.candidates:
                validate_value(candidate)
            if len(set(map(value_key, self.candidates))) != len(self.candidates):
                raise ValueError("conflict candidates must be distinct")

    def _key(self) -> tuple:
        return (
            self.field,
            self.operation,
            value_key(self.value),
            tuple(map(value_key, self.candidates)),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Event):
            return NotImplemented
        return self._key() == other._key()


@dataclass(frozen=True)
class Turn:
    number: int
    user_text: str
    events: tuple[Event, ...] = ()
    checks: tuple[Field, ...] = ()
    assistant_text: Optional[str] = None
    intervention: bool = False

    def __post_init__(self) -> None:
        if type(self.number) is not int or self.number < 1:
            raise ValueError("turn numbers start at 1")
        _validate_text(self.user_text, "user_text")
        if self.assistant_text is not None:
            _validate_text(self.assistant_text, "assistant_text")
        if type(self.intervention) is not bool:
            raise TypeError("intervention must be a boolean")
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "checks", tuple(self.checks))
        if not all(isinstance(event, Event) for event in self.events):
            raise TypeError("events must contain Event objects")
        if not all(isinstance(key, Field) for key in self.checks):
            raise TypeError("checks must contain Field objects")
        if len({event.field for event in self.events}) != len(self.events):
            raise ValueError("annotate a field at most once per turn")
        if len(set(self.checks)) != len(self.checks):
            raise ValueError("duplicate check field")


@dataclass(frozen=True)
class Dialogue:
    case_id: str
    turns: tuple[Turn, ...]

    def __post_init__(self) -> None:
        _validate_text(self.case_id, "case_id")
        object.__setattr__(self, "turns", tuple(self.turns))
        if not self.turns:
            raise ValueError("a dialogue needs at least one turn")
        for number, turn in enumerate(self.turns, start=1):
            if not isinstance(turn, Turn):
                raise TypeError("turns must contain Turn objects")
            if turn.number != number:
                raise ValueError(f"expected R{number}, got R{turn.number}")

    def model_messages(self, number: int) -> list[dict[str, str]]:
        """Return the transcript up to the user's question at R<number>."""
        if type(number) is not int or not 1 <= number <= len(self.turns):
            raise ValueError(f"unknown turn: {number}")
        messages = []
        for turn in self.turns[:number]:
            messages.append({"role": "user", "content": turn.user_text})
            if turn.number < number and turn.assistant_text is not None:
                messages.append({"role": "assistant", "content": turn.assistant_text})
        return messages
