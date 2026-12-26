"""Replay annotated events without interpreting user or assistant text."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Optional

from .protocol import Dialogue, Event, Field, Operation, Turn, Value, value_key


class Status(Enum):
    ACTIVE = "active"
    WITHDRAWN = "withdrawn"
    PENDING = "pending"


@dataclass(frozen=True)
class Fact:
    """One version of a field, valid on [valid_from, valid_until)."""

    status: Status
    valid_from: int
    value: Optional[Value] = None
    candidates: tuple[Value, ...] = ()
    valid_until: Optional[int] = None

    def _key(self) -> tuple:
        return (
            self.status,
            self.valid_from,
            value_key(self.value),
            tuple(map(value_key, self.candidates)),
            self.valid_until,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Fact):
            return NotImplemented
        return self._key() == other._key()


def _transition(previous: Optional[Fact], event: Event, number: int) -> Fact:
    exists = previous is not None and previous.status is not Status.WITHDRAWN
    if event.operation is Operation.ADD and exists:
        raise ValueError(f"R{number}: {event.field} already exists, use update")
    if event.operation in (Operation.UPDATE, Operation.RETRACT) and not exists:
        raise ValueError(f"R{number}: {event.field} is absent or withdrawn")

    if event.operation is Operation.RETRACT:
        return Fact(Status.WITHDRAWN, number)
    if event.operation is Operation.CONFLICT:
        return Fact(Status.PENDING, number, candidates=event.candidates)
    return Fact(Status.ACTIVE, number, value=event.value)


@dataclass(frozen=True)
class ReferenceState:
    """A snapshot after one turn. Advancing a snapshot leaves it reusable."""

    number: int = 0
    history: Mapping[Field, tuple[Fact, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        history = {key: tuple(versions) for key, versions in self.history.items()}
        object.__setattr__(self, "history", MappingProxyType(history))

    def current(self, key: Field) -> Optional[Fact]:
        """Return the latest version, including pending or withdrawn fields."""
        versions = self.history.get(key)
        return versions[-1] if versions else None

    @property
    def active(self) -> dict[Field, Value]:
        """Return a fresh mapping containing only confirmed current values."""
        values = {}
        for key, versions in self.history.items():
            latest = versions[-1]
            if latest.status is Status.ACTIVE and latest.value is not None:
                values[key] = latest.value
        return values

    def advance(self, turn: Turn) -> "ReferenceState":
        if turn.number != self.number + 1:
            raise ValueError(f"expected R{self.number + 1}, got R{turn.number}")
        history = dict(self.history)
        for event in turn.events:
            previous = self.current(event.field)
            fact = _transition(previous, event, turn.number)
            versions = history.get(event.field, ())
            if previous is not None:
                closed = replace(previous, valid_until=turn.number)
                versions = versions[:-1] + (closed,)
            history[event.field] = versions + (fact,)
        return ReferenceState(turn.number, history)


def replay(dialogue: Dialogue) -> tuple[ReferenceState, ...]:
    """Replay from an empty state, including turns without state changes."""
    state = ReferenceState()
    snapshots = []
    for turn in dialogue.turns:
        state = state.advance(turn)
        snapshots.append(state)
    return tuple(snapshots)
