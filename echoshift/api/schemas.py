"""Public request/response contracts. M4's nested records stay lossless."""

from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

from ..offline import SCENARIOS
from ..runner import RunPlan
from ..synthetic import Task
from .config import ALIAS

Status = Literal["queued", "running", "succeeded", "failed", "cancelled"]
RunId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
RequestId = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Checkpoint = Literal["before", "after", "final"]
Seed = Annotated[StrictInt, Field(ge=-(2**31), lt=2**31)]
Length = Annotated[StrictInt, Field(ge=6, le=128)]
Window = Annotated[StrictInt, Field(ge=1, le=128)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Plan(Contract):
    seeds: list[Seed] = Field(default=[0], min_length=1, max_length=250)
    lengths: list[Length] = Field(default=[6], min_length=1, max_length=123)
    distances: list[Window] = Field(default=[1], min_length=1, max_length=123)
    tasks: list[Task] = Field(default=list(Task), min_length=1, max_length=len(Task))
    checkpoints: list[Checkpoint] = Field(default=["final"], min_length=1, max_length=3)
    mode: Literal["fixed", "interactive"] = "fixed"
    context_turns: Optional[Window] = None

    def to_plan(self) -> RunPlan:
        return RunPlan(**self.model_dump(mode="json", include=set(Plan.model_fields)))

    @model_validator(mode="after")
    def validate_plan(self):
        self.to_plan()
        return self


class CreateRun(Plan):
    provider: str = Field(default="mock", pattern=ALIAS)
    scenario: str = Field(
        default="correct", json_schema_extra={"enum": list(SCENARIOS)}
    )
    allow_paid: StrictBool = False

    @model_validator(mode="after")
    def validate_model(self):
        if self.scenario not in SCENARIOS or (
            self.provider == "mock" and self.allow_paid
        ):
            raise ValueError("invalid model options")
        if self.provider != "mock" and "scenario" in self.model_fields_set:
            raise ValueError("scenario requires mock")
        return self


class Page(Contract):
    offset: int = Field(default=0, ge=0, le=2**31 - 1)
    limit: int = Field(default=20, ge=1, le=50)


class ResultPage(Page):
    errors_only: bool = False


class APIError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


class Error(Contract):
    error: str


class Session(Contract):
    token: str


class Health(Contract):
    status: Literal["ok"] = "ok"


class Estimate(Contract):
    total_samples: int
    planned: int
    call_budget: int
    max_samples: int
    max_calls: int
    max_turns: int
    within_budget: bool


class Run(Contract):
    run_id: RunId
    status: Status
    created_at: datetime
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
    provider: str
    scenario: Optional[str]
    plan: Plan
    completed_samples: int
    total_samples: int
    call_budget: int
    error: Optional[Literal["execution_failed", "interrupted"]]


class Ratio(Contract):
    numerator: int
    denominator: int
    rate: Optional[float]


class Metrics(Contract):
    retention: Ratio
    update_success: Ratio
    stale_misuse: Ratio
    hallucination: Ratio
    deletion_compliance: Ratio
    conflict_accuracy: Ratio
    valid_coverage: Ratio
    pair_pass: Ratio


class Pair(Contract):
    pair_id: str
    checkpoint: Checkpoint
    requests: dict[Literal["A", "B"], RequestId]
    passed: bool


class Summary(Contract):
    eval_version: str
    planned: int
    valid: int
    request_errors: int
    format_errors: int
    metrics: Metrics
    pairs: list[Pair]
    calls: int
    retries: int
    outcomes: dict[str, int]
    call_errors: dict[str, int]
    usage: dict[str, dict]
    by_evidence: dict[str, dict]


class Report(Contract):
    run_id: RunId
    conditions_id: str
    summary: Summary


class Breakdown(Contract):
    planned: int
    metrics: Metrics


class Probe(Contract):
    request_id: RequestId
    input_id: Optional[RequestId]
    task: str
    seed: int
    length: int
    distance: int
    checkpoint: Checkpoint
    question_turn: int
    outcome: str
    errors: list[str]


class Analysis(Contract):
    groups: dict[str, dict[str, Breakdown]]
    probes: list[Probe]


class Sample(Contract):
    case_id: str
    pair_id: str
    variant: Literal["A", "B"]
    turns: list[dict]


class Call(Contract):
    request_id: RequestId
    input_id: str
    case_id: str
    turn: int
    checkpoint: Optional[Checkpoint]
    messages: list[dict[str, str]]
    visible_turns: list[int]
    truncated: bool
    raw_answer: Optional[str]
    refusal: Optional[str]
    response_model: Optional[str]
    finish_reason: Optional[str]
    usage: Optional[dict[str, int]]
    error: Optional[str]
    attempts: list[dict]
    retry_count: int
    elapsed_ms: float


class Result(Contract):
    request_id: RequestId
    case_id: str
    pair_id: str
    variant: Literal["A", "B"]
    checkpoint: Checkpoint
    task: str
    seed: int
    length: int
    distance: int
    version: str
    eval_version: str
    question_turn: int
    change_turn: int
    last_change_turn: Optional[int]
    expected: dict
    passed: bool
    status: str
    detail: Optional[str]
    outcome: str
    fields: dict[str, dict]
    metrics: dict[str, Ratio]
    evidence: dict
    normalized_answer: Optional[list[dict]]
    blocked_by: Optional[RequestId]


class Detail(Contract):
    run_id: RunId
    model: dict
    call: Optional[Call]
    result: Optional[Result]
    state: Optional[dict] = None
    cause: Optional[Call] = None


class Timeline(Contract):
    detail: Detail
    question: str
    turns: list[dict]
