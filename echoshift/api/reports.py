"""Read-only projections of M4 observations for interactive clients."""

from collections import defaultdict

from ..eval import summarize
from ..synthetic import Task, generate_pair
from .schemas import Analysis, Breakdown, Probe, Timeline


def analyze(observations) -> Analysis:
    # These dimensions are invariant within an A/B checkpoint pair. Evidence
    # visibility is NOT; /summary already contains M4's paired by_evidence.
    groups = {name: defaultdict(list) for name in ("task", "length", "checkpoint")}
    probes = []
    for row, input_id in observations:
        labels = {e for field in row["fields"].values() for e in field["errors"]}
        probes.append(
            Probe(
                **{
                    k: row[k]
                    for k in (
                        "request_id",
                        "task",
                        "seed",
                        "length",
                        "distance",
                        "checkpoint",
                        "question_turn",
                        "outcome",
                    )
                },
                input_id=input_id,
                errors=sorted(labels),
            )
        )
        counts = {
            k: row[k]
            for k in (
                "request_id",
                "status",
                "pair_id",
                "checkpoint",
                "variant",
                "passed",
                "metrics",
            )
        }
        for dimension, buckets in groups.items():
            buckets[str(row[dimension])].append(counts)

    def breakdown(rows):
        report = summarize(rows)
        return Breakdown(planned=report["planned"], metrics=report["metrics"])

    return Analysis(
        groups={
            key: {k: breakdown(v) for k, v in buckets.items()}
            for key, buckets in groups.items()
        },
        probes=probes,
    )


def timeline(detail, case, calls) -> Timeline:
    row = detail["result"]
    if detail["call"]:
        question = detail["call"]["messages"][-1]["content"]
    else:
        # M4 stores no sent message for an upstream failure. Show the planned
        # M2 question separately from the observed failure on the main path.
        pair = generate_pair(
            Task(row["task"]),
            seed=row["seed"],
            length=row["length"],
            distance=row["distance"],
        )
        question = pair.a.turns[-1].user_text
    # A branch question may have the same turn number as a later main event.
    prefix = case["turns"][: row["question_turn"] - 1]
    return Timeline(
        detail=detail,
        question=question,
        turns=[{**t, "call": calls.get(t["request_id"])} for t in prefix],
    )
