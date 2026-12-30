"""Rebuild every registered observation and publish only safe projections."""

from collections import Counter, defaultdict

from ..models import USAGE_KEYS
from ..scoring import ratio
from .design import TASKS, jobs, models_for, study_id
from .journal import collect_pair
from .stats import compare, summarize_blocks


def _empty():
    return {
        "calls": 0,
        "call_errors": Counter(),
        "version_checks": Counter(),
        "usage": {k: {"reported_calls": 0, "sum": None} for k in USAGE_KEYS},
        "anchor_by_course": defaultdict(Counter),
        "anchor_by_side": defaultdict(Counter),
    }


def _observe(metadata, job, trace):
    """No messages, model-supplied strings, timing or request IDs go public."""
    summary = trace["summary"]
    metadata["calls"] += summary["calls"]
    metadata["call_errors"].update(summary["call_errors"])
    for call in trace["calls"]:
        model = call["response_model"]
        match = (
            "match"
            if model == job.model
            else "missing"
            if model is None
            else "different"
        )
        metadata["version_checks"][match] += 1
    for key, usage in summary["usage"].items():
        total = metadata["usage"][key]
        if usage["reported_calls"]:
            total["reported_calls"] += usage["reported_calls"]
            total["sum"] = (total["sum"] or 0) + usage["sum"]

    labels, examples = Counter(), {}
    for row in trace["results"]:
        side = row["variant"]
        if job.cell == "anchor":
            target = next(
                field.split(".")[0]
                for field, value in row["expected"].items()
                if value and value["valid_from"] == row["change_turn"]
            )
            for counts in (
                metadata["anchor_by_course"][target],
                metadata["anchor_by_side"][side],
            ):
                counts.update(
                    planned=1,
                    valid=int(row["status"] == "valid"),
                    passed=int(row["passed"]),
                )
        errors = {e for field in row["fields"].values() for e in field["errors"]}
        labels.update(errors)
        if not row["passed"]:
            for label in errors or {row["outcome"]}:
                examples.setdefault(
                    label, {"cell": job.cell, "seed": job.seed, "side": side}
                )
    return {
        "metrics": summary["metrics"],
        "evidence": next(iter(summary["by_evidence"])),
        "change": [
            "unavailable"
            if r["evidence"]["change_visible"] is None
            else "visible"
            if r["evidence"]["change_visible"]
            else "hidden"
            for r in trace["results"]
        ],
        "outcomes": summary["outcomes"],
        "labels": labels,
        "examples": examples,
        "conditions": trace["conditions_id"],
        "requests": summary["pairs"][0]["requests"],
        "inputs": [c["input_id"] for c in trace["calls"]],
    }


def _group(cfg, arms, infer):
    seeds = sorted(arms[0])
    if any(arm.keys() != arms[0].keys() for arm in arms):
        raise ValueError("unbalanced block")
    blocks, evidence = [], defaultdict(lambda: defaultdict(list))
    labels, outcomes, change = Counter(), Counter(), Counter()
    examples = {}
    for seed in seeds:
        blocks.append([arm[seed]["metrics"] for arm in arms])
        for arm in arms:
            pair = arm[seed]
            evidence[pair["evidence"]][seed].append(pair["metrics"])
            change.update(pair["change"])
            labels.update(pair["labels"])
            outcomes.update(pair["outcomes"])
            for name, item in pair["examples"].items():
                examples.setdefault(name, item)
    return {
        "seeds": len(seeds),
        "planned": sum(outcomes.values()),
        "metrics": summarize_blocks(cfg, blocks, infer),
        "by_evidence": {
            k: {
                "pairs": sum(map(len, v.values())),
                "metrics": summarize_blocks(cfg, list(v.values()), False),
            }
            for k, v in evidence.items()
        },
        "change_visible": change,
        "outcomes": outcomes,
        "error_labels": labels,
        "first_failures": examples,
    }


def _contrasts(cfg, arms, infer):
    metrics = {k: {s: p["metrics"] for s, p in v.items()} for k, v in arms.items()}

    def contrast(left, right, name):
        a = metrics[left]
        b = metrics[right]
        if right == "interactive":
            a = {s: a[s] for s in b}
        return compare(cfg, a, b, name, infer=infer)

    result = {
        "long_minus_short": contrast("short", "long", "retention"),
        "gap16_minus_near": contrast("near", "gap16", "stale_misuse"),
        "check_minus_anchor": contrast("anchor", "check", "update_success"),
        "check_minus_anchor_pass": contrast("anchor", "check", "pair_pass"),
        "interactive_minus_short": contrast("short", "interactive", "pair_pass"),
    }
    if "repeat2" in arms:
        flips = 0
        for seed in arms["repeat2"]:
            pairs = [arms[name][seed] for name in ("anchor", "repeat2", "repeat3")]
            if any(p["inputs"] != pairs[0]["inputs"] for p in pairs):
                raise ValueError("repeat input mismatch")
            flips += len({p["metrics"]["pair_pass"]["numerator"] for p in pairs}) > 1
        result["repeat_disagreement"] = ratio(flips, len(arms["repeat2"]))
    return result


def report(db, cfg, phase):
    """Replay from the journal. Never infer on a partial or selected subset."""
    models = models_for(cfg, phase)
    metadata = {model: _empty() for model in models}
    groups = {model: defaultdict(dict) for model in models}
    for job in jobs(cfg, phase):
        trace = collect_pair(db, cfg, job)
        pair = _observe(metadata[job.model], job, trace)
        groups[job.model][job.cell][job.seed] = pair
        if job.plan.mode == "fixed":
            other = next(model for model in models if model != job.model)
            matched = groups[other][job.cell].get(job.seed)
            if matched and any(
                pair[k] != matched[k] for k in ("requests", "inputs", "conditions")
            ):
                raise ValueError("fixed comparison input mismatch")

    verified = all(
        v["version_checks"]["match"] == v["calls"] for v in metadata.values()
    )
    infer = phase == "main" and verified
    result = {
        "study_id": study_id(cfg),
        "protocol": cfg["version"],
        "phase": phase,
        "inference": infer,
        "models": {},
    }
    for model in models:
        arms = groups[model]
        cells = {k: _group(cfg, [v], infer) for k, v in arms.items()}
        result["models"][model] = {
            **metadata[model],
            "baseline": _group(cfg, [arms[k] for k in TASKS], infer),
            "all_conditions": _group(cfg, list(arms.values()), False)
            if phase == "pilot"
            else None,
            "cells": cells,
            "contrasts": _contrasts(cfg, arms, infer),
        }
    result["primary"] = {
        "left_model": models[0],
        "right_model": models[1],
        **compare(
            cfg,
            *(
                {s: p["metrics"] for s, p in groups[m]["anchor"].items()}
                for m in models
            ),
            "pair_pass",
            infer=infer,
            primary=True,
        ),
    }
    return result
