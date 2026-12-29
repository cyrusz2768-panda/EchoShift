"""Plan text tokens without inference. Never treat an estimate as an invoice."""

from collections import Counter
from decimal import Decimal
from functools import lru_cache

from ..runner import PROMPTS
from ..synthetic import Task, generate_pair
from .design import MODELS, jobs, study_id


def price(counts, rates, prefix=""):
    amount = sum(
        Decimal(str(rate)) * counts[prefix + side]
        for rate, side in zip(rates, ("input", "output"))
    )
    return float(amount / 1_000_000)


def estimate(plan, cfg, count):
    """Final-only protocol. Rebill each visible prefix, including assistant turns."""
    pair = generate_pair(
        Task(plan.tasks[0]),
        seed=plan.seeds[0],
        length=plan.lengths[0],
        distance=plan.distances[0],
    )
    costs = Counter(pairs=1, checks=2)
    t = cfg["planning_tokens"]
    cap = cfg["settings"]["max_tokens"]
    system = PROMPTS[plan.prompt_version]
    for side in (pair.a, pair.b):
        turns = side.turns
        for turn in turns if plan.mode == "interactive" else turns[-1:]:
            n = turn.number
            first = max(0, n - (plan.context_turns or n))
            texts = [system, *(r.user_text for r in turns[first:n])]
            history = n - first - 1 if plan.mode == "interactive" else 0
            overhead = t["request"] + (len(texts) + history) * t["message"]
            final = n == len(turns)
            costs.update(
                calls=1,
                input=overhead + sum(map(count, texts)) + history * t["main"],
                output=t["final" if final else "main"],
                stress_input=overhead
                + sum(len(s.encode()) for s in texts)
                + history * cap,
                stress_output=cap,
            )
    return costs


def budget(cfg, count=len, encoding="characters"):
    count = lru_cache(maxsize=8192)(count)
    report = {"study_id": study_id(cfg), "encoding": encoding}
    for phase in ("pilot", "main"):
        total = Counter()
        cells = {}
        for job in jobs(cfg, phase):
            if job.model != MODELS[0]:
                continue
            row = estimate(job.plan, cfg, count)
            total.update(row)
            cells.setdefault(job.cell, Counter()).update(row)
        prices = {
            model: {
                "usd": price(total, rates),
                "stress_usd": price(total, rates, "stress_"),
            }
            for model, rates in cfg["models_usd_per_million"].items()
        }
        report[phase] = {
            "per_model": total,
            "per_model_by_cell": cells,
            "prices": prices,
            "combined": {key: value * len(prices) for key, value in total.items()},
            "usd": round(sum(p["usd"] for p in prices.values()), 9),
            "stress_usd": round(sum(p["stress_usd"] for p in prices.values()), 9),
        }
    return report
