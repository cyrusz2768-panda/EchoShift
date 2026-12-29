"""Micro-ratios and inference on independent seed blocks, never on fields."""

from functools import lru_cache
from math import ceil, comb, sqrt
from random import Random

from ..scoring import ratio


def exact_mcnemar(left_only, right_only):
    """Two-sided conditional test on discordant binary pairs."""
    n = left_only + right_only
    tail = sum(comb(n, i) for i in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def wilson(x, n):
    z = 1.959963984540054
    mid = x + z**2 / 2
    half = z * sqrt(x * (n - x) / n + z**2 / 4)
    return [max(0.0, (mid - half) / (n + z**2)), min(1.0, (mid + half) / (n + z**2))]


def pooled(counts):
    return ratio(sum(x for x, _ in counts), sum(n for _, n in counts))


@lru_cache(maxsize=3)
def _draws(n, seed, draws):
    rng = Random(seed)
    return [rng.choices(range(n), k=n) for _ in range(draws)]


def interval(cfg, left, right=None):
    """Equal-tail empirical percentile interval for a ratio or paired R - L.

    Each element is (numerator, denominator) for one whole seed. Zero-opportunity
    blocks remain in the sampling population. Skip undefined replicates only.
    """
    if right is not None and len(left) != len(right):
        raise ValueError("unmatched seeds")
    arms = [left] if right is None else [left, right]
    if any(sum(d > 0 for _, d in arm) < 20 for arm in arms):
        return None
    arrays = [tuple(zip(*arm)) for arm in arms]
    if all(len(set(arm)) == 1 for arm in arms):
        return None
    samples = []
    draws = cfg["bootstrap_draws"]
    for indices in _draws(len(left), cfg["bootstrap_seed"], draws):
        rates = []
        for x, n in arrays:
            denominator = sum(map(n.__getitem__, indices))
            if not denominator:
                break
            rates.append(sum(map(x.__getitem__, indices)) / denominator)
        else:
            samples.append(rates[-1] - rates[0] if len(arms) == 2 else rates[0])
    if len(samples) < 0.95 * draws:
        return None
    samples.sort()
    low, high = (samples[ceil(q * len(samples)) - 1] for q in (0.025, 0.975))
    return [low, high] if high > low else None


def summarize_blocks(cfg, blocks, infer):
    """Each block holds all paired M3 summaries for a seed in this group."""
    metrics = {}
    for name in blocks[0][0]:
        counts = [
            (
                sum(pair[name]["numerator"] for pair in block),
                sum(pair[name]["denominator"] for pair in block),
            )
            for block in blocks
        ]
        metric = pooled(counts)
        metric["contributing_seeds"] = sum(d > 0 for x, d in counts)
        metric["ci95"] = None
        if infer:
            if name == "pair_pass" and all(d == 1 for x, d in counts):
                metric["ci95"] = wilson(metric["numerator"], len(blocks))
            else:
                metric["ci95"] = interval(cfg, counts)
        metrics[name] = metric
    return metrics


def compare(cfg, left, right, metric, *, infer=False, primary=False):
    """Match by seed after restricting both arms to the designed population."""
    if not left or left.keys() != right.keys():
        raise ValueError("unmatched seeds")
    keys = sorted(left)

    def counts(group, name):
        return [
            (group[k][name]["numerator"], group[k][name]["denominator"]) for k in keys
        ]

    a, b = (counts(group, metric) for group in (left, right))
    x, y = pooled(a), pooled(b)
    valid = [counts(group, "valid_coverage") for group in (left, right)]
    report = {
        "metric": metric,
        "seeds": len(keys),
        "both_pairs_valid": sum(i == n and j == m for (i, n), (j, m) in zip(*valid)),
        "coverage": [pooled(arm) for arm in valid],
        "left": x,
        "right": y,
        "difference": y["rate"] - x["rate"]
        if x["denominator"] and y["denominator"]
        else None,
        "ci95": interval(cfg, a, b) if infer else None,
    }
    if metric == "pair_pass":
        if any(n != 1 for _, n in a + b):
            raise ValueError("expected one planned pair per seed")
        l = sum(i > j for (i, _), (j, _) in zip(a, b))
        r = sum(j > i for (i, _), (j, _) in zip(a, b))
        report.update(left_only=l, right_only=r)
        if infer and primary:
            report["p_exact"] = exact_mcnemar(l, r)
    return report
