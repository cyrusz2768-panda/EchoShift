"""Planning scenarios only. This module cannot construct an inference client."""

from math import comb

from .stats import exact_mcnemar, wilson


def _binomial(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def power(n, difference, discordance=0.30):
    """Average over the possible sizes of the discordant subset."""
    p = (discordance + difference) / (2 * discordance)
    return sum(
        _binomial(n, k, discordance)
        * sum(
            _binomial(k, j, p) for j in range(k + 1) if exact_mcnemar(j, k - j) <= 0.05
        )
        for k in range(n + 1)
    )


def project(data, storage):
    """One full pilot per seed plus two anchor repeats on a fifth of seeds."""
    models = list(data["models"].values())
    if (
        len(models) != 2
        or data["phase"] != "pilot"
        or any(
            m["calls"] != 40 or m["telemetry"]["observed_calls"] != 40 for m in models
        )
    ):
        raise ValueError("incomplete timing sample")
    options = {}
    for n in (100, 50, 20):
        subset = n // 5
        seconds = 0
        for model in models:
            timings = model["telemetry"]["pairs_seconds"]
            seconds += (sum(timings.values()) - timings["interactive"]) * n
            seconds += (timings["interactive"] + 2 * timings["anchor"]) * subset
        pairs = 2 * (14 * n + 3 * subset)
        options[n] = {
            "seeds": n,
            "subset": subset,
            "pairs": pairs,
            "checks": pairs * 2,
            "calls": 2 * (28 * n + 16 * subset),
            "seconds": round(seconds, 2),
            "storage_mib": round(storage * pairs / 30 / 2**20, 2),
            "peak_model_bytes": max(m["telemetry"]["peak_bytes"] for m in models),
            "wilson_half_width": wilson(n // 2, n)[1] - 0.5,
            "power_at_10_15_20pp": [power(n, delta) for delta in (0.10, 0.15, 0.20)],
        }
    return options
