"""Hand-entered answer fixtures. Never read annotations or reference results."""

import unittest


def claim(field, value=None, status="active"):
    entity, attribute = field.split(".")
    fact = {"entity": entity, "attribute": attribute, "status": status}
    if value is not None:
        fact["value"] = value
    return fact


def answer(*facts):
    return {"facts": list(facts)}


class MetricTests(unittest.TestCase):
    def assert_metrics(self, result, **counts):
        self.assertEqual(set(result["metrics"]), set(counts))
        for name, (n, d) in counts.items():
            with self.subTest(metric=name):
                self.assertEqual(
                    result["metrics"][name],
                    {"numerator": n, "denominator": d, "rate": n / d if d else None},
                )
