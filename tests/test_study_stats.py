"""Check propagation of denominators, dependence, direction and zero counts."""

import unittest

from echoshift.scoring import ratio
from echoshift.study.stats import (
    compare,
    exact_mcnemar,
    interval,
    summarize_blocks,
    wilson,
)

CFG = {"bootstrap_seed": 73002, "bootstrap_draws": 500}


def row(passed, valid=2):
    return {"pair_pass": ratio(int(passed), 1), "valid_coverage": ratio(valid, 2)}


class StatsTests(unittest.TestCase):
    def test_count_first_and_missing_denominator(self):
        blocks = [
            [{"metric": ratio(1, 1)}, {"metric": ratio(0, 9)}],
            [{"metric": ratio(0, 0)}],
        ]
        result = summarize_blocks(CFG, blocks, True)["metric"]
        self.assertEqual(result["rate"], 0.1)
        self.assertEqual(result["contributing_seeds"], 1)
        self.assertIsNone(result["ci95"])
        self.assertIsNone(summarize_blocks(CFG, blocks[1:], True)["metric"]["rate"])

    def test_mcnemar_exact_and_no_discordance(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(0, 6), 2 / 64)
        self.assertEqual(exact_mcnemar(6, 1), 16 / 128)
        self.assertEqual(exact_mcnemar(5, 5), 1)

    def test_pairing_by_seed_including_invalid_answers(self):
        a = {s: row(s < 3) for s in range(20)}
        b = {s: row(s < 9, 2 if s < 19 else 0) for s in reversed(range(20))}
        result = compare(CFG, a, b, "pair_pass", infer=True, primary=True)
        self.assertAlmostEqual(result["difference"], 0.30)
        self.assertEqual(result["p_exact"], 2 / 64)
        self.assertEqual(result["both_pairs_valid"], 19)
        self.assertEqual(result["right_only"], 6)
        self.assertEqual(result["coverage"][1]["denominator"], 40)
        self.assertNotIn("p_exact", compare(CFG, a, b, "pair_pass", infer=True))
        with self.assertRaises(ValueError):
            compare(CFG, a, {s + 1: r for s, r in b.items()}, "pair_pass")

    def test_same_resample_for_both_arms_and_low_support_suppression(self):
        x = [(i % 2, 1) for i in range(20)]
        self.assertIsNone(interval(CFG, x, x))
        low, high = interval(CFG, x)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(interval(CFG, x), [low, high])
        self.assertIsNone(interval(CFG, x[:-1] + [(0, 0)]))
        self.assertIsNone(interval(CFG, [(0, 1)] * 100))
        with self.assertRaises(ValueError):
            interval(CFG, x, x[:-1])

    def test_wilson_only_for_single_binary_pair_per_seed(self):
        self.assertAlmostEqual(wilson(0, 100)[1], 0.0369935, places=6)
        blocks = [[row(True)] for _ in range(20)]
        single = summarize_blocks(CFG, blocks, True)
        self.assertGreater(single["pair_pass"]["ci95"][0], 0.83)
        self.assertIsNone(
            summarize_blocks(CFG, [b * 5 for b in blocks], True)["pair_pass"]["ci95"]
        )
