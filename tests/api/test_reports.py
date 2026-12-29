"""M6 projections retain M3 counts, M4 evidence and M5 session boundaries."""

from unittest.mock import patch

from echoshift.eval import summarize
from echoshift.offline import MockModel
from echoshift.runner import CHECKPOINTS

from .support import APITest

PLAN = {
    "seeds": [42],
    "tasks": ["update"],
    "lengths": [12],
    "distances": [4],
    "checkpoints": list(CHECKPOINTS),
    "mode": "interactive",
}


class Reports(APITest):
    def test_preflight_enforces_the_same_limits_without_enqueuing(self):
        self.start(max_calls=28, max_samples=2, max_turns=12)

        def estimate(**options):
            return self.client.post("/estimate", json=options, headers=self.auth)

        self.assertEqual(self.client.post("/estimate", json=PLAN).status_code, 401)
        self.assertEqual(estimate(**PLAN, provider="another").status_code, 422)
        self.assertEqual(estimate(distances=[2]).status_code, 422)
        preview = estimate(**PLAN).json()
        self.assertTrue(preview["within_budget"])
        self.assertEqual(
            (preview["total_samples"], preview["planned"], preview["call_budget"]),
            (2, 6, 28),
        )
        for extra in (
            {"seeds": [0, 1]},
            {"context_turns": 13},
            {"lengths": [48]},
            {"tasks": ["update", "conflict"]},
        ):
            options = {**PLAN, **extra}
            self.assertFalse(estimate(**options).json()["within_budget"])
            self.assertEqual(
                self.client.post("/runs", json=options, headers=self.auth).status_code,
                422,
            )
        self.assertEqual(self.get("/runs"), [])
        self.assertEqual(
            self.wait_for(self.create(**PLAN))["call_budget"], preview["call_budget"]
        )
        self.transport.assert_not_called()

    def test_breakdowns_across_multiple_pages_match_m3_and_m4(self):
        self.start()
        path = self.create(
            seeds=[0, 42],
            lengths=[12, 24],
            distances=[1, 4],
            checkpoints=list(CHECKPOINTS),
            context_turns=6,
            scenario="stale",
        )
        self.wait_for(path)
        export = self.get(path + "/export/trace")
        analysis = self.get(path + "/analysis")
        self.assertEqual(len(analysis["probes"]), 240)
        index = {p["request_id"]: p for p in analysis["probes"]}
        for call in export["calls"]:
            self.assertEqual(index[call["request_id"]]["input_id"], call["input_id"])
        for dimension, groups in analysis["groups"].items():
            self.assertEqual(sum(g["planned"] for g in groups.values()), 240)
            for key, group in groups.items():
                rows = [r for r in export["results"] if str(r[dimension]) == key]
                self.assertEqual(group["metrics"], summarize(rows)["metrics"])
                self.assertEqual(
                    group["metrics"]["pair_pass"]["denominator"] * 2, group["planned"]
                )
        self.assertEqual(set(export["summary"]["by_evidence"]), {"visible", "hidden"})

    def test_evidence_before_and_after_and_final_under_truncation(self):
        self.start()
        path = self.create(**PLAN, context_turns=6)
        self.wait_for(path)
        probes = self.get(path + "/analysis")["probes"]
        before, after, final = [
            self.get(path + "/timeline/" + p["request_id"]) for p in probes[:3]
        ]
        self.assertEqual([len(t["turns"]) for t in [before, after, final]], [7, 8, 11])
        self.assertNotIn("改到", str(before["turns"]))
        self.assertIn("改到", after["turns"][-1]["user_text"])
        self.assertEqual(final["turns"][7]["call"]["raw_answer"], "收到。")
        self.assertNotIn("messages", final["turns"][7]["call"])
        detail = final["detail"]
        self.assertEqual(detail, self.get(path + "/trace/" + probes[2]["request_id"]))
        self.assertEqual(detail["call"]["messages"][-1]["content"], final["question"])
        self.assertEqual(
            detail["result"]["evidence"]["fields"]["algebra.exam_date"],
            [{"turn": 4, "visible": False}, {"turn": 8, "visible": True}],
        )
        main = final["turns"][0]["request_id"]
        self.assertEqual(
            self.client.get(path + "/timeline/" + main, headers=self.auth).status_code,
            404,
        )

    def test_projection_is_private_scoped_to_run_and_unavailable_after_deletion(self):
        self.start()

        def run(scenario):
            path = self.create(**PLAN, scenario=scenario)
            self.wait_for(path)
            return path

        a, b = run("stale"), run("correct")
        probe = self.get(a + "/analysis")["probes"][2]
        self.assertEqual(probe["errors"], ["stale_value"])
        suffix = "/timeline/" + probe["request_id"]
        self.assertTrue(self.get(b + suffix)["detail"]["result"]["passed"])
        intruder = self.session()
        for endpoint in ("/analysis", suffix):
            self.assertEqual(self.client.get(a + endpoint).status_code, 401)
            self.assertEqual(
                self.client.get(a + endpoint, headers=intruder).status_code, 404
            )
            self.assertIn(
                "no-store",
                self.client.get(a + endpoint, headers=self.auth).headers[
                    "cache-control"
                ],
            )
        self.assertEqual(self.client.delete(a, headers=self.auth).status_code, 204)
        for endpoint in ("/analysis", suffix):
            self.assertEqual(
                self.client.get(a + endpoint, headers=self.auth).status_code, 404
            )
        self.assertEqual(self.get(b + suffix)["detail"]["result"]["outcome"], "correct")

    def test_blocked_invalid_and_fixed_questions_are_not_interchangeable(self):
        self.start()
        with patch.object(MockModel, "complete", side_effect=TimeoutError):
            blocked = self.create(**PLAN)
            self.wait_for(blocked)
        fixed = self.create(**{**PLAN, "mode": "fixed"}, scenario="format_error")
        self.wait_for(fixed)
        for path, outcome in [(blocked, "upstream_error"), (fixed, "format_error")]:
            report = self.get(path + "/analysis")
            metrics = report["groups"]["task"]["update"]["metrics"]
            self.assertIsNone(metrics["retention"]["rate"])
            self.assertEqual(metrics["pair_pass"]["denominator"], 3)
            self.assertEqual(metrics["valid_coverage"]["denominator"], 6)
            p = report["probes"][0]
            self.assertEqual(p["outcome"], outcome)
            timeline = self.get(path + "/timeline/" + p["request_id"])
            self.assertTrue(timeline["question"].startswith("请"))
            detail = timeline["detail"]
            if path == blocked:
                self.assertIsNone(p["input_id"])
                self.assertIsNone(detail["call"])
                self.assertEqual(detail["cause"]["error"], "timeout")
            else:
                self.assertTrue(all(t["call"] is None for t in timeline["turns"]))
                self.assertIn("这是我的回答", detail["call"]["raw_answer"])
