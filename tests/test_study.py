"""No live service or tokenizer required, even with credentials in the environment."""

import json
import os
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from echoshift.generate import reference_sample
from echoshift.models import KEY_ENV, ModelClient, Reply
from echoshift.offline import MockModel
from echoshift.runner import RunPlan, run
from echoshift.study.analysis import report
from echoshift.study.budget import budget, estimate
from echoshift.study.design import MOCKS, MODELS, jobs, load_config, seeds, study_id
from echoshift.study.figures import export_counts, figure
from echoshift.study.journal import collect_pair, journal
from echoshift.synthetic import Task, generate_pair
from echoshift.trace import replay_trace


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_jobs_are_disjoint_across_phases_and_order_is_reproducible(self):
        planned = list(jobs(self.cfg, "main"))
        self.assertEqual(len(planned), 2920)
        self.assertEqual(len({j.key for j in planned}), 2920)
        self.assertEqual(planned, list(jobs(self.cfg, "main")))
        self.assertEqual(len(list(jobs(self.cfg, "pilot"))), 30)
        self.assertFalse(set(seeds(self.cfg, "pilot")) & set(seeds(self.cfg, "main")))
        for left, right in zip(planned[::2], planned[1::2]):
            self.assertEqual(left.plan, right.plan)
            self.assertNotEqual(left.model, right.model)
            if left.cell in ("interactive", "repeat2", "repeat3"):
                self.assertLess(left.seed, 1020)

    def test_duplicate_condition_overlap_or_retries_refused(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "design.json"
            for change in (
                lambda c: c.update(pilot_seeds=[1001]),
                lambda c: c["cells"].update(long=c["cells"]["near"]),
                lambda c: c["settings"].update(retries=1),
                lambda c: c["cells"]["anchor"].update(checkpoints=["after"]),
            ):
                cfg = load_config()
                change(cfg)
                path.write_text(json.dumps(cfg))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_fixed_input_diversity_and_target_course_frequencies(self):
        inputs = defaultdict(Counter)
        targets = Counter()
        for job in jobs(self.cfg, "main"):
            p = job.plan
            if (
                job.model != MODELS[0]
                or p.mode != "fixed"
                or job.cell.startswith("repeat")
            ):
                continue
            pair = generate_pair(
                Task(p.tasks[0]),
                seed=job.seed,
                length=p.lengths[0],
                distance=p.distances[0],
            )
            for variant in ("A", "B"):
                dialogue, ref = reference_sample(pair, variant, "final")
                messages = tuple(t.user_text for t in dialogue.turns)
                inputs[job.cell][messages[-(p.context_turns or len(messages)) :]] += 1
                if job.cell == "anchor":
                    targets.update(
                        k.split(".")[0]
                        for k, value in ref["expected"].items()
                        if value and value["valid_from"] == pair.change_turn
                    )
        self.assertEqual(
            targets,
            {
                "physics": 36,
                "algorithms": 35,
                "databases": 35,
                "calculus": 34,
                "statistics": 32,
                "algebra": 28,
            },
        )
        for name, frequencies in inputs.items():
            self.assertEqual(sum(frequencies.values()), 200)
            self.assertEqual(
                set(frequencies.values()), {2} if name == "hidden" else {1}
            )

    def test_snapshot_costs_and_stress_totals(self):
        plan = budget(self.cfg)
        frozen = json.loads(Path("docs/m7/budget.json").read_text())
        self.assertEqual(frozen["study_id"], study_id(self.cfg))
        self.assertEqual(frozen["encoding"], "o200k_base")
        for phase, calls, checks in (("pilot", 80, 60), ("main", 6240, 5840)):
            totals = plan[phase]["combined"]
            self.assertEqual((totals["calls"], totals["checks"]), (calls, checks))
            self.assertEqual(totals["stress_output"], calls * 512)
            self.assertEqual(plan[phase]["stress_usd"], frozen[phase]["stress_usd"])
            self.assertGreater(plan[phase]["stress_usd"], plan[phase]["usd"])
        self.assertAlmostEqual(frozen["main"]["usd"], 16.647306)
        self.assertAlmostEqual(frozen["pilot"]["usd"], 0.18119075)

    def test_budget_counts_visible_prefix_and_assistant_replay(self):
        plan = RunPlan(tasks=("update",), mode="interactive", context_turns=3)
        # 6 calls per side, up to 2 prior assistants. Zero out known text.
        totals = estimate(plan, self.cfg, lambda s: 0)
        histories = 0 + 1 + 2 + 2 + 2 + 2
        self.assertEqual(
            totals["input"], 2 * (6 * 3 + (12 + 2 * histories) * 4 + histories * 24)
        )
        self.assertEqual(totals["output"], 2 * (5 * 24 + 200))
        self.assertEqual(totals["calls"], 12)

    def test_prompt_changes_actual_input_but_not_sample_or_old_plan(self):
        base = RunPlan(tasks=("update",))
        alt = replace(base, prompt_version="exam-check-v1")
        a, b = run(base), run(alt)
        self.assertNotIn("prompt_version", a["plan"])
        self.assertEqual(a["results"], b["results"])
        self.assertNotEqual(a["conditions_id"], b["conditions_id"])
        self.assertNotEqual(a["calls"][0]["input_id"], b["calls"][0]["input_id"])
        self.assertEqual(replay_trace(b), b)
        with self.assertRaises(ValueError):
            replace(base, prompt_version="free text")


class JournalTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.cfg = load_config()
        self.adapter = MockModel("correct", **self.cfg["settings"])
        self.job = next(
            j
            for j in jobs(self.cfg, "demo")
            if j.cell == "interactive" and j.model == MOCKS[0]
        )

    def open(self):
        return journal(self.root, self.cfg, "demo", create=True)

    def test_completed_pair_and_failures_never_resent(self):
        with (
            self.open() as db,
            patch.object(self.adapter, "complete", side_effect=TimeoutError) as call,
        ):
            trace = collect_pair(db, self.cfg, self.job, self.adapter)
            self.assertEqual(trace["summary"]["outcomes"], {"upstream_error": 2})
            self.assertEqual(
                trace["summary"]["by_evidence"]["unavailable"]["planned"], 2
            )
            self.assertEqual(
                trace["summary"]["metrics"]["valid_coverage"]["denominator"], 2
            )
            self.assertEqual(call.call_count, 2)
            self.assertEqual(collect_pair(db, self.cfg, self.job, self.adapter), trace)
            self.assertEqual(call.call_count, 2)
        self.assertEqual(
            (self.root / "observations.sqlite3").stat().st_mode & 0o777, 0o600
        )

    def test_resume_after_committed_main_turn_reconstructs_history(self):
        from echoshift.study import journal as storage

        original = storage._observe

        def stop_before_second(db, key, pos, *args):
            if pos == 2:
                raise KeyboardInterrupt
            return original(db, key, pos, *args)

        with (
            self.open() as db,
            patch.object(storage, "_observe", stop_before_second),
            self.assertRaises(KeyboardInterrupt),
        ):
            collect_pair(db, self.cfg, self.job, self.adapter)
        with (
            self.open() as db,
            patch.object(self.adapter, "complete", wraps=self.adapter.complete) as call,
        ):
            trace = collect_pair(db, self.cfg, self.job, self.adapter)
            self.assertEqual(call.call_count, 11)
            self.assertEqual(trace["calls"][1]["messages"][2]["role"], "assistant")
            self.assertEqual(replay_trace(trace), trace)

    def test_interruption_after_dispatch_blocks_resume(self):
        with (
            self.open() as db,
            patch.object(ModelClient, "invoke", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            collect_pair(db, self.cfg, self.job, self.adapter)
        with self.assertRaisesRegex(ValueError, "unresolved"), self.open():
            self.fail("must not reopen unresolved journal")

    def test_reject_corruption_or_parameter_drift_before_dispatch(self):
        with self.open() as db:
            collect_pair(db, self.cfg, self.job, self.adapter)
            with db:
                db.execute("UPDATE calls SET reply='{}' WHERE position=1")
            with patch.object(
                ModelClient, "invoke", side_effect=AssertionError
            ) as call:
                with self.assertRaises(ValueError):
                    collect_pair(db, self.cfg, self.job, self.adapter)
                with self.assertRaises(ValueError):
                    collect_pair(db, self.cfg, self.job, MockModel("correct"))
                call.assert_not_called()
        self.cfg["order_seed"] += 1
        with self.assertRaises(ValueError), self.open():
            self.fail("configuration drift")

    def test_no_partial_analysis_and_no_mock_substitution(self):
        with self.open() as db:
            with self.assertRaises(ValueError):
                report(db, self.cfg, "demo")
            with self.assertRaises(ValueError):
                collect_pair(db, self.cfg, next(jobs(self.cfg, "pilot")), self.adapter)
        with self.assertRaises(ValueError), journal(self.root, self.cfg, "pilot"):
            self.fail("mixed phases")

    def test_guard_isolates_replies_before_persistence(self):
        for secret in ("demo@example.org", "test-environment-value"):
            with (
                TemporaryDirectory() as tmp,
                patch.dict(os.environ, {KEY_ENV: "test-environment-value"}),
            ):
                with (
                    journal(Path(tmp), self.cfg, "demo", create=True) as db,
                    patch.object(self.adapter, "complete", return_value=Reply(secret)),
                ):
                    trace = collect_pair(db, self.cfg, self.job, self.adapter)
                    self.assertEqual(
                        trace["summary"]["call_errors"], {"sensitive_response": 2}
                    )
                    self.assertNotIn(secret, json.dumps(trace))
                self.assertNotIn(
                    secret.encode(), (Path(tmp) / "observations.sqlite3").read_bytes()
                )

    def test_demo_rebuilds_public_artifacts_without_network_or_raw_text(self):
        adapters = {
            MOCKS[0]: self.adapter,
            MOCKS[1]: MockModel("stale", **self.cfg["settings"]),
        }
        with patch(
            "echoshift.chat.HTTPSConnection", side_effect=AssertionError
        ) as conn:
            with self.open() as db:
                for job in jobs(self.cfg, "demo"):
                    collect_pair(db, self.cfg, job, adapters[job.model])
            with (
                journal(self.root, self.cfg, "demo") as db,
                patch.object(ModelClient, "invoke") as call,
            ):
                data = report(db, self.cfg, "demo")
                call.assert_not_called()
            conn.assert_not_called()
        self.assertFalse(data["inference"])
        self.assertNotIn("p_exact", data["primary"])
        right = data["models"][MOCKS[1]]
        self.assertEqual(right["calls"], 132)
        self.assertEqual(right["baseline"]["error_labels"], {"stale_value": 9})
        self.assertEqual(right["baseline"]["metrics"]["pair_pass"]["denominator"], 15)
        self.assertEqual(right["baseline"]["metrics"]["pair_pass"]["numerator"], 9)
        self.assertEqual(right["cells"]["partial"]["change_visible"], {"visible": 6})
        self.assertEqual(right["cells"]["hidden"]["change_visible"], {"hidden": 6})
        self.assertEqual(right["cells"]["hidden"]["by_evidence"]["hidden"]["pairs"], 3)
        self.assertEqual(right["contrasts"]["repeat_disagreement"]["denominator"], 3)
        self.assertEqual(data["primary"]["left_only"], 3)
        for field in (
            "messages",
            "raw_answer",
            "request_id",
            "endpoint",
            "refusal_text",
            "input_id",
        ):
            self.assertNotIn(field, json.dumps(data))
        csv = StringIO()
        export_counts(data, csv)
        self.assertEqual(csv.getvalue(), Path("docs/m7/demo.csv").read_text())
        self.assertEqual(figure(data, self.cfg), Path("docs/m7/demo.svg").read_text())
