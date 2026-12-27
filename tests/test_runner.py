"""End-to-end checks of paired plans, experimental controls and fault isolation."""

import json
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from unittest.mock import patch

from echoshift.eval import evaluate
from echoshift.generate import model_request, reference_sample
from echoshift.models import ModelConfig, Reply
from echoshift.offline import MockModel
from echoshift.protocol import Event, Field, Operation
from echoshift.runner import CHECKPOINTS, PROMPT, RunPlan, run
from echoshift.synthetic import Task, generate_pair
from echoshift.trace import inspect_request, replay_trace

UPDATE = RunPlan(seeds=(42,), tasks=("update",))
ALL_PROBES = replace(UPDATE, lengths=(12,), distances=(4,), checkpoints=CHECKPOINTS)
DATE = "algebra.exam_date"


class Recorder:
    """Adversarial assistant statements and recognizable one-use probe replies."""

    def __init__(self, name="recorder", fail=None):
        self.config = ModelConfig(name)
        self.inputs = []
        self.fail = fail

    def complete(self, messages):
        self.inputs.append(messages)
        number = len(self.inputs)
        if number == self.fail:
            raise ConnectionError
        if messages[-1].content.startswith("请"):
            return Reply(f"probe-{number}")
        return Reply(f"main-{number} 线性代数考试改到 1 月 1 日。")


class RunnerTests(unittest.TestCase):
    def test_all_tasks_fixed_match_independent_m2_requests_and_m3_batch(self):
        plan = replace(ALL_PROBES, tasks=tuple(t.value for t in Task))
        trace = run(plan)
        self.assertEqual(len(trace["cases"]), 10)
        self.assertEqual(len(trace["calls"]), 30)
        self.assertEqual(trace["summary"]["outcomes"], {"correct": 30})
        self.assertEqual(len({r["request_id"] for r in trace["calls"]}), 30)
        inputs, references, answers = [], [], []
        for task in Task:
            pair = generate_pair(task, seed=42, length=12, distance=4)
            for variant in ("A", "B"):
                for checkpoint in CHECKPOINTS:
                    probe, ref = reference_sample(pair, variant, checkpoint)
                    call = trace["calls"][len(inputs)]
                    inputs.append(model_request(probe))
                    references.append(ref)
                    answers.append(
                        {"request_id": call["request_id"], "answer": call["raw_answer"]}
                    )
                    self.assertEqual(call["request_id"], ref["request_id"])
                    self.assertEqual(
                        call["messages"][0], {"role": "system", "content": PROMPT}
                    )
                    self.assertEqual(call["messages"][1:], inputs[-1]["messages"])
        m3 = evaluate(inputs, references, answers)
        for key, value in m3["summary"].items():
            self.assertEqual(trace["summary"][key], value)
        for old, row in zip(m3["results"], trace["results"]):
            self.assertEqual({key: row[key] for key in old}, old)

    def test_batches_use_cross_product_and_stable_experiment_identity(self):
        plan = RunPlan(seeds=(0, -17), lengths=(12, 24), distances=(1, 4))
        a = run(plan)
        b = run(plan, MockModel("stale"))
        c = run(replace(plan, context_turns=6))
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["conditions_id"], b["conditions_id"])
        self.assertNotEqual(a["conditions_id"], c["conditions_id"])
        self.assertEqual(len(a["results"]), 80)
        self.assertTrue(all(r["passed"] for r in a["results"]))
        self.assertEqual(a["summary"]["metrics"]["pair_pass"]["numerator"], 40)
        for first, second, third in zip(a["calls"], b["calls"], c["calls"]):
            self.assertEqual(first["request_id"], third["request_id"])
            self.assertEqual(first["input_id"], second["input_id"])
            self.assertNotEqual(first["input_id"], third["input_id"])
        self.assertNotEqual(
            run(UPDATE)["conditions_id"],
            run(UPDATE, MockModel(top_p=0.8))["conditions_id"],
        )

    def test_interactive_true_prefix_and_no_branch_or_variant_write_back(self):
        model = Recorder()
        plan = replace(ALL_PROBES, mode="interactive")
        trace = run(plan, model)
        calls = trace["calls"]
        self.assertEqual(len(calls), (11 + 3) * 2)
        self.assertEqual([c["turn"] for c in calls if c["checkpoint"]], [8, 9, 12] * 2)
        for original, saved in zip(model.inputs, calls):
            self.assertEqual([asdict(m) for m in original], saved["messages"])
            self.assertIsInstance(original, tuple)
            self.assertNotIn("probe-", str(saved["messages"]))
            self.assertEqual(sum(m.role == "user" for m in original), saved["turn"])
            self.assertEqual(
                sum(m.role == "assistant" for m in original), saved["turn"] - 1
            )
        with self.assertRaises(FrozenInstanceError):
            model.inputs[0][-1].content = "mutate"
        self.assertEqual(calls[0]["messages"], calls[14]["messages"])
        self.assertEqual(calls[1]["messages"][2]["content"], calls[0]["raw_answer"])
        self.assertEqual(calls[7]["messages"][:-1], calls[8]["messages"][:-1])
        self.assertNotIn("请分别列出", str(calls[8]["messages"]))
        self.assertNotIn("main-1 ", str(calls[15]["messages"]))
        self.assertEqual(trace["results"][0]["expected"][DATE]["value"], "12-30")
        self.assertEqual(trace["results"][1]["expected"][DATE]["value"], "12-26")
        self.assertEqual(trace["results"][5]["expected"][DATE]["value"], "12-30")
        fixed = run(ALL_PROBES)
        for actual, expected in zip(trace["cases"], fixed["cases"]):
            for state, original in zip(actual["turns"], expected["turns"]):
                self.assertIsNotNone(state["request_id"])
                self.assertEqual({**state, "request_id": None}, original)
        again = run(plan, model)
        self.assertEqual(calls[0]["messages"], again["calls"][0]["messages"])
        trace["cases"][0]["turns"][3]["history"].clear()
        self.assertTrue(again["cases"][0]["turns"][3]["history"])
        self.assertTrue(trace["cases"][1]["turns"][3]["history"])

    def test_same_prefix_after_and_final_are_independent_calls(self):
        plan = replace(UPDATE, checkpoints=("final", "after"), mode="interactive")
        trace = run(plan, Recorder())
        left, right = trace["calls"][5:7]
        self.assertEqual((left["checkpoint"], right["checkpoint"]), ("after", "final"))
        self.assertEqual(left["input_id"], right["input_id"])
        self.assertNotEqual(left["request_id"], right["request_id"])
        self.assertNotEqual(left["raw_answer"], right["raw_answer"])
        self.assertEqual(
            run(replace(plan, checkpoints=("before",)))["summary"]["calls"], 10
        )

    def test_annotation_and_identifier_substitution_cannot_change_any_payload(self):
        pair = generate_pair(Task.UPDATE, seed=42)
        *prefix, change, question = pair.a.turns
        hidden = Field("private", "marker")
        annotation = Event(hidden, Operation.ADD, "secret-value")
        altered = replace(
            pair.a,
            case_id="private-sample",
            turns=(
                *prefix,
                replace(change, events=(annotation,)),
                replace(question, checks=(hidden,), assistant_text="secret-answer"),
            ),
        )
        plan = replace(UPDATE, mode="interactive", checkpoints=CHECKPOINTS)
        clean = run(plan)
        with patch(
            "echoshift.runner.generate_pair",
            return_value=replace(pair, a=altered, pair_id="private-pair"),
        ):
            modified = run(plan)
        self.assertEqual(
            modified["results"][2]["expected"]["private.marker"]["value"],
            "secret-value",
        )
        self.assertEqual(
            [c["messages"] for c in clean["calls"]],
            [c["messages"] for c in modified["calls"]],
        )

    def test_truncation_keeps_whole_exchanges_and_reports_original_evidence(self):
        plan = replace(ALL_PROBES, mode="interactive", context_turns=6)
        trace = run(plan)
        before, after, final = trace["results"][:3]
        self.assertIsNone(before["evidence"]["change_visible"])
        self.assertTrue(after["evidence"]["all_visible"])
        self.assertTrue(final["evidence"]["change_visible"])
        self.assertFalse(final["evidence"]["all_visible"])
        self.assertEqual(
            final["evidence"]["fields"][DATE],
            [{"turn": 4, "visible": False}, {"turn": 8, "visible": True}],
        )
        self.assertEqual(trace["summary"]["by_evidence"]["visible"]["planned"], 4)
        self.assertEqual(trace["summary"]["by_evidence"]["hidden"]["planned"], 2)
        call = next(c for c in trace["calls"] if c["checkpoint"] == "final")
        self.assertTrue(call["truncated"])
        self.assertEqual(call["visible_turns"], list(range(7, 13)))
        self.assertEqual(
            [m["role"] for m in call["messages"]],
            ["system", *(["user", "assistant"] * 5), "user"],
        )
        short = run(replace(plan, context_turns=1))
        row = short["results"][2]
        self.assertFalse(row["evidence"]["change_visible"])
        self.assertEqual(row["evidence"]["visible_turns"], [])
        self.assertEqual(row["fields"][DATE]["expected"]["value"], "12-26")
        self.assertEqual(row["fields"][DATE]["errors"], ["omission"])

    def test_raw_normalization_and_independent_error_labels(self):
        correct = run(UPDATE)
        self.assertIn("12 月 26 日", correct["calls"][0]["raw_answer"])
        row = correct["results"][0]
        self.assertEqual(
            row["normalized_answer"][0],
            {
                "field": DATE,
                "index": 0,
                "status": "active",
                "type": "date",
                "value": "12-26",
            },
        )
        stale = run(UPDATE, MockModel("stale"))
        detail = stale["results"][0]["fields"][DATE]
        self.assertEqual(detail["errors"], ["stale_value"])
        self.assertEqual(detail["history"][0]["valid_until"], 5)
        self.assertEqual(detail["claims"][0]["evidence_turns"], [1])
        self.assertEqual(stale["summary"]["metrics"]["stale_misuse"]["numerator"], 2)
        made_up = run(UPDATE, MockModel("hallucination"))
        self.assertEqual(made_up["summary"]["metrics"]["hallucination"]["numerator"], 2)
        self.assertEqual(made_up["summary"]["outcomes"], {"memory_error": 2})
        self.assertIn(
            "hallucination",
            made_up["results"][0]["fields"]["study.daily_hours"]["errors"],
        )

    def test_unscored_outcomes_are_separate_and_remain_in_denominators(self):
        for scenario in (
            "format_error",
            "refusal",
            "timeout",
            "request_error",
            "network_error",
        ):
            with self.subTest(scenario=scenario):
                trace = run(UPDATE, MockModel(scenario))
                summary = trace["summary"]
                self.assertEqual(summary["outcomes"], {scenario: 2})
                self.assertEqual(
                    summary["format_errors"], 2 if scenario == "format_error" else 0
                )
                self.assertEqual(summary["metrics"]["retention"]["denominator"], 0)
                self.assertEqual(summary["metrics"]["valid_coverage"]["denominator"], 2)
                self.assertEqual(summary["metrics"]["pair_pass"]["rate"], 0.0)
                self.assertIsNone(trace["results"][0]["normalized_answer"])
                self.assertEqual(trace, replay_trace(trace))
                if scenario == "format_error":
                    self.assertTrue(
                        trace["calls"][0]["raw_answer"].startswith("这是我的回答。")
                    )
                if scenario == "refusal":
                    self.assertTrue(trace["calls"][0]["refusal"])
                    self.assertEqual(summary["request_errors"], 0)

    def test_provider_length_and_explicit_refusal_never_become_memory_errors(self):
        model = MockModel()
        replies = [
            Reply('{"facts":[]}', finish_reason="length"),
            Reply("抱歉，我无法回答。"),
        ]
        with patch.object(model, "complete", side_effect=replies):
            trace = run(UPDATE, model)
        self.assertEqual(
            trace["summary"]["outcomes"], {"output_truncated": 1, "refusal": 1}
        )
        self.assertEqual(
            [c["raw_answer"] for c in trace["calls"]], [r.text for r in replies]
        )

    def test_failed_main_turn_blocks_only_dependent_probes(self):
        plan = replace(UPDATE, mode="interactive", checkpoints=CHECKPOINTS)
        trace = run(plan, Recorder(fail=6))
        self.assertEqual(
            trace["summary"]["outcomes"], {"format_error": 4, "upstream_error": 2}
        )
        self.assertEqual(trace["summary"]["calls"], 14)
        self.assertEqual(trace["summary"]["metrics"]["pair_pass"]["denominator"], 3)
        self.assertEqual(trace["summary"]["by_evidence"]["unavailable"]["planned"], 4)
        for row in trace["results"][1:3]:
            detail = inspect_request(trace, row["request_id"])
            self.assertIsNone(detail["call"])
            self.assertEqual(detail["cause"]["error"], "network_error")
            self.assertEqual(detail["cause"]["turn"], 5)
            self.assertIsNone(row["evidence"]["all_visible"])
        self.assertEqual(replay_trace(trace), trace)

    def test_probe_failure_does_not_stop_the_main_turns(self):
        plan = replace(ALL_PROBES, mode="interactive")
        trace = run(plan, Recorder(fail=8))
        self.assertEqual(
            trace["summary"]["outcomes"], {"network_error": 1, "format_error": 5}
        )
        self.assertEqual(len(trace["calls"]), 28)
        self.assertTrue(all(r["blocked_by"] is None for r in trace["results"]))
        self.assertNotIn("network_error", json.dumps(trace["calls"][8]["messages"]))

    def test_invalid_cartesian_product_or_duplicates_rejected(self):
        for invalid in (
            {"tasks": ()},
            {"tasks": ("unknown",)},
            {"seeds": (1, 1)},
            {"seeds": (False,)},
            {"lengths": (6, 12), "distances": (1, 2)},
            {"distances": (0,)},
            {"lengths": (5,)},
            {"context_turns": 0},
            {"checkpoints": ("middle",)},
            {"mode": "other"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                RunPlan(**invalid)
