import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from echoshift.eval import evaluate, main, summarize, verify_sample
from echoshift.generate import model_request, request_id

from .answers import MetricTests, answer, claim
from .test_generate import export

ALG = "algebra.exam_date"
CALC = "calculus.exam_date"
AROOM = "algebra.exam_room"
CROOM = "calculus.exam_room"
HOURS = claim("study.daily_hours", 2)
D1, D2 = claim(ALG, "12-30"), claim(CALC, "12-10")
R1, R2 = claim(AROOM, "B201"), claim(CROOM, "E308")
NEW1, NEW2 = claim(ALG, "12-26"), claim(CALC, "12-26")

# Written directly from the seed-42 prompts, no use of expected() or replay().
CORRECT = {
    "addition": (
        answer(D1, D2, R1, HOURS),
        answer(D1, D2, claim(CROOM, "B201"), claim(AROOM, status="unknown"), HOURS),
    ),
    "update": (answer(NEW1, D2, R1, R2, HOURS), answer(D1, NEW2, R1, R2, HOURS)),
    "deletion": (
        answer(D1, D2, claim(AROOM, status="withdrawn"), R2, HOURS),
        answer(D1, D2, R1, HOURS),
    ),
    "conflict": (
        answer(claim(ALG, status="pending"), D2, R1, R2, HOURS),
        answer(D1, claim(CALC, status="clarify"), R1, R2, HOURS),
    ),
    "distraction": (answer(D1, D2, HOURS), answer(NEW1, D2, HOURS)),
}


def dataset(*args):
    args = ("--seed", "42", *args)
    inputs = export(*args)
    refs = export(*args, "--reference")
    responses = [
        {
            "request_id": ref["request_id"],
            "answer": CORRECT[ref["task"]][ref["variant"] == "B"],
        }
        for ref in refs
    ]
    return inputs, refs, responses


class EvaluationTests(MetricTests):
    def test_readme_batch_example(self):
        inputs, refs, _ = dataset("--task", "update")
        path = Path(__file__).resolve().parents[1] / "examples/update-42.answers.jsonl"
        responses = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        report = evaluate(inputs, refs, responses)
        self.assertEqual([r["passed"] for r in report["results"]], [True, False])
        self.assert_metrics(
            report["summary"],
            retention=(8, 8),
            update_success=(1, 2),
            stale_misuse=(1, 2),
            hallucination=(0, 11),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(2, 2),
            pair_pass=(0, 1),
        )

    def test_all_five_pairs_have_hand_counted_totals(self):
        inputs, refs, responses = dataset()
        report = evaluate(inputs, refs, reversed(responses))
        self.assertEqual(report, evaluate(inputs, refs, responses))
        self.assertEqual(len(report["results"]), 10)
        self.assertTrue(all(r["passed"] for r in report["results"]))
        self.assert_metrics(
            report["summary"],
            retention=(35, 35),
            update_success=(3, 3),
            stale_misuse=(0, 7),
            hallucination=(0, 40),
            deletion_compliance=(2, 2),
            conflict_accuracy=(2, 2),
            valid_coverage=(10, 10),
            pair_pass=(5, 5),
        )
        for row, ref in zip(report["results"], refs):
            for key in set(ref) - {"expected"}:
                self.assertEqual(row[key], ref[key])
            self.assertNotIn("expected", row)

    def test_micro_counts_partial_answers_bad_json_and_timeout(self):
        inputs, refs, rows = dataset()
        rows[0]["answer"] = answer(D1, D2, HOURS)  # Addition A omits only the new room.
        rows[2]["answer"] = answer(D1, NEW1, HOURS, claim("extra.room", "A302"))
        rows[3]["answer"] = "{bad"
        rows[4]["answer"] = answer(claim(AROOM, "G100"))
        rows[5] = {"request_id": rows[5]["request_id"], "error": "timeout"}
        rows[6]["answer"] = answer(NEW1)  # One of the proposed dates.
        report = evaluate(inputs, refs, rows)
        summary = report["summary"]
        self.assertEqual(summary["planned"], 10)
        self.assertEqual(summary["valid"], 8)
        self.assertEqual(summary["format_errors"], 1)
        self.assertEqual(summary["request_errors"], 1)
        self.assertEqual([p["passed"] for p in summary["pairs"]], [False] * 4 + [True])
        self.assertEqual(report["results"][5]["detail"], "timeout")
        self.assert_metrics(
            summary,
            retention=(16, 27),
            update_success=(1, 2),
            stale_misuse=(1, 5),
            hallucination=(2, 23),
            deletion_compliance=(0, 1),
            conflict_accuracy=(1, 2),
            valid_coverage=(8, 10),
            pair_pass=(1, 5),
        )

    def test_unanswered_plans_stay_in_coverage_and_pair_denominators(self):
        inputs, refs, rows = dataset("--task", "update")
        report = evaluate(inputs, refs, rows[:1])
        self.assertEqual(report["results"][1]["detail"], "missing_response")
        self.assert_metrics(
            report["summary"],
            retention=(4, 4),
            update_success=(1, 1),
            stale_misuse=(0, 1),
            hallucination=(0, 5),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 2),
            pair_pass=(0, 1),
        )
        empty = evaluate([], [], [])
        self.assertEqual(empty["summary"]["planned"], 0)
        for metric in empty["summary"]["metrics"].values():
            self.assertEqual(metric, {"numerator": 0, "denominator": 0, "rate": None})

    def test_same_text_different_checkpoint_or_variant_never_collides(self):
        inputs, refs, answers = [], [], []
        for checkpoint in ("before", "after", "final"):
            batch, plan, rows = dataset("--task", "update", "--checkpoint", checkpoint)
            inputs.extend(batch)
            refs.extend(plan)
            answers.extend(rows)
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(inputs[2:4], inputs[4:])
        self.assertEqual(len({r["request_id"] for r in refs}), 6)
        # The future correction is a fabrication in a before-probe.
        answers[1]["answer"] = answer(D1, D2, R1, R2, HOURS)
        report = evaluate(inputs, refs, answers)
        before, _, after = report["results"][:3]
        self.assertEqual(before["question_turn"], 5)
        self.assertEqual(len(before["fields"][ALG]["history"]), 1)
        self.assertEqual(before["fields"][ALG]["expected"]["value"], "12-30")
        self.assertEqual(before["fields"][ALG]["errors"], ["hallucination"])
        self.assertIsNone(before["last_change_turn"])
        self.assertEqual(after["last_change_turn"], 5)
        self.assertEqual(after["fields"][ALG]["expected"]["value"], "12-26")
        self.assertEqual(report["summary"]["metrics"]["pair_pass"]["rate"], 2 / 3)
        self.assertEqual(report["summary"]["metrics"]["stale_misuse"]["denominator"], 4)

    def test_verify_against_prefix_and_reject_wrong_input_or_reference(self):
        inputs, refs, rows = dataset("--task", "update")
        for req, ref in zip(inputs, refs):
            probe = verify_sample(req, ref)
            self.assertEqual(model_request(probe), req)
            self.assertEqual(
                request_id(ref["case_id"], "final", req), ref["request_id"]
            )
            self.assertEqual(set(req), {"messages"})
        for bad in (
            inputs[::-1],
            [dict(inputs[0], expected=refs[0]["expected"]), inputs[1]],
            [{"messages": inputs[0]["messages"][:-1]}, inputs[1]],
            export("--task", "update", "--seed", "3"),
        ):
            with self.subTest(inputs=bad), self.assertRaisesRegex(ValueError, "input"):
                evaluate(bad, refs, rows)
        for key, value in (
            ("version", "v0"),
            ("case_id", "wrong"),
            ("variant", "C"),
            ("checkpoint", "future"),
            ("seed", True),
            ("pair_id", "different"),
            ("request_id", refs[1]["request_id"]),
            ("expected", {}),
            ("distance", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(inputs, [dict(refs[0], **{key: value}), refs[1]], rows)
        tampered = deepcopy(refs)
        tampered[1]["expected"][ALG]["valid_from"] = True  # True == 1 in Python.
        with self.assertRaisesRegex(ValueError, "reference"):
            evaluate(inputs, tampered, rows)
        del refs[0]["request_id"]
        with self.assertRaisesRegex(ValueError, "re-export"):
            evaluate(inputs, refs, rows)

    def test_reference_is_private_and_not_the_grading_oracle(self):
        inputs, refs, rows = dataset("--task", "update")
        refs[0]["expected"][ALG]["value"] = "12-30"
        with self.assertRaisesRegex(ValueError, "reference"):
            evaluate(inputs, refs, rows)
        with patch("echoshift.generate.expected", side_effect=AssertionError):
            self.assertEqual(export("--seed", "42", "--task", "update"), inputs)
        self.assertNotIn(refs[0]["request_id"], json.dumps(inputs))
        self.assertNotIn("intervention", json.dumps(inputs))

    def test_reject_duplicate_unknown_unpaired_or_malformed_records(self):
        inputs, refs, rows = dataset("--task", "deletion")
        for args in (
            (inputs, refs[:-1], rows),
            (inputs[:-1], refs, rows),
            (inputs[:1], refs[:1], rows[:1]),
            (inputs * 2, refs * 2, rows),
            (inputs, refs, rows * 2),
            (inputs, refs, [{"answer": ""}]),
            (inputs, refs, [{"request_id": "wrong", "answer": ""}]),
            (inputs, refs, [dict(rows[0], error="timeout")]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)
        scored = evaluate(inputs, refs, rows)["results"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(scored * 2)

    def test_cli_reproducible_report_and_fail_closed_for_bad_files(self):
        inputs, refs, rows = dataset("--task", "update")
        with TemporaryDirectory() as directory:
            paths = [Path(directory, name) for name in ("i", "r", "a")]
            for path, batch in zip(paths, (inputs, refs, rows)):
                path.write_text(
                    "".join(json.dumps(r) + "\n" for r in batch), encoding="utf-8"
                )
            args = [
                "--inputs",
                str(paths[0]),
                "--references",
                str(paths[1]),
                "--answers",
                str(paths[2]),
            ]
            outputs = [
                subprocess.check_output(
                    [sys.executable, "-m", "echoshift.eval", *args],
                    env=dict(os.environ, PYTHONHASHSEED=seed),
                )
                for seed in ("1", "2")
            ]
            self.assertEqual(*outputs)
            self.assertEqual(json.loads(outputs[0]), evaluate(inputs, refs, rows))
            for broken in ("{bad", "null", '{"answer":1,"answer":2}', "{}"):
                paths[2].write_text(broken, encoding="utf-8")
                with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        main(args)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertEqual(out.getvalue(), "")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--demo", "--inputs", "i"])
        with redirect_stdout(StringIO()) as out:
            main(["--demo"])
        self.assertEqual(
            json.loads(out.getvalue())["summary"]["metrics"]["hallucination"]["rate"],
            0.2,
        )
