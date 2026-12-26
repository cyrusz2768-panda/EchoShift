import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

from echoshift.generate import main
from echoshift.protocol import Dialogue, Event, Field, Operation
from echoshift.synthetic import Task, generate_pair


def export(*args):
    with redirect_stdout(StringIO()) as output:
        main(list(args))
    return [json.loads(line) for line in output.getvalue().splitlines()]


class ExportTests(unittest.TestCase):
    def test_model_rows_are_exactly_the_user_transcripts_in_reference_order(self):
        args = ("--seed", "42", "-1", "--length", "6", "12", "24", "48")
        with patch("echoshift.generate.expected", side_effect=AssertionError):
            requests = export(*args)
        references = export(*args, "--reference")
        self.assertEqual(len(requests), 80)
        self.assertEqual(len(references), len(requests))
        self.assertEqual(len({ref["case_id"] for ref in references}), len(requests))
        for request, ref in zip(requests, references):
            pair = generate_pair(
                Task(ref["task"]), seed=ref["seed"], length=ref["length"]
            )
            case = {"A": pair.a, "B": pair.b}[ref["variant"]]
            with self.subTest(case=case.case_id):
                self.assertEqual(ref["case_id"], case.case_id)
                self.assertEqual(ref["pair_id"], pair.pair_id)
                self.assertEqual(ref["question_turn"], len(case.turns))
                self.assertEqual(
                    request,
                    {
                        "messages": [
                            {"role": "user", "content": t.user_text} for t in case.turns
                        ]
                    },
                )
                self.assertEqual(
                    set(ref["expected"]), {str(k) for k in case.turns[-1].checks}
                )
                text = "\n".join(m["content"] for m in request["messages"])
                for private in (pair.pair_id, *ref["expected"]):
                    self.assertNotIn(private, text)
                self.assertIn(
                    request["messages"][-1]["content"],
                    {
                        "请分别列出两门课目前的考试日期和考场，再写出我每天的复习总时长。",
                        "请列出两门课目前的考试日期和我每天的复习总时长。",
                    },
                )

    def test_private_annotations_and_current_answer_cannot_change_model_input(self):
        args = ("--task", "conflict", "--seed", "42")
        clean = export(*args)
        pair = generate_pair(Task.CONFLICT, seed=42)
        *prefix, change, question = pair.a.turns
        field = Field("hidden", "key")
        secret = Event(field, Operation.CONFLICT, candidates=("secret-a", "secret-b"))
        case = Dialogue(
            "private-id",
            (
                *prefix,
                replace(change, events=(secret,)),
                replace(question, checks=(field,), assistant_text="private answer"),
            ),
        )
        altered = replace(pair, a=case, pair_id="private-pair")
        with patch("echoshift.generate.generate_pair", return_value=altered):
            ref = export(*args, "--reference")[0]
            self.assertEqual(
                ref["expected"]["hidden.key"]["candidates"], ["secret-a", "secret-b"]
            )
            self.assertEqual(export(*args), clean)

    def test_probe_cuts_off_future_turns_and_replays_only_visible_evidence(self):
        args = ("--length", "12", "--distance", "4", "--task", "update", "--seed", "42")
        final = export(*args)[0]["messages"]
        for checkpoint, number, value in (
            ("before", 8, "12-30"),
            ("after", 9, "12-26"),
            ("final", 12, "12-26"),
        ):
            with self.subTest(checkpoint=checkpoint):
                command = (*args, "--checkpoint", checkpoint)
                request = export(*command)[0]
                ref = export(*command, "--reference")[0]
                self.assertEqual(
                    request, {"messages": [*final[: number - 1], final[-1]]}
                )
                self.assertEqual(ref["question_turn"], number)
                self.assertEqual(ref["checkpoint"], checkpoint)
                self.assertEqual(ref["expected"]["algebra.exam_date"]["value"], value)

    def test_unprovided_withdrawn_and_pending_are_distinct_in_json(self):
        refs = export("--seed", "42", "--reference")
        rows = {ref["task"]: ref["expected"] for ref in refs if ref["variant"] == "A"}
        self.assertIsNone(rows["addition"]["calculus.exam_room"])
        withdrawn = rows["deletion"]["algebra.exam_room"]
        self.assertEqual(withdrawn["status"], "withdrawn")
        self.assertIsNone(withdrawn["value"])
        pending = rows["conflict"]["algebra.exam_date"]
        self.assertEqual(pending["status"], "pending")
        self.assertIsNone(pending["value"])
        self.assertEqual(pending["candidates"], ["12-26", "12-21"])

    def test_jsonl_is_byte_identical_across_hash_seeds(self):
        command = [
            sys.executable,
            "-m",
            "echoshift.generate",
            "--seed",
            "17",
            "--length",
            "24",
        ]
        for view in ([], ["--reference"]):
            first, second = (
                subprocess.check_output(
                    [*command, *view], env=dict(os.environ, PYTHONHASHSEED=seed)
                )
                for seed in ("1", "2")
            )
            self.assertEqual(first, second)

    def test_bad_arguments_fail_before_emitting_any_partial_dataset(self):
        for args in (
            ("--seed", "1", "1"),
            ("--length", "6", "6"),
            ("--length", "12", "5"),
            ("--length", "12", "6", "--distance", "2"),
            ("--task", "bad"),
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                redirect_stdout(StringIO()) as output,
            ):
                with self.assertRaises(SystemExit) as error:
                    main(list(args))
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(output.getvalue(), "")
