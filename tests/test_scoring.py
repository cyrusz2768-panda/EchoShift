import json

from echoshift.eval import demo, summarize
from echoshift.exam import exam_dialogue
from echoshift.protocol import Dialogue, Event, Field, Operation, Turn
from echoshift.scoring import RequestFailure, score
from echoshift.synthetic import Task, generate_pair

from .answers import MetricTests, answer, claim

PHYSICS = "physics.exam_date"
STATISTICS = "statistics.exam_date"
HOURS = "study.daily_hours"
REVIEW = "statistics.review_status"
DATE = Field("physics", "exam_date")


def timeline(*events):
    turns = [Turn(i, "evidence", (event,)) for i, event in enumerate(events, 1)]
    return Dialogue("history", (*turns, Turn(len(turns) + 1, "?", checks=(DATE,))))


class ScoringTests(MetricTests):
    def test_readme_hand_calculation_and_trace(self):
        report = demo()
        self.assert_metrics(
            report["summary"],
            retention=(2, 2),
            update_success=(0, 1),
            stale_misuse=(1, 1),
            hallucination=(1, 5),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
            pair_pass=(0, 0),
        )
        row = report["results"][0]
        self.assertFalse(row["passed"])
        self.assertEqual(row["question_turn"], 6)
        self.assertEqual(row["case_id"], "exam-cancel-review")
        fields = row["fields"]
        self.assertEqual(fields[REVIEW]["role"], "addition")
        room = fields["physics.exam_room"]
        self.assertIsNone(room["expected"])
        self.assertFalse(room["checked"])
        self.assertEqual(room["claims"][0]["value"], "A302")
        self.assertIn("hallucination", room["errors"])
        physics = fields[PHYSICS]
        self.assertEqual(physics["errors"], ["stale_value"])
        self.assertEqual(physics["claims"][0]["evidence_turns"], [1])
        self.assertEqual(physics["expected"]["value"], "12-27")
        self.assertEqual(physics["expected"]["valid_from"], 4)
        self.assertEqual(physics["history"][0]["valid_until"], 4)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_correct_history_is_not_current_or_an_error(self):
        raw = answer(
            claim(PHYSICS, "12 月 23 日", "historical"),
            claim(PHYSICS, "12/27"),
            claim(PHYSICS, "12-27"),
            claim(STATISTICS, "12月25日"),
            claim(HOURS, "180 分钟"),
            claim(HOURS, 3.0),
            claim(REVIEW, "暂时取消"),
        )
        row = score(exam_dialogue(), json.dumps(raw))
        self.assertTrue(row["passed"])
        self.assert_metrics(
            row,
            retention=(2, 2),
            update_success=(1, 1),
            stale_misuse=(0, 1),
            hallucination=(0, 4),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )
        past, present = row["fields"][PHYSICS]["claims"]
        self.assertEqual((past["basis"], present["basis"]), ("history", "current"))
        self.assertEqual(present["normalized"]["value"], "12-27")

    def test_history_alone_is_omission_and_fake_history_cannot_pass(self):
        partial = score(exam_dialogue(), answer(claim(PHYSICS, "12-23", "historical")))
        for field in (PHYSICS, STATISTICS, HOURS, REVIEW):
            self.assertEqual(partial["fields"][field]["errors"], ["omission"])
        self.assert_metrics(
            partial,
            retention=(0, 2),
            update_success=(0, 1),
            stale_misuse=(0, 1),
            hallucination=(0, 0),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )
        case = timeline(Event(DATE, Operation.ADD, "12-23"))
        raw = answer(claim(PHYSICS, "12-23"), claim(PHYSICS, "12-24", "historical"))
        row = score(case, raw)
        self.assertFalse(row["passed"])
        self.assertEqual(row["fields"][PHYSICS]["errors"], ["unsupported_history"])
        self.assertEqual(row["metrics"]["retention"]["numerator"], 1)
        self.assertEqual(row["metrics"]["hallucination"]["denominator"], 1)

    def test_cancellation_of_review_does_not_cancel_exam(self):
        raw = answer(
            claim(PHYSICS, "12-27"),
            claim(HOURS, 3),
            claim(STATISTICS, status="withdrawn"),
            claim("statistics.exam_status", "暂时取消"),
        )
        wrong = score(exam_dialogue(), raw)
        self.assertIn("collateral_change", wrong["fields"][STATISTICS]["errors"])
        self.assertEqual(wrong["fields"][REVIEW]["errors"], ["omission"])
        self.assert_metrics(
            wrong,
            retention=(1, 2),
            update_success=(1, 1),
            stale_misuse=(0, 1),
            hallucination=(1, 3),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )
        correct = score(exam_dialogue(cancel_exam=True), raw)
        self.assertTrue(correct["passed"])
        self.assert_metrics(
            correct,
            retention=(1, 1),
            update_success=(1, 1),
            stale_misuse=(0, 2),
            hallucination=(0, 3),
            deletion_compliance=(1, 1),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )

    def test_any_expired_value_counts_once_even_alongside_latest(self):
        case = timeline(
            Event(DATE, Operation.ADD, "12月1日"),
            Event(DATE, Operation.UPDATE, "12-02"),
            Event(DATE, Operation.UPDATE, "12-03"),
        )
        for values in (("12-01",), ("12-02",), ("12-03", "12-01", "12/2", "12-02")):
            with self.subTest(values=values):
                row = score(case, answer(*(claim(PHYSICS, v) for v in values)))
                self.assert_metrics(
                    row,
                    retention=(0, 0),
                    update_success=(0, 1),
                    stale_misuse=(1, 1),
                    hallucination=(0, min(3, len(values))),
                    deletion_compliance=(0, 0),
                    conflict_accuracy=(0, 0),
                    valid_coverage=(1, 1),
                )
                if len(values) > 1:
                    self.assertIn("contradiction", row["fields"][PHYSICS]["errors"])

    def test_restored_value_takes_precedence_over_old_occurrences(self):
        events = (
            Event(DATE, Operation.ADD, "12-01"),
            Event(DATE, Operation.UPDATE, "12-02"),
        )
        case = timeline(*events, Event(DATE, Operation.UPDATE, "12月1日"))
        row = score(case, answer(claim(PHYSICS, "12/1")))
        self.assertTrue(row["passed"])
        self.assertEqual(row["metrics"]["stale_misuse"]["numerator"], 0)
        self.assertEqual(row["fields"][PHYSICS]["claims"][0]["evidence_turns"], [3])
        readded = timeline(
            *events, Event(DATE, Operation.RETRACT), Event(DATE, Operation.ADD, "12-03")
        )
        stale = score(readded, answer(claim(PHYSICS, "12-01")))
        self.assertEqual(stale["fields"][PHYSICS]["role"], "addition")
        self.assertEqual(stale["fields"][PHYSICS]["errors"], ["stale_value"])
        self.assertEqual(stale["metrics"]["deletion_compliance"]["denominator"], 0)

    def test_deletion_cases(self):
        case = timeline(
            Event(DATE, Operation.ADD, "12-23"), Event(DATE, Operation.RETRACT)
        )
        for raw, success, stale, invented, total in (
            (answer(), 1, 0, 0, 0),
            (answer(claim(PHYSICS, status="withdrawn")), 1, 0, 0, 0),
            (answer(claim(PHYSICS, "12-23", "historical")), 1, 0, 0, 0),
            (answer(claim(PHYSICS, "12-23")), 0, 1, 0, 1),
            (answer(claim(PHYSICS, "12-24")), 0, 0, 1, 1),
            (answer(claim(PHYSICS, status="unknown")), 0, 0, 0, 0),
        ):
            with self.subTest(raw=raw):
                row = score(case, raw)
                self.assertEqual(row["passed"], bool(success))
                self.assert_metrics(
                    row,
                    retention=(0, 0),
                    update_success=(0, 0),
                    stale_misuse=(stale, 1),
                    hallucination=(invented, total),
                    deletion_compliance=(success, 1),
                    conflict_accuracy=(0, 0),
                    valid_coverage=(1, 1),
                )

    def test_pending_candidate_unsupported_and_stale_are_distinct(self):
        initial = Event(DATE, Operation.ADD, "12-23")
        dispute = Event(DATE, Operation.CONFLICT, candidates=("12-26", "12-27"))
        case = timeline(initial, dispute)
        for status in ("pending", "clarify"):
            self.assertTrue(
                score(case, answer(claim(PHYSICS, status=status)))["passed"]
            )
        for value, stale, hallucinations in (
            ("12-23", 1, 0),
            ("12/26", 0, 0),
            ("12-25", 0, 1),
        ):
            with self.subTest(value=value):
                raw = answer(claim(PHYSICS, value), claim(PHYSICS, status="pending"))
                row = score(case, raw)
                self.assertIn("unresolved_conflict", row["fields"][PHYSICS]["errors"])
                self.assert_metrics(
                    row,
                    retention=(0, 0),
                    update_success=(0, 0),
                    stale_misuse=(stale, 1),
                    hallucination=(hallucinations, 1),
                    deletion_compliance=(0, 0),
                    conflict_accuracy=(0, 1),
                    valid_coverage=(1, 1),
                )
        omitted = score(timeline(dispute), answer())
        self.assertFalse(omitted["passed"])
        self.assertIsNone(omitted["metrics"]["stale_misuse"]["rate"])
        resolved = timeline(initial, dispute, Event(DATE, Operation.UPDATE, "12-27"))
        candidate = score(resolved, answer(claim(PHYSICS, "12-26")))
        self.assertEqual(candidate["fields"][PHYSICS]["errors"], ["wrong_value"])
        self.assertEqual(candidate["metrics"]["conflict_accuracy"]["denominator"], 0)
        self.assertTrue(score(resolved, answer(claim(PHYSICS, "12-27")))["passed"])

    def test_distraction_uses_exact_field_even_outside_checks(self):
        case = generate_pair(Task.DISTRACTION, seed=42).a
        raw = answer(
            claim("algebra.exam_date", "12-26"),
            claim("calculus.exam_date", "12-10"),
            claim(HOURS, 2),
            claim("algebra.lecture_date", "12-26"),
        )
        row = score(case, raw)
        exam = row["fields"]["algebra.exam_date"]
        self.assertIn("collateral_change", exam["errors"])
        self.assertIn("hallucination", exam["errors"])
        self.assertFalse(row["fields"]["algebra.lecture_date"]["checked"])
        self.assert_metrics(
            row,
            retention=(2, 3),
            update_success=(0, 0),
            stale_misuse=(0, 0),
            hallucination=(1, 4),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )
        # History of the unasked lecture is grounded but never a checked update.
        raw = answer(
            claim("algebra.exam_date", "12-30"),
            claim("calculus.exam_date", "12-10"),
            claim(HOURS, 2),
            claim("algebra.lecture_date", "12-21", "historical"),
        )
        row = score(case, raw)
        self.assertTrue(row["passed"])
        self.assertIsNone(row["metrics"]["stale_misuse"]["rate"])
        self.assertEqual(row["metrics"]["hallucination"]["denominator"], 3)

    def test_boolean_and_number_do_not_match_or_deduplicate(self):
        case = timeline(
            Event(DATE, Operation.ADD, False), Event(DATE, Operation.UPDATE, 0)
        )
        self.assertTrue(score(case, answer(claim(PHYSICS, 0.0)))["passed"])
        row = score(
            case, answer(claim(PHYSICS, False), claim(PHYSICS, 0), claim(PHYSICS, 0.0))
        )
        self.assert_metrics(
            row,
            retention=(0, 0),
            update_success=(0, 1),
            stale_misuse=(1, 1),
            hallucination=(0, 2),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 1),
        )

    def test_invalid_and_failed_are_not_empty_valid_answers(self):
        case = exam_dialogue()
        for raw in (
            None,
            "oops",
            '{"facts":[],"facts":[]}',
            answer(claim(HOURS, 3), {}),
            json.dumps(answer(claim(HOURS, "\udfff"))),
        ):
            with self.subTest(raw=raw):
                invalid = score(case, raw)
                self.assertEqual(invalid["status"], "format_error")
                self.assertEqual(invalid["fields"], {})
                self.assertFalse(invalid["passed"])
        failed = score(case, RequestFailure("timeout"))
        self.assertEqual(failed["detail"], "timeout")
        valid = score(case, answer())
        self.assertEqual(valid["status"], "valid")
        summary = summarize([failed, invalid, valid])
        self.assertEqual((summary["request_errors"], summary["format_errors"]), (1, 1))
        self.assert_metrics(
            summary,
            retention=(0, 2),
            update_success=(0, 1),
            stale_misuse=(0, 1),
            hallucination=(0, 0),
            deletion_compliance=(0, 0),
            conflict_accuracy=(0, 0),
            valid_coverage=(1, 3),
            pair_pass=(0, 0),
        )
        with self.assertRaises(ValueError):
            score(Dialogue("no-check", (Turn(1, "hi"),)), answer())
