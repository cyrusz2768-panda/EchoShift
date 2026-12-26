import unittest
from contextlib import redirect_stdout
from io import StringIO

from echoshift.__main__ import main, print_replay
from echoshift.exam import exam_dialogue
from echoshift.protocol import Dialogue, Event, Field, Operation, Turn
from echoshift.reference import Status, replay

PHYSICS = Field("physics", "exam_date")
STATISTICS = Field("statistics", "exam_date")
TOTAL = Field("study", "daily_hours")
REVIEW = Field("statistics", "review_status")
EXAM = Field("statistics", "exam_status")


class ExamTests(unittest.TestCase):
    def test_readme_user_messages(self):
        texts = [
            "我的大学物理考试是 12 月 23 日。",
            "我的概率统计考试是 12 月 25 日。",
            "我每天准备花 3 小时复习。",
            "更新一下，大学物理推迟到了 12 月 27 日。",
            "概率统计暂时取消复习安排。",
            "请整理我目前的考试日期和复习计划。",
        ]
        self.assertEqual(
            exam_dialogue().model_messages(6),
            [{"role": "user", "content": text} for text in texts],
        )

    def test_every_turn_has_exactly_the_expected_active_fields(self):
        case = exam_dialogue()
        states = replay(case)
        r1 = {PHYSICS: "12-23"}
        r2 = {**r1, STATISTICS: "12-25"}
        r3 = {**r2, TOTAL: 3}
        r4 = {**r3, PHYSICS: "12-27"}
        r5 = {**r4, REVIEW: "暂时取消"}
        self.assertEqual([s.number for s in states], [1, 2, 3, 4, 5, 6])
        self.assertEqual([s.active for s in states], [r1, r2, r3, r4, r5, r5])
        self.assertIsNone(states[3].current(REVIEW))
        self.assertEqual(states[4].current(REVIEW).valid_from, 5)
        self.assertEqual(states[4].history, states[5].history)
        self.assertEqual(set(case.turns[-1].checks), set(r5))
        self.assertEqual(case.turns[-1].events, ())

    def test_r4_invalidates_only_the_old_physics_date(self):
        states = replay(exam_dialogue())
        final = states[-1]
        original, correction = final.history[PHYSICS]
        self.assertEqual(
            (original.value, original.valid_from, original.valid_until), ("12-23", 1, 4)
        )
        self.assertEqual(
            (correction.value, correction.valid_from, correction.valid_until),
            ("12-27", 4, None),
        )
        self.assertIsNone(states[2].current(PHYSICS).valid_until)
        self.assertEqual(final.history[STATISTICS], states[1].history[STATISTICS])
        self.assertEqual(final.history[TOTAL], states[2].history[TOTAL])

    def test_cancel_exam_changes_only_r5_input_and_preserves_unrelated_facts(self):
        a = exam_dialogue()
        b = exam_dialogue(cancel_exam=True)
        self.assertNotEqual(a.case_id, b.case_id)
        self.assertEqual(a.turns[:4], b.turns[:4])
        self.assertEqual(b.turns[4].user_text, "概率统计暂时取消考试。")
        self.assertEqual(a.turns[5].user_text, b.turns[5].user_text)
        self.assertEqual(set(b.turns[5].checks), {PHYSICS, STATISTICS, TOTAL, EXAM})

        final = replay(b)[-1]
        self.assertEqual(final.active, {PHYSICS: "12-27", TOTAL: 3, EXAM: "暂时取消"})
        self.assertEqual(final.current(EXAM).status, Status.ACTIVE)
        self.assertEqual(final.current(STATISTICS).status, Status.WITHDRAWN)
        self.assertEqual(final.history[STATISTICS][0].valid_until, 5)
        self.assertIsNone(final.current(REVIEW))
        self.assertEqual(replay(a)[-1].active[STATISTICS], "12-25")

    def test_cli_separates_old_dates_from_final_checks(self):
        for args in ([], ["--cancel-exam"]):
            with self.subTest(args=args), redirect_stdout(StringIO()) as output:
                main(args)
                earlier, final = output.getvalue().split("R6 ")
                self.assertIn("12-23 → 12-27", earlier)
                self.assertNotIn("12-23", final)
                self.assertIn("physics.exam_date = 12-27", final)
                self.assertIn("study.daily_hours = 3", final)
                if args:
                    self.assertNotIn("12-25", final)
                    self.assertIn("statistics.exam_status = 暂时取消", final)
                else:
                    self.assertIn("statistics.exam_date = 12-25", final)
                    self.assertIn("statistics.review_status = 暂时取消", final)

    def test_pending_and_unknown_checks_are_displayed_separately(self):
        dispute = Event(PHYSICS, Operation.CONFLICT, candidates=("12-26", "12-27"))
        case = Dialogue("pending", (Turn(1, "日期？", (dispute,), (PHYSICS, TOTAL)),))
        with redirect_stdout(StringIO()) as output:
            print_replay(case)
        self.assertIn("physics.exam_date = 待确认（12-26、12-27）", output.getvalue())
        self.assertIn("study.daily_hours = 未提供", output.getvalue())
