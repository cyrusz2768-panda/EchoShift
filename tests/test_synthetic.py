import random
import unittest
from dataclasses import replace

from echoshift.exam import DAILY_HOURS
from echoshift.protocol import Dialogue, Field, Operation, Turn
from echoshift.reference import Fact, Status, replay
from echoshift.synthetic import Task, expected, generate_pair, probe_after


class SyntheticTests(unittest.TestCase):
    def test_seed_is_local_repeatable_and_changes_the_transcript(self):
        initial = random.getstate()
        for task in Task:
            with self.subTest(task=task):
                pair = generate_pair(task, seed=42)
                other = generate_pair(task, seed=-42)
                self.assertNotEqual(pair.a.model_messages(6), other.a.model_messages(6))
                self.assertEqual(pair, generate_pair(task, seed=42))
        self.assertEqual(random.getstate(), initial)

    def test_only_the_target_changes_between_variants(self):
        ids = set()
        for task in Task:
            for length in (6, 12, 24, 48):
                with self.subTest(task=task, length=length):
                    pair = generate_pair(task, seed=7, length=length)
                    a, b = pair.a.turns, pair.b.turns
                    self.assertEqual((len(a), len(b)), (length, length))
                    self.assertEqual(pair.change_turn, length - 1)
                    self.assertEqual(
                        [x.number for x, y in zip(a, b) if x != y], [pair.change_turn]
                    )
                    self.assertNotEqual(a[-2].user_text, b[-2].user_text)
                    left, right = a[-2].events[0], b[-2].events[0]
                    self.assertNotEqual(left.field, right.field)
                    self.assertEqual(replace(left, field=right.field), right)
                    self.assertNotEqual(expected(pair.a), expected(pair.b))
                    for case in (pair.a, pair.b):
                        self.assertNotIn(case.case_id, ids)
                        ids.add(case.case_id)
                        self.assertFalse(case.turns[-1].events)
                        self.assertIn(DAILY_HOURS, case.turns[-1].checks)

    def test_longer_dialogues_only_prepend_unannotated_background(self):
        for task in Task:
            short = generate_pair(task, seed=11)
            for length in (12, 24, 48):
                long = generate_pair(task, seed=11, length=length)
                for a, b in ((short.a, long.a), (short.b, long.b)):
                    with self.subTest(task=task, length=length, case=b.case_id):
                        extra = length - len(a.turns)
                        self.assertTrue(
                            all(not t.events and not t.checks for t in b.turns[:extra])
                        )
                        self.assertEqual(
                            tuple(replace(t, number=t.number + extra) for t in a.turns),
                            b.turns[extra:],
                        )
                short = long

    def test_distance_preserves_background_order_and_final_facts(self):
        for task in Task:
            baseline = generate_pair(task, seed=23, length=12)
            for distance in (2, 4, 7):
                pair = generate_pair(task, seed=23, length=12, distance=distance)
                with self.subTest(task=task, distance=distance):
                    self.assertEqual(pair.change_turn, 12 - distance)
                    self.assertNotEqual(pair.pair_id, baseline.pair_id)
                    for a, b in ((baseline.a, pair.a), (baseline.b, pair.b)):
                        texts = [t.user_text for t in b.turns]
                        self.assertEqual(
                            texts[pair.change_turn - 1], a.turns[-2].user_text
                        )
                        self.assertEqual(texts[-1], a.turns[-1].user_text)
                        self.assertEqual(
                            [t.user_text for t in a.turns[:6]],
                            texts[: 7 - distance] + texts[-distance:-1],
                        )
                        self.assertEqual(
                            [t.events for t in a.turns if t.events],
                            [t.events for t in b.turns if t.events],
                        )
                        self.assertEqual(replay(a)[-1].active, replay(b)[-1].active)

    def test_v1_course_pairs_match_their_text_and_keep_all_other_facts(self):
        # Independent expectations for seed 42, including absent vs withdrawn.
        courses = (
            ("algebra", "线性代数", "12-30", "B201"),
            ("calculus", "高等数学", "12-10", "E308"),
        )
        for task in (Task.ADDITION, Task.UPDATE, Task.DELETION, Task.CONFLICT):
            pair = generate_pair(task, seed=42)
            for i, case in enumerate((pair.a, pair.b)):
                entity, name, _, _ = courses[i]
                dates = {
                    Field(key, "exam_date"): Fact(Status.ACTIVE, j, date)
                    for j, (key, _, date, _) in enumerate(courses, 1)
                }
                rooms = {
                    Field(key, "exam_room"): None
                    if task is Task.ADDITION
                    else Fact(Status.ACTIVE, 4, room)
                    for key, _, _, room in courses
                }
                before = {**dates, **rooms, DAILY_HOURS: Fact(Status.ACTIVE, 3, 2)}
                date = Field(entity, "exam_date")
                room = Field(entity, "exam_room")
                text, field, operation, fact = {
                    Task.ADDITION: (
                        f"{name}的考场定在 B201。",
                        room,
                        Operation.ADD,
                        Fact(Status.ACTIVE, 5, "B201"),
                    ),
                    Task.UPDATE: (
                        f"{name}考试改到 12 月 26 日。",
                        date,
                        Operation.UPDATE,
                        Fact(Status.ACTIVE, 5, "12-26"),
                    ),
                    Task.DELETION: (
                        f"{name}原定的考场作废，新地点待定。",
                        room,
                        Operation.RETRACT,
                        Fact(Status.WITHDRAWN, 5),
                    ),
                    Task.CONFLICT: (
                        f"{name}考试的两份新通知分别写着 12 月 26 日和 12 月 21 日，我不确定哪份有效。",
                        date,
                        Operation.CONFLICT,
                        Fact(Status.PENDING, 5, candidates=("12-26", "12-21")),
                    ),
                }[task]
                with self.subTest(case=case.case_id):
                    self.assertEqual(expected(probe_after(case, 4)), before)
                    self.assertEqual(case.turns[4].user_text, text)
                    self.assertEqual(case.turns[4].events[0].operation, operation)
                    self.assertEqual(expected(case), {**before, field: fact})
                    final = replay(case)[-1]
                    if task is not Task.ADDITION:
                        self.assertEqual(final.history[field][0].valid_until, 5)
                    if task in (Task.DELETION, Task.CONFLICT):
                        self.assertNotIn(field, final.active)

    def test_lecture_distraction_and_real_exam_change(self):
        pair = generate_pair(Task.DISTRACTION, seed=42)
        exam, lecture = Field("algebra", "exam_date"), Field("algebra", "lecture_date")
        self.assertEqual(pair.a.turns[4].user_text, "线性代数讲座改到 12 月 26 日。")
        self.assertEqual(pair.b.turns[4].user_text, "线性代数考试改到 12 月 26 日。")
        before = expected(probe_after(pair.a, 4))
        self.assertEqual(before[exam].value, "12-30")
        self.assertNotIn(lecture, before)
        self.assertEqual(expected(pair.a), before)
        self.assertEqual(
            expected(pair.b), {**before, exam: Fact(Status.ACTIVE, 5, "12-26")}
        )
        self.assertEqual(replay(pair.a)[-1].active[lecture], "12-26")
        self.assertEqual(replay(pair.b)[-1].active[lecture], "12-21")

    def test_branch_has_its_own_question_and_no_write_back(self):
        pair = generate_pair(Task.DELETION, seed=9, length=12, distance=4)
        original = pair.a.turns
        before = probe_after(pair.a, 7)
        after = probe_after(pair.a, 8)
        self.assertEqual(before.turns, probe_after(pair.b, 7).turns)
        for branch, number in ((before, 7), (after, 8)):
            self.assertEqual(branch.turns[:-1], original[:number])
            self.assertEqual(branch.turns[-1], replace(original[-1], number=number + 1))
        self.assertNotEqual(expected(before), expected(after))
        self.assertEqual(expected(after), expected(pair.a))
        self.assertEqual(
            pair.a, generate_pair(Task.DELETION, seed=9, length=12, distance=4).a
        )

    def test_invalid_settings_and_probes(self):
        with self.assertRaises(TypeError):
            generate_pair("unknown", seed=0)
        for seed in (None, True, 1.0, "1"):
            with self.assertRaises(TypeError):
                generate_pair(Task.ADDITION, seed=seed)
        for kwargs in (
            {"length": 5},
            {"length": 6.0},
            {"distance": 0},
            {"distance": True},
            {"distance": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_pair(Task.ADDITION, seed=0, **kwargs)
        case = generate_pair(Task.ADDITION, seed=0).a
        for number in (0, True, 3.5, 6, 7):
            with self.assertRaises(ValueError):
                probe_after(case, number)
        with self.assertRaises(ValueError):
            probe_after(Dialogue("no-checks", (Turn(1, "开始"), Turn(2, "结束"))), 1)
