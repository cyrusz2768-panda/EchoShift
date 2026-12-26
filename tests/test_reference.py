import unittest
from dataclasses import FrozenInstanceError

from echoshift.protocol import Dialogue, Event, Field, Operation, Turn
from echoshift.reference import ReferenceState, Status, replay

DATE = Field("physics", "exam_date")
ROOM = Field("physics", "exam_room")
LECTURE = Field("physics", "lecture_date")
ADD_DATE = Event(DATE, Operation.ADD, "12-23")
CONFLICT = Event(DATE, Operation.CONFLICT, candidates=("12-26", "12-27"))


class ReferenceTests(unittest.TestCase):
    def test_new_state_is_empty_and_accepts_only_the_next_turn(self):
        initial = ReferenceState()
        self.assertEqual(initial.number, 0)
        self.assertEqual(initial.active, {})
        self.assertIsNone(initial.current(DATE))
        with self.assertRaisesRegex(ValueError, "expected R1"):
            initial.advance(Turn(2, "提前"))
        first = initial.advance(Turn(1, "日期", (ADD_DATE,)))
        with self.assertRaisesRegex(ValueError, "expected R2"):
            first.advance(Turn(1, "重复"))

    def test_multiple_updates_close_only_the_most_recent_version(self):
        case = Dialogue(
            "updates",
            (
                Turn(1, "最初日期", (ADD_DATE,)),
                Turn(2, "第一次修改", (Event(DATE, Operation.UPDATE, "12-25"),)),
                Turn(3, "日期？", checks=(DATE,)),
                Turn(4, "第二次修改", (Event(DATE, Operation.UPDATE, "12-27"),)),
            ),
        )
        first, second, third, fourth = replay(case)
        self.assertEqual(
            [(f.value, f.valid_from, f.valid_until) for f in fourth.history[DATE]],
            [("12-23", 1, 2), ("12-25", 2, 4), ("12-27", 4, None)],
        )
        self.assertIsNone(first.current(DATE).valid_until)
        self.assertEqual(second.history, third.history)
        self.assertIsNone(third.current(DATE).valid_until)
        self.assertEqual(fourth.active, {DATE: "12-27"})

    def test_withdrawal_keeps_evidence_until_an_explicit_readdition(self):
        assigned, withdrawn, reassigned = replay(
            Dialogue(
                "room",
                (
                    Turn(
                        1, "考场 A302", (ADD_DATE, Event(ROOM, Operation.ADD, "A302"))
                    ),
                    Turn(2, "考场作废，待定", (Event(ROOM, Operation.RETRACT),)),
                    Turn(3, "新考场 B201", (Event(ROOM, Operation.ADD, "B201"),)),
                ),
            )
        )
        self.assertEqual(assigned.active[ROOM], "A302")
        self.assertEqual(withdrawn.active, {DATE: "12-23"})
        self.assertEqual(withdrawn.current(ROOM).status, Status.WITHDRAWN)
        self.assertIsNone(withdrawn.current(ROOM).value)
        self.assertEqual(withdrawn.history[ROOM][0].valid_until, 2)
        self.assertEqual(reassigned.history[ROOM][1].valid_until, 3)
        self.assertEqual(reassigned.active, {DATE: "12-23", ROOM: "B201"})

    def test_conflict_suspends_old_value_until_explicit_clarification(self):
        before, pending, resolved = replay(
            Dialogue(
                "notice",
                (
                    Turn(1, "原日期", (ADD_DATE,)),
                    Turn(2, "两份通知相互矛盾", (CONFLICT,)),
                    Turn(3, "确定是 27 日", (Event(DATE, Operation.UPDATE, "12-27"),)),
                ),
            )
        )
        self.assertEqual(before.active, {DATE: "12-23"})
        self.assertEqual(pending.active, {})
        self.assertEqual(pending.current(DATE).status, Status.PENDING)
        self.assertIsNone(pending.current(DATE).value)
        self.assertEqual(pending.current(DATE).candidates, ("12-26", "12-27"))
        self.assertEqual(pending.history[DATE][0].valid_until, 2)
        self.assertEqual(resolved.history[DATE][1].valid_until, 3)
        self.assertEqual(resolved.active, {DATE: "12-27"})
        self.assertEqual(resolved.current(DATE).candidates, ())

    def test_initial_conflict_can_be_withdrawn(self):
        pending = ReferenceState().advance(Turn(1, "日期待确认", (CONFLICT,)))
        withdrawn = pending.advance(
            Turn(2, "通知均撤回", (Event(DATE, Operation.RETRACT),))
        )
        self.assertEqual(pending.current(DATE).status, Status.PENDING)
        self.assertEqual(withdrawn.current(DATE).status, Status.WITHDRAWN)
        self.assertEqual(withdrawn.current(DATE).candidates, ())
        self.assertEqual(withdrawn.active, {})

    def test_distractions_and_model_replies_cannot_change_the_exam(self):
        first, second, third = replay(
            Dialogue(
                "lecture",
                (
                    Turn(1, "考试日期", (ADD_DATE,)),
                    Turn(
                        2, "物理讲座 27 日", (Event(LECTURE, Operation.ADD, "12-27"),)
                    ),
                    Turn(3, "考试呢？", assistant_text="考试改到 27 日。"),
                ),
            )
        )
        self.assertEqual(first.history[DATE], second.history[DATE])
        self.assertEqual(second.history, third.history)
        self.assertEqual(third.active, {DATE: "12-23", LECTURE: "12-27"})

    def test_illegal_state_changes_report_turn_and_field(self):
        initial = ReferenceState()
        active = initial.advance(Turn(1, "已知", (ADD_DATE,)))
        pending = initial.advance(Turn(1, "待确认", (CONFLICT,)))
        retract = Event(DATE, Operation.RETRACT)
        withdrawn = active.advance(Turn(2, "已撤回", (retract,)))
        update = Event(DATE, Operation.UPDATE, "12-27")
        for state, event in (
            (initial, update),
            (initial, retract),
            (active, ADD_DATE),
            (pending, ADD_DATE),
            (withdrawn, update),
            (withdrawn, retract),
        ):
            number = state.number + 1
            error = self.assertRaisesRegex(
                ValueError, f"R{number}: physics[.]exam_date"
            )
            with self.subTest(state=state, event=event), error:
                state.advance(Turn(number, "无效标注", (event,)))

    def test_invalid_second_event_does_not_change_the_first_field(self):
        state = ReferenceState().advance(Turn(1, "原日期", (ADD_DATE,)))
        bad_turn = Turn(
            2,
            "修改日期并撤回未提供的考场",
            (Event(DATE, Operation.UPDATE, "12-27"), Event(ROOM, Operation.RETRACT)),
        )
        with self.assertRaisesRegex(ValueError, "exam_room"):
            state.advance(bad_turn)
        self.assertEqual(state.active, {DATE: "12-23"})
        self.assertIsNone(state.current(DATE).valid_until)

    def test_branches_do_not_share_mutable_state(self):
        prefix = ReferenceState().advance(Turn(1, "考试日期", (ADD_DATE,)))
        a = prefix.advance(Turn(2, "撤回", (Event(DATE, Operation.RETRACT),)))
        b = prefix.advance(Turn(2, "保留"))
        self.assertEqual(a.active, {})
        self.assertEqual(b.history, prefix.history)
        b.active.clear()
        self.assertEqual(b.active, {DATE: "12-23"})
        with self.assertRaises(TypeError):
            b.history[DATE] = ()
        with self.assertRaises(FrozenInstanceError):
            b.current(DATE).value = "12-25"

    def test_zero_and_false_are_active_values(self):
        count = Field("study", "daily_hours")
        enabled = Field("study", "reminder_enabled")
        events = (Event(count, Operation.ADD, 0), Event(enabled, Operation.ADD, False))
        state = ReferenceState().advance(Turn(1, "不复习，关闭提醒", events))
        self.assertEqual(state.active, {count: 0, enabled: False})
        self.assertIs(state.active[enabled], False)
