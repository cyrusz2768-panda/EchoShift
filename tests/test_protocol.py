import unittest
from dataclasses import FrozenInstanceError
from typing import Optional, get_type_hints

from echoshift.protocol import Dialogue, Event, Field, Operation, Turn, Value
from echoshift.reference import Fact

DATE = Field("physics", "exam_date")


class ProtocolTests(unittest.TestCase):
    def test_runtime_types_agree_between_annotations_and_facts(self):
        for schema in (Event, Fact):
            with self.subTest(schema=schema):
                hints = get_type_hints(schema)
                self.assertEqual(hints["value"], Optional[Value])
                self.assertEqual(hints["candidates"], tuple[Value, ...])
        self.assertEqual(get_type_hints(Turn)["assistant_text"], Optional[str])

    def test_field_identity_uses_both_parts(self):
        self.assertEqual(str(DATE), "physics.exam_date")
        self.assertEqual(DATE, Field("physics", "exam_date"))
        self.assertNotEqual(DATE, Field("statistics", "exam_date"))
        self.assertNotEqual(DATE, Field("physics", "lecture_date"))
        for parts in [("", "date"), ("physics", " "), ("x.y", "z"), ("x", " date")]:
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                Field(*parts)

    def test_event_payload_must_match_operation(self):
        invalid = [
            (Operation.ADD, None, ()),
            (Operation.UPDATE, "12-27", ("12-26",)),
            (Operation.RETRACT, "12-23", ()),
            (Operation.RETRACT, None, ("12-23",)),
            (Operation.CONFLICT, "12-26", ("12-26", "12-27")),
            (Operation.CONFLICT, None, ()),
            (Operation.CONFLICT, None, ("12-26",)),
            (Operation.CONFLICT, None, ("12-26", "12-26")),
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                Event(DATE, *payload)
        with self.assertRaises(TypeError):
            Event(DATE, "add", "12-23")
        with self.assertRaises(TypeError):
            Event(DATE, Operation.CONFLICT, candidates="12-26")
        with self.assertRaises(TypeError):
            Event(DATE, Operation.CONFLICT, candidates=("12-26", None))

    def test_only_nonempty_text_and_finite_scalars_are_values(self):
        for value in ([], {}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                Event(DATE, Operation.ADD, value)
        for value in ("", "  ", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Event(DATE, Operation.ADD, value)
        for value in (False, 0, 1.5, "12-27"):
            with self.subTest(value=value):
                self.assertEqual(Event(DATE, Operation.ADD, value).value, value)

    def test_annotations_are_immutable_copies(self):
        candidates = ["12-26", "12-27"]
        events = [Event(DATE, Operation.CONFLICT, candidates=candidates)]
        checks = [DATE]
        turns = [Turn(1, "日期待确认", events, checks)]
        case = Dialogue("case", turns)
        for source in (candidates, events, checks, turns):
            source.clear()
        turn = case.turns[0]
        self.assertEqual(turn.events[0].candidates, ("12-26", "12-27"))
        self.assertEqual(turn.checks, (DATE,))
        with self.assertRaises(FrozenInstanceError):
            turn.user_text = "edited"

    def test_one_annotation_and_one_check_per_field_per_turn(self):
        add = Event(DATE, Operation.ADD, "12-23")
        update = Event(DATE, Operation.UPDATE, "12-27")
        with self.assertRaises(ValueError):
            Turn(1, "日期", events=(add, update))
        with self.assertRaises(ValueError):
            Turn(1, "日期？", checks=(DATE, DATE))
        with self.assertRaises(TypeError):
            Turn(1, "日期", events=(DATE,))
        with self.assertRaises(TypeError):
            Turn(1, "日期？", checks=(add,))

    def test_dialogue_requires_contiguous_turns_and_nonempty_text(self):
        first = Turn(1, "开始")
        for turns in ((), (Turn(2, "跳过"),), (first, first), (first, Turn(3, "跳过"))):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                Dialogue("case", turns)
        with self.assertRaises(TypeError):
            Dialogue("case", ("not a turn",))
        with self.assertRaises(ValueError):
            Dialogue(" ", (first,))
        for number in (0, -1, True, 1.5):
            with self.subTest(number=number), self.assertRaises(ValueError):
                Turn(number, "开始")
        with self.assertRaises(ValueError):
            Turn(1, " ")
        with self.assertRaises(ValueError):
            Turn(1, "开始", assistant_text="")

    def test_model_messages_exclude_labels_current_reply_and_future_turns(self):
        case = Dialogue(
            "private-id",
            (
                Turn(
                    1,
                    "日期如下",
                    (Event(DATE, Operation.ADD, "12-23"),),
                    assistant_text="收到",
                ),
                Turn(2, "哪天？", checks=(DATE,), assistant_text="当前回答"),
                Turn(3, "以后再改"),
            ),
        )
        expected = [
            {"role": "user", "content": "日期如下"},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "哪天？"},
        ]
        self.assertEqual(case.model_messages(1), expected[:1])
        self.assertEqual(case.model_messages(2), expected)
        case.model_messages(2)[0]["content"] = "edited"
        self.assertEqual(case.model_messages(2), expected)
        for number in (0, 4, True):
            with self.subTest(number=number), self.assertRaises(ValueError):
                case.model_messages(number)
