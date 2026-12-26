import json
import unittest

from echoshift.answer import normalize, parse_answer
from echoshift.protocol import Event, Field, Operation, Turn
from echoshift.reference import Fact, Status

from .answers import answer, claim

DATE = Field("exam", "exam_date")
HOURS = Field("study", "daily_hours")
OTHER = Field("exam", "code")


class AnswerTests(unittest.TestCase):
    def test_boolean_number_and_text_distinctions_include_m1(self):
        for b, n in ((True, 1), (False, 0)):
            for field in (OTHER, HOURS):
                self.assertNotEqual(normalize(field, b), normalize(field, n))
                self.assertEqual(normalize(field, float(n)), normalize(field, n))
                self.assertNotEqual(normalize(field, str(n)), normalize(field, n))
            self.assertNotEqual(
                Event(OTHER, Operation.ADD, b), Event(OTHER, Operation.ADD, n)
            )
            self.assertNotEqual(Fact(Status.ACTIVE, 1, b), Fact(Status.ACTIVE, 1, n))
            self.assertEqual(
                Fact(Status.ACTIVE, 1, n), Fact(Status.ACTIVE, 1, float(n))
            )
            a = Event(OTHER, Operation.CONFLICT, candidates=(b, n))
            self.assertNotEqual(a, Event(OTHER, Operation.CONFLICT, candidates=(n, b)))
            with self.assertRaises(ValueError):
                Event(OTHER, Operation.CONFLICT, candidates=(n, float(n)))
        with self.assertRaises(TypeError):
            Turn(1, "bad", intervention=1)

    def test_normalization_is_field_specific_and_exact(self):
        for date in ("2月9日", "02 月 09 日", " 2/9 ", "02-09"):
            self.assertEqual(normalize(DATE, date), ("date", "02-09"))
        self.assertEqual(normalize(DATE, "2/29"), ("date", "02-29"))
        for literal in ("2-30", "3月32日", "2026-12-23", "13/1"):
            self.assertEqual(normalize(DATE, literal), ("text", literal))
        self.assertNotEqual(normalize(OTHER, "2/9"), normalize(OTHER, "02-09"))
        self.assertNotEqual(normalize(OTHER, "A302"), normalize(OTHER, "a302"))
        for duration in ("90min", "90 分钟", "1.5 H", "1.50 小时", 1.5):
            self.assertEqual(normalize(HOURS, duration), ("hours", "3/2"))
        self.assertEqual(normalize(HOURS, "6分钟"), normalize(HOURS, 0.1))
        self.assertNotEqual(normalize(HOURS, "1 min"), normalize(HOURS, 0.01667))
        self.assertNotEqual(normalize(OTHER, "90min"), normalize(OTHER, 1.5))

    def test_dedup_keeps_field_status_and_type(self):
        raw = answer(
            claim("exam.code", 1),
            claim("exam.code", 1.0),
            claim("exam.code", True),
            claim("exam.code", " 1 "),
            claim("exam.code", 1, "historical"),
            claim("other.code", 1),
            claim("study.daily_hours", status="pending"),
            claim("study.daily_hours", status="clarify"),
        )
        grouped = parse_answer(json.dumps(raw))
        self.assertEqual([c.index for c in grouped[OTHER]], [0, 2, 3, 4])
        self.assertEqual(len(grouped[Field("other", "code")]), 1)
        self.assertEqual(len(grouped[HOURS]), 1)
        self.assertEqual(parse_answer(answer()), {})

    def test_invalid_answer_is_never_partially_parsed(self):
        good = claim("exam.code", "A302")
        invalid = [
            None,
            [],
            "",
            "not json",
            '{"facts":[],"facts":[]}',
            {},
            {"facts": [], "extra": True},
            {"facts": {}},
            answer(1),
            answer({}),
            answer(good, dict(good, extra=True)),
            answer(dict(good, entity=" a")),
            answer(dict(good, attribute="x.y")),
            answer(dict(good, status="pending")),
            answer(dict(good, status="new")),
            answer(claim("exam.code")),
            answer(claim("exam.code", status="historical")),
        ]
        for value in (None, [], {}, "", "  ", float("inf"), float("nan")):
            invalid.append(answer(dict(good, value=value)))
        for raw in invalid:
            with self.subTest(answer=raw), self.assertRaises((ValueError, TypeError)):
                parse_answer(raw)
