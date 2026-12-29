"""Transport constraints and display rules independent of the browser."""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import httpx

from echoshift.ui.client import API, MESSAGES, ServiceError
from echoshift.ui.dashboard import groups_chart
from echoshift.ui.history import input_match
from echoshift.ui.labels import direction, fraction, percent, source
from echoshift.ui.replay import fact, field_order, pairs_for, turn_html
from echoshift.ui.workbench import DEFAULT, make_plan


class Transport(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"ECHOSHIFT_API_URL": "http://127.0.0.1:8000"})
        env.start()
        self.addCleanup(env.stop)

    def test_independent_tokens_no_redirects_no_paid_submission(self):
        sent = []

        @contextmanager
        def fake(method, url, **kwargs):
            sent.append((method, url, kwargs))
            yield httpx.Response(202, json={"example": True})

        with patch("echoshift.ui.client.httpx.stream", fake):
            for token in ("A" * 43, "B" * 43):
                api = API(token)
                api.submit({"provider": "real", "allow_paid": True}, "correct")
                method, url, opts = sent[-1]
                self.assertEqual(method, "POST")
                self.assertEqual(url, "http://127.0.0.1:8000/runs")
                self.assertEqual(opts["headers"], {"Authorization": f"Bearer {token}"})
                self.assertEqual(
                    opts["json"],
                    {"provider": "mock", "scenario": "correct", "allow_paid": False},
                )
                self.assertFalse(opts["follow_redirects"])
                self.assertFalse(opts["trust_env"])
                self.assertNotIn(token, repr(api))
            API().request("/sessions", method="POST")
            self.assertEqual(sent[-1][2]["headers"], {})
        self.assertNotEqual(sent[0][2]["headers"], sent[1][2]["headers"])

    def test_invalid_addresses_and_tokens_are_never_forwarded(self):
        with patch("echoshift.ui.client.httpx.stream") as transport:
            for token in ("x", "A" * 42 + "\n", "Bearer " + "A" * 43):
                with self.assertRaises(ServiceError):
                    API(token)
            for url in (
                "http://untrusted.test",
                "https://a:password@example.org",
                "https://api.test:65537",
                "https://api.test/?token=private",
                "file:///data",
            ):
                with (
                    patch.dict(os.environ, {"ECHOSHIFT_API_URL": url}),
                    self.assertRaises(ServiceError) as exc,
                ):
                    API()
                self.assertNotIn(url, str(exc.exception))
            transport.assert_not_called()

    def test_errors_do_not_echo_transport_or_server_data(self):
        for error in (httpx.ReadTimeout("private"), httpx.ConnectError("private")):
            with (
                patch("echoshift.ui.client.httpx.stream", side_effect=error),
                self.assertRaises(ServiceError) as exc,
            ):
                API().request("/health")
            self.assertNotIn("private", str(exc.exception))
        for status in (302, 401, 403, 404, 409, 422, 429, 500):
            with (
                patch("echoshift.ui.client.httpx.stream") as transport,
                self.assertRaises(ServiceError) as exc,
            ):
                transport.return_value.__enter__.return_value = httpx.Response(
                    status, text="private"
                )
                API().request("/health")
            self.assertEqual(exc.exception.status, status)
            self.assertNotIn("private", str(exc.exception))
            if status in MESSAGES:
                self.assertEqual(str(exc.exception), MESSAGES[status])

    def test_export_rejects_truncated_row_boundary_and_invalid_json(self):
        with patch("echoshift.ui.client.httpx.stream") as transport:
            for raw in (b'{"calls":[{"key":1}', b"not json", b"\xff"):
                transport.return_value.__enter__.return_value = httpx.Response(
                    200, content=raw
                )
                with self.assertRaises(ServiceError):
                    API().export("id", "trace")
            with (
                patch("echoshift.ui.client.MAX_EXPORT", 1),
                self.assertRaises(ServiceError),
            ):
                transport.return_value.__enter__.return_value = httpx.Response(
                    200, content=b"{}"
                )
                API().export("id", "trace")

    def test_all_pages_include_the_fifty_first_record(self):
        with patch.object(
            API,
            "request",
            side_effect=[[{"run_id": i} for i in range(50)], [{"run_id": 50}]],
        ) as req:
            self.assertEqual(len(API().history()), 51)
            req.assert_called_with("/runs?offset=50&limit=50")


class Display(unittest.TestCase):
    def test_plan_parser_bounds_order_and_cross_product(self):
        plan = make_plan(
            {
                **DEFAULT,
                "seeds": "-3， 42  1",
                "lengths": "6 24",
                "distances": "1",
                "checks": ["final", "before"],
            }
        )
        self.assertEqual(plan["seeds"], [-3, 42, 1])
        self.assertEqual(plan["checkpoints"], ["before", "final"])
        self.assertIsNone(plan["context_turns"])
        for field, value in (
            ("seeds", "0,0"),
            ("seeds", "NaN"),
            ("seeds", str(2**31)),
            ("lengths", "128,6"),
            ("distances", "0"),
            ("distances", "8"),
            ("mode", None),
            ("tasks", []),
            ("checks", []),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                make_plan({**DEFAULT, field: value})

    def test_percentages_and_chart_distinguish_zero_undefined_missing(self):
        zero = {"denominator": 2, "numerator": 0, "rate": 0}
        undefined = {"denominator": 0, "numerator": 0, "rate": None}
        self.assertEqual(
            [percent(m) for m in (zero, undefined, None)], ["0.0%", "N/A", "缺失"]
        )
        self.assertEqual(
            [fraction(m) for m in (zero, undefined, None)], ["0 / 2", "0 / 0", "—"]
        )
        self.assertEqual(direction("hallucination"), direction("stale_misuse"))
        self.assertNotEqual(direction("update_success"), direction("stale_misuse"))
        groups = {
            k: {"planned": 2, "metrics": {"retention": v}}
            for k, v in zip(("before", "after", "final"), (zero, undefined, None))
        }
        trace = groups_chart("checkpoint", groups, ["retention"]).data[0]
        self.assertEqual(list(trace.y), [0, None, None])
        self.assertEqual(
            [item[0] for item in trace.customdata], ["0.0%", "N/A", "缺失"]
        )

    def test_mixed_sources_and_blocked_inputs_not_equal(self):
        self.assertIn("离线模拟", source({"provider": "mock", "scenario": "correct"}))
        self.assertIn("真实模型", source({"provider": "lab"}))
        a = [{"request_id": k, "input_id": v} for k, v in enumerate(["a", "b", None])]
        b = [
            {"request_id": k, "input_id": v}
            for k, v in enumerate(["a", "c", None, "d"])
        ]
        self.assertEqual(input_match(a, b), (1, 3, 4))

    def test_filter_does_not_drop_the_other_variant_or_misplace_the_error(self):
        pair = {
            "passed": False,
            "requests": {"A": "a", "B": "b"},
            "checkpoint": "final",
        }
        index = {
            "a": {"task": "update", "outcome": "correct", "errors": []},
            "b": {
                "task": "update",
                "outcome": "memory_error",
                "errors": ["stale_value"],
            },
        }
        self.assertEqual(pairs_for([pair], index, "update", "stale_value"), [pair])
        self.assertEqual(pairs_for([pair], index, "conflict", "stale_value"), [])
        self.assertEqual(pairs_for([pair], index, "", "refusal"), [])
        result = {
            "fields": {"x": {"errors": ["omission"]}, "y": {"errors": ["stale_value"]}},
            "expected": {"z": None},
        }
        self.assertEqual(field_order(result, "stale_value"), ["y", "x", "z"])

    def test_timeline_escapes_content_and_marks_context(self):
        self.assertEqual(
            fact({"status": "pending", "candidates": ["a", "b"]}), "待确认 a / b"
        )
        self.assertEqual(fact({"status": "withdrawn"}), "已撤回")
        turn = {
            "turn": 1,
            "user_text": "原文",
            "history": {},
            "expected": {},
            "call": {
                "error": None,
                "refusal": None,
                "raw_answer": "<img src=x>",
                "visible_turns": [1],
            },
        }
        html = turn_html(turn, [2, 3], "interactive")
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)
        self.assertIn("已截断", html)
