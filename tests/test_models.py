"""Real adapter wire contract with a fake transport. No network or live key."""

import json
import os
import unittest
from dataclasses import asdict, replace
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

from echoshift.chat import ChatCompletions
from echoshift.models import (
    KEY_ENV,
    Message,
    ModelClient,
    ModelConfig,
    ModelError,
    Reply,
)
from echoshift.offline import MockModel
from echoshift.runner import RunPlan, run
from echoshift.trace import replay_trace

ENDPOINT = "https://model.example:8443/v1/chat/completions"
CONFIG = ModelConfig(
    "model-1", ENDPOINT, temperature=0.25, top_p=0.9, timeout=2, max_tokens=500
)
MESSAGES = (Message("system", "格式说明"), Message("user", "问题？"))
UPDATE = RunPlan(seeds=(42,), tasks=("update",))


def envelope(text, *, refusal=None, usage=None, finish="stop"):
    message = {"content": text, "refusal": refusal}
    choice = {"message": message, "finish_reason": finish}
    return json.dumps(
        {"choices": [choice], "usage": usage, "model": "example-snapshot"}
    ).encode()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.key = uuid4().hex
        env = patch.dict(os.environ, {KEY_ENV: self.key})
        env.start()
        self.addCleanup(env.stop)
        transport = patch("echoshift.chat.HTTPSConnection")
        self.connection = transport.start()
        self.addCleanup(transport.stop)
        self.conn = self.connection.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200

    def client(self, **changes):
        return ModelClient(ChatCompletions(replace(CONFIG, **changes), allow_paid=True))

    def test_offline_default_and_api_opt_in_are_independent_of_credentials(self):
        self.assertEqual(run(UPDATE)["summary"]["valid"], 2)
        for value in (False, "true", 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ChatCompletions(CONFIG, allow_paid=value)
        with self.assertRaises(ValueError):
            self.client(endpoint=None)
        for key in ("", "a\nb", "x y", "无效"):
            with patch.dict(os.environ, {KEY_ENV: key}), self.assertRaises(ValueError):
                self.client()
        del os.environ[KEY_ENV]
        with self.assertRaises(ValueError):
            self.client()
        self.assertEqual(run(UPDATE)["summary"]["valid"], 2)
        self.connection.assert_not_called()

    def test_reject_secrets_unsafe_urls_and_invalid_limits(self):
        for url in (
            "http://model.example/v1",
            "https://a:b@model.example/v1",
            ENDPOINT + "?key=value",
            ENDPOINT + "#fragment",
            ENDPOINT + "/" + self.key,
            "https://model.example:0/v1",
            "https://model.example:90000/v1",
            "https://model.example/v1\n",
            "https:///v1",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                replace(CONFIG, endpoint=url)
        for key, value in (
            ("name", ""),
            ("name", self.key),
            ("timeout", 0),
            ("timeout", float("inf")),
            ("temperature", float("nan")),
            ("top_p", 0),
            ("top_p", 1.1),
            ("retries", 4),
            ("retries", True),
            ("max_tokens", 0),
            ("max_response_bytes", 2**24),
        ):
            with self.subTest(setting=key), self.assertRaises(ValueError):
                replace(CONFIG, **{key: value})
        self.connection.assert_not_called()

    def test_wire_body_only_includes_public_settings_and_messages(self):
        raw = '  {"facts":[]}\n'
        usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        self.response.read.return_value = envelope(
            raw, usage={**usage, "secret": self.key}
        )
        client = self.client()
        trace = run(UPDATE, client.model)
        self.connection.assert_called_with("model.example", 8443, timeout=2)
        self.assertEqual(self.conn.close.call_count, 2)
        self.response.read.assert_called_with(CONFIG.max_response_bytes + 1)
        for call, sent in zip(trace["calls"], self.conn.request.call_args_list):
            method, path, body = sent.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(
                sent.kwargs["headers"]["Authorization"], "Bearer " + self.key
            )
            self.assertEqual(
                json.loads(body),
                {
                    "messages": call["messages"],
                    "model": "model-1",
                    "temperature": 0.25,
                    "top_p": 0.9,
                    "max_completion_tokens": 500,
                },
            )
            self.assertEqual(call["raw_answer"], raw)
            self.assertEqual(call["response_model"], "example-snapshot")
            self.assertEqual(call["usage"], usage)
            self.assertEqual(call["retry_count"], 0)
            self.assertGreaterEqual(call["elapsed_ms"], 0)
        self.assertEqual(
            trace["summary"]["usage"]["total_tokens"], {"reported_calls": 2, "sum": 26}
        )
        self.assertNotIn(self.key, json.dumps(trace) + repr(vars(client.model)))
        del os.environ[KEY_ENV]
        with patch.object(ChatCompletions, "complete", side_effect=AssertionError):
            self.assertEqual(replay_trace(trace), trace)

    def test_bad_envelopes_and_response_byte_cap(self):
        client = self.client(max_response_bytes=256)
        for body in (
            b"no",
            b"\xff",
            b"{}",
            b'{"choices":[]}',
            envelope(None),
            envelope(["invalid"]),
        ):
            with self.subTest(body=body):
                self.response.read.return_value = body
                self.assertEqual(client.invoke(MESSAGES)["error"], "invalid_response")
        self.response.read.return_value = b"x" * 257
        self.assertEqual(client.invoke(MESSAGES)["error"], "response_too_large")
        self.response.read.assert_called_with(257)
        oversized = ModelClient(MockModel(max_response_bytes=3))
        self.assertEqual(oversized.invoke(MESSAGES)["error"], "response_too_large")

    def test_no_redirect_no_retry_of_permanent_failure_or_logging_error_body(self):
        for status in (302, 400, 401, 403):
            self.response.status = status
            result = self.client(retries=3).invoke(MESSAGES)
            self.assertEqual(result["error"], "http_error")
            self.assertEqual(result["attempts"][0]["http_status"], status)
            self.assertEqual(result["retry_count"], 0)
        self.assertEqual(self.conn.request.call_count, 4)
        self.response.read.assert_not_called()

    def test_secret_echo_or_exception_never_enters_context_or_scores(self):
        encoded = "".join(f"\\u{ord(c):04x}" for c in self.key)
        for body in (
            envelope(self.key),
            envelope(None, refusal=self.key),
            envelope(
                '{"facts":[{"entity":"x","attribute":"a","status":"active","value":"'
                + encoded
                + '"}]}'
            ),
        ):
            self.response.read.return_value = body
            trace = run(replace(UPDATE, mode="interactive"), self.client().model)
            self.assertEqual(trace["summary"]["call_errors"], {"sensitive_response": 2})
            self.assertEqual(len(trace["calls"]), 2)
            self.assertNotIn(self.key, json.dumps(trace))
            self.assertIsNone(trace["calls"][0]["raw_answer"])
        self.conn.request.side_effect = RuntimeError(self.key)
        trace = run(UPDATE, self.client().model)
        self.assertNotIn(self.key, json.dumps(trace))
        self.assertEqual(trace["summary"]["outcomes"], {"request_error": 2})

    @patch("echoshift.models.time.sleep")
    def test_only_transient_failures_retry_the_same_immutable_input(self, sleep):
        self.response.read.return_value = envelope("ok")
        self.conn.request.side_effect = [TimeoutError(), ConnectionError(), None]
        result = self.client(retries=2).invoke(MESSAGES)
        self.assertEqual(result["raw_answer"], "ok")
        self.assertEqual(result["retry_count"], 2)
        self.assertEqual(
            [a["error"] for a in result["attempts"]], ["timeout", "network_error", None]
        )
        self.assertEqual(
            self.conn.request.call_args_list, [self.conn.request.call_args] * 3
        )
        self.assertEqual(sleep.call_count, 2)
        self.conn.request.side_effect = None
        self.response.status = 429
        result = self.client(retries=3).invoke(MESSAGES)
        self.assertEqual(result["error"], "http_error")
        self.assertEqual(len(result["attempts"]), 4)

    def test_non_cooperative_adapter_cannot_hold_the_run_or_trigger_parallel_retries(
        self,
    ):
        finish = Event()
        model = Mock(config=replace(CONFIG, timeout=0.05, retries=3))
        model.complete.side_effect = lambda _: finish.wait(2) and Reply("too late")
        try:
            result = ModelClient(model).invoke(MESSAGES)
            self.assertEqual(result["error"], "timeout")
            self.assertEqual(result["retry_count"], 0)
            self.assertIsNone(result["raw_answer"])
        finally:
            finish.set()

    def test_usage_and_errors_do_not_accept_arbitrary_metadata(self):
        model = Mock(config=CONFIG)
        model.complete.return_value = Reply(
            "ok", {"prompt_tokens": True, "total_tokens": -1}, finish_reason=self.key
        )
        call = ModelClient(model).invoke(MESSAGES)
        self.assertIsNone(call["usage"])
        self.assertEqual(call["finish_reason"], "other")
        model.complete.side_effect = ModelError(self.key, self.key)
        result = ModelClient(model).invoke(MESSAGES)
        self.assertEqual(result["error"], "request_error")
        self.assertIsNone(result["attempts"][0]["http_status"])
        self.assertNotIn(self.key, json.dumps(asdict(CONFIG)))
