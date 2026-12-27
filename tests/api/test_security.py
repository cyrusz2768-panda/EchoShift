"""No model traffic. Even authorized paths use a fake HTTPS connection."""

import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from uuid import uuid4

from echoshift.api.config import Settings
from echoshift.api.store import Store
from echoshift.models import KEY_ENV, Reply
from echoshift.offline import MockModel
from echoshift.trace import replay_trace

from .support import APITest

PROVIDERS = {
    "trusted": {
        "endpoint": "https://internal.example/v1/chat/completions",
        "name": "demo-1",
    }
}


class Security(APITest):
    def test_server_settings_validate_destinations_and_separate_permission(self):
        for endpoint in (
            "http://model.example/api",
            "https://user@model.example/api",
            "https://example.org/api?access_token=" + self.key,
            "https://example.org/" + self.key,
        ):
            with (
                patch.dict(
                    os.environ,
                    {
                        "ECHOSHIFT_PROVIDERS": json.dumps(
                            {"test": {"endpoint": endpoint, "name": "model"}}
                        )
                    },
                ),
                self.assertRaises(ValueError) as caught,
            ):
                Settings.from_env()
            self.assertNotIn(self.key, str(caught.exception))
        with self.assertRaises(ValueError):
            Settings(providers=PROVIDERS, paid_token=self.key)
        with patch.dict(
            os.environ,
            {
                "ECHOSHIFT_WORKERS": "1",
                "ECHOSHIFT_MAX_CALLS": "12",
                "ECHOSHIFT_PROVIDERS": json.dumps(PROVIDERS),
            },
            clear=True,
        ):
            settings = Settings.from_env()
            self.assertEqual(settings.workers, 1)
            self.assertEqual(settings.max_calls, 12)
            self.assertEqual(settings.providers["trusted"].name, "demo-1")
        self.start(providers=PROVIDERS)
        denied = self.client.post(
            "/runs",
            json={"provider": "trusted", "allow_paid": True},
            headers={**self.auth, "X-Paid-Token": uuid4().hex},
        )
        self.assertEqual(denied.status_code, 403)
        self.transport.assert_not_called()

    def test_explicit_opt_in_and_trusted_alias_only(self):
        secret = uuid4().hex
        self.start(providers=PROVIDERS, paid_token=secret)
        paid = {**self.auth, "X-Paid-Token": secret}
        options = {"provider": "trusted", "allow_paid": True, "tasks": ["addition"]}
        for headers, request, status in (
            (paid, {**options, "provider": "unknown"}, 403),
            (self.auth, options, 403),
            ({**self.auth, "X-Paid-Token": "other"}, options, 403),
            (paid, {**options, "allow_paid": False}, 403),
            (paid, {**options, "scenario": "correct"}, 422),
            (paid, {**options, "model": "other"}, 422),
            (paid, {**options, "endpoint": "https://other.example/api"}, 422),
        ):
            result = self.client.post("/runs", json=request, headers=headers)
            self.assertEqual(result.status_code, status)
        self.wait_for(self.create(tasks=["addition"]))
        self.transport.assert_not_called()

        connection = self.transport.return_value
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {
                "choices": [{"message": {"content": '{"facts":[]}'}}],
                "usage": {"prompt_tokens": 123, "authorization": self.key},
            }
        ).encode()
        response = self.client.post("/runs", json=options, headers=paid)
        self.assertEqual(response.status_code, 202, response.text)
        url = "/runs/" + response.json()["run_id"]
        self.wait_for(url)
        self.assertEqual(self.transport.call_count, 2)
        self.transport.assert_called_with("internal.example", None, timeout=30.0)
        for call in connection.request.call_args_list:
            self.assertEqual(call.args[1], "/v1/chat/completions")
            self.assertEqual(json.loads(call.args[2])["model"], "demo-1")
            self.assertNotIn(secret, repr(call))
            self.assertEqual(
                call.kwargs["headers"]["Authorization"], "Bearer " + self.key
            )
        trace = replay_trace(self.get(url + "/export/trace"))
        self.assertIsNone(trace["model"]["endpoint"])
        self.assertEqual(trace["summary"]["usage"]["prompt_tokens"]["sum"], 246)
        for text in (self.key, secret, "internal.example", self.auth["Authorization"]):
            self.assertNotIn(text, json.dumps(trace))
            self.assertNotIn(text.encode(), self.path.read_bytes())

    def test_missing_key_cannot_send_and_failed_job_is_safe(self):
        secret = uuid4().hex
        self.start(providers=PROVIDERS, paid_token=secret)
        del os.environ[KEY_ENV]
        created = self.client.post(
            "/runs",
            headers={**self.auth, "X-Paid-Token": secret},
            json={"provider": "trusted", "allow_paid": True},
        )
        job = self.wait_for("/runs/" + created.json()["run_id"], "failed")
        self.assertEqual(job["error"], "execution_failed")
        self.transport.assert_not_called()

    def test_quarantine_sensitive_text_refusal_and_metadata_before_history(self):
        secret = uuid4().hex
        self.start(paid_token=secret)
        marker = "do-not-record-this"
        for reply in (
            Reply(self.key),
            Reply("".join(f"\\u{ord(c):04x}" for c in self.key)),
            Reply(secret),
            Reply("", refusal="Bearer " + marker),
            Reply("{}", response_model=self.key),
            Reply('{"api_key":"' + marker + '"}'),
            Reply("password=" + marker),
            Reply('{"facts":[{"attribute":"password","value":"' + marker + '"}]}'),
            Reply("密钥：" + marker),
            Reply("user@example.org"),
            Reply("13900000000"),
            Reply("/private/tmp/" + marker),
        ):
            with patch.object(MockModel, "complete", return_value=reply) as complete:
                url = self.create(tasks=["addition"], mode="interactive")
                self.wait_for(url)
            self.assertEqual(complete.call_count, 2)
            trace = replay_trace(self.get(url + "/export/trace"))
            self.assertEqual(trace["summary"]["call_errors"], {"sensitive_response": 2})
            self.assertTrue(all(call["raw_answer"] is None for call in trace["calls"]))
            for private in (
                marker,
                secret,
                self.key,
                "user@example.org",
                "13900000000",
            ):
                self.assertNotIn(private, json.dumps(trace))
                self.assertNotIn(private.encode(), self.path.read_bytes())

    def test_errors_and_logging_do_not_echo_request_or_internal_secrets(self):
        self.start()
        message = "/Users/local/" + self.key
        with (
            redirect_stderr(io.StringIO()) as err,
            redirect_stdout(io.StringIO()) as out,
        ):
            with patch.object(Store, "history", side_effect=RuntimeError(message)):
                response = self.client.get("/runs", headers=self.auth)
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json(), {"error": "internal_error"})
            with patch.object(MockModel, "complete", side_effect=RuntimeError(message)):
                url = self.create(tasks=["addition"])
                self.wait_for(url)
            response = self.client.post(
                "/runs", headers=self.auth, json={"api_key": self.key}
            )
            self.assertEqual(response.json(), {"error": "invalid_request"})
        for text in (
            err.getvalue(),
            out.getvalue(),
            json.dumps(self.get(url + "/export/trace")),
            json.dumps(self.get(url + "/export/results")),
            self.path.read_bytes().decode(errors="replace"),
        ):
            self.assertNotIn(self.key, text)
            self.assertNotIn("/Users/local", text)
            self.assertNotIn("Traceback", text)
