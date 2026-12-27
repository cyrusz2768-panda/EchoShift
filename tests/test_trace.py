"""Trace round trips, fail-closed replay and CLI behavior."""

import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from echoshift.models import KEY_ENV
from echoshift.offline import MockModel
from echoshift.run import main as run_cli
from echoshift.runner import CHECKPOINTS, RunPlan, digest, run
from echoshift.trace import inspect_request, load_trace, replay_trace, save_trace
from echoshift.trace import main as trace_cli

PLAN = RunPlan(
    seeds=(42,),
    tasks=("update", "conflict"),
    mode="interactive",
    checkpoints=CHECKPOINTS,
)


def capture(command, *args):
    with redirect_stdout(StringIO()) as stdout:
        command(list(args))
    return json.loads(stdout.getvalue())


def checksum(record):
    record["checksum"] = digest({k: v for k, v in record.items() if k != "checksum"})


class TraceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "example.trace.json")

    def test_json_round_trip_regrades_without_instantiating_an_adapter(self):
        trace = run(PLAN, MockModel("stale"))
        save_trace(trace, self.path)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.assertEqual(trace, json.loads(self.path.read_text(encoding="utf-8")))
        with self.assertRaises(FileExistsError):
            save_trace(trace, self.path)
        with (
            patch("echoshift.runner.MockModel", side_effect=AssertionError),
            patch("echoshift.chat.HTTPSConnection", side_effect=AssertionError),
        ):
            self.assertEqual(load_trace(self.path), trace)
        probe = trace["results"][2]
        detail = inspect_request(trace, probe["request_id"])
        self.assertIn("12 月 30 日", detail["call"]["raw_answer"])
        self.assertEqual(
            detail["result"]["fields"]["algebra.exam_date"]["errors"], ["stale_value"]
        )
        main = inspect_request(trace, trace["calls"][0]["request_id"])
        self.assertEqual(
            main["state"]["expected"]["algebra.exam_date"]["value"], "12-30"
        )
        self.assertIsNone(main["result"])

    def test_recomputes_scores_and_rejects_drift_even_with_new_checksum(self):
        trace = run(PLAN)
        edits = [
            lambda r: r["summary"].update(valid=0),
            lambda r: r["results"][1]["expected"].clear(),
            lambda r: r["cases"][0]["turns"][0]["history"].clear(),
            lambda r: r["calls"][0]["messages"][1].update(content="edited"),
            lambda r: r["calls"][0].update(raw_answer="edited earlier reply"),
            lambda r: r["calls"][4].update(raw_answer='{"facts":[]}'),
            lambda r: r["calls"].reverse(),
            lambda r: r["calls"].pop(),
            lambda r: r["calls"].append(r["calls"][-1]),
            lambda r: r["calls"][0].update(retry_count=5),
            lambda r: r["calls"][0]["attempts"][0].update(elapsed_ms=-1),
            lambda r: r["calls"][0]["attempts"][0].update(error="not_a_code"),
            lambda r: r["calls"][0]["attempts"][0].update(http_status=True),
            lambda r: r["calls"][0]["attempts"][0].update(headers={}),
            lambda r: r["calls"][0]["attempts"].clear(),
            lambda r: r["results"][0].update(request_id=r["results"][1]["request_id"]),
            lambda r: r.update(prompt_version="wrong"),
            lambda r: r.update(trace_version="unknown"),
        ]
        for index, edit in enumerate(edits):
            with self.subTest(edit=index):
                record = deepcopy(trace)
                edit(record)
                checksum(record)
                with self.assertRaises(ValueError):
                    replay_trace(record)
        trace["calls"][0]["elapsed_ms"] += 1
        with self.assertRaises(ValueError):
            replay_trace(trace)

    def test_rejects_unknown_request_duplicate_keys_and_malformed_files(self):
        with self.assertRaises(ValueError):
            inspect_request(run(PLAN), "unknown")
        for data in ('{"a":1,"a":2}', "[1]", "not-json", '{"checksum":"incomplete"}'):
            self.path.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trace(self.path)
            with (
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                trace_cli([str(self.path)])
            self.assertEqual(stdout.getvalue(), "")

    def test_full_cli_run_replay_and_single_request_lookup(self):
        result = capture(
            run_cli,
            "--seed",
            "42",
            "--task",
            "update",
            "--mode",
            "interactive",
            "--scenario",
            "stale",
            "--length",
            "12",
            "--distance",
            "4",
            "--checkpoint",
            "before",
            "after",
            "final",
            "--output",
            str(self.path),
        )
        self.assertEqual(result.pop("trace"), str(self.path))
        self.assertEqual(capture(trace_cli, str(self.path)), result)
        summary = result["summary"]
        self.assertEqual(summary["metrics"]["pair_pass"]["numerator"], 1)
        key = summary["pairs"][2]["requests"]["A"]
        detail = capture(trace_cli, str(self.path), "--request-id", key)
        self.assertEqual(detail["call"]["request_id"], key)
        self.assertEqual(detail["result"]["outcome"], "memory_error")
        with (
            patch("echoshift.run.run") as execute,
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            run_cli(["--output", str(self.path)])
        execute.assert_not_called()

    def test_default_cli_never_contacts_a_provider_even_with_a_key(self):
        with (
            patch("echoshift.chat.HTTPSConnection") as transport,
            patch.dict(os.environ, {KEY_ENV: uuid4().hex}),
            patch("echoshift.run.Path", return_value=self.path.parent),
        ):
            result = capture(run_cli)
        transport.assert_not_called()
        self.assertEqual(result["summary"]["calls"], 10)
        self.assertEqual(result["summary"]["metrics"]["pair_pass"]["numerator"], 5)
        self.assertEqual(
            load_trace(Path(result["trace"]))["model"]["adapter"], "MockModel"
        )

    def test_explicit_chat_cli_retries_and_replays_without_credentials(self):
        key = uuid4().hex
        with (
            patch.dict(os.environ, {KEY_ENV: key}),
            patch("echoshift.chat.HTTPSConnection") as transport,
            patch("echoshift.models.time.sleep"),
        ):
            connection = transport.return_value
            connection.request.side_effect = [ConnectionError(), None, None]
            response = connection.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(
                {"choices": [{"message": {"content": None, "refusal": "拒答"}}]}
            ).encode()
            report = capture(
                run_cli,
                "--adapter",
                "chat",
                "--allow-paid",
                "--model",
                "example",
                "--endpoint",
                "https://model.example/v1/chat/completions",
                "--task",
                "update",
                "--retries",
                "1",
                "--output",
                str(self.path),
            )
        self.assertEqual(report["summary"]["retries"], 1)
        self.assertEqual(report["summary"]["outcomes"], {"refusal": 2})
        self.assertNotIn(key, self.path.read_text(encoding="utf-8"))
        report.pop("trace")
        self.assertEqual(capture(trace_cli, str(self.path)), report)

    def test_configuration_errors_never_echo_secrets_or_call_a_model(self):
        key = uuid4().hex
        chat = [
            "--adapter",
            "chat",
            "--model",
            "example",
            "--endpoint",
            "https://model.example/api",
        ]
        for args in (
            chat,
            ["--api-key", key],
            ["--allow-paid"],
            ["--model", key],
            [*chat, "--allow-paid", "--scenario", "correct"],
            [
                *chat,
                "--allow-paid",
                "--endpoint",
                "https://model.example/api?key=" + key,
            ],
            ["--length", "6", "12", "--distance", "1", "3"],
            ["--retries", "4"],
        ):
            with (
                patch.dict(os.environ, {KEY_ENV: key}),
                patch("echoshift.chat.HTTPSConnection") as transport,
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                run_cli([*args, "--output", str(self.path)])
            transport.assert_not_called()
            self.assertNotIn(key, err.getvalue())
            self.assertFalse(self.path.exists())
        with patch.dict(os.environ, {KEY_ENV: key}), self.assertRaises(ValueError):
            save_trace({"unsafe": key}, self.path)
        self.assertFalse(self.path.exists())
