"""Offline contract tests. All model replies here are synthetic transport fixtures."""

import csv
import json
import os
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from echoshift.models import KEY_ENV, Message, ModelConfig, ModelError
from echoshift.offline import MockModel
from echoshift.ollama import SCHEMA, TAGS, Ollama, _api, encoded, sha, verify_weights
from echoshift.runner import PROMPT, digest, run
from echoshift.study.design import LOCAL_CONFIG, jobs, load_config, study_id
from echoshift.study.figures import LABELS
from echoshift.study.forecast import power, project
from echoshift.study.journal import collect_pair, journal
from echoshift.study.local import analyze, collect, main
from echoshift.trace import load_trace, replay_trace


class Transport:
    """In-memory Ollama HTTP records with one runner, no network."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.loaded = None
        self.requests = []
        self.text = '{"facts":[]}'
        self.reason = "stop"
        self.remote = False
        self.version = cfg["ollama"]["version"]
        self.quant = "Q4_K_M"

    def __call__(self, path, body=None, **options):
        if path == "version":
            return {"version": self.version}
        if path == "tags":
            return {
                "models": [
                    {
                        "name": i["name"],
                        "digest": i["manifest"],
                        "remote_host": self.remote,
                        "details": {"quantization_level": self.quant},
                    }
                    for i in self.cfg["models"]
                ]
            }
        if path == "show":
            model = next(m for m in self.cfg["models"] if m["name"] == body["model"])
            return {
                "template": "template",
                "model_info": {
                    "general.parameter_count": model["parameters"],
                    "qwen2.context_length": 32768,
                },
                "details": {"quantization_level": "Q4_K_M"},
            }
        if path == "ps":
            return {"models": [self.loaded] if self.loaded else []}
        if path == "generate":
            assert body["keep_alive"] == 0
            self.loaded = None
            return {}
        assert path == "chat"
        self.requests.append(deepcopy(body))
        model = next(m for m in self.cfg["models"] if m["name"] == body["model"])
        self.loaded = {
            "name": model["name"],
            "digest": model["manifest"],
            "context_length": 4096,
            "size": 1000,
            "size_vram": 800,
        }
        return {
            "model": model["name"],
            "done": True,
            "done_reason": self.reason,
            "message": {"role": "assistant", "content": self.text},
            "prompt_eval_count": 42,
            "eval_count": 6,
            "total_duration": 301,
            "load_duration": 1,
            "prompt_eval_duration": 100,
            "eval_duration": 200,
        }


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(LOCAL_CONFIG)
        self.cfg["ollama"]["template_sha256"] = sha(b"template")
        self.transport = Transport(self.cfg)
        directory = TemporaryDirectory()
        self.root = Path(directory.name)
        self.addCleanup(directory.cleanup)
        for target, sub in (
            ("echoshift.ollama._api", self.transport),
            ("echoshift.ollama.verify_weights", lambda i: None),
            ("echoshift.study.local.swap_mib", lambda: 0),
        ):
            p = patch(target, sub)
            p.start()
            self.addCleanup(p.stop)
        self.model = Ollama(self.cfg, TAGS[0])
        self.job = next(jobs(self.cfg, "compat"))

    def test_no_credentials_or_proxy_and_redirect_is_rejected(self):
        with patch("echoshift.ollama.HTTPConnection") as connection:
            conn = connection.return_value
            response = conn.getresponse.return_value
            response.status = 302
            with self.assertRaises(ModelError):
                _api("chat", {"model": TAGS[0]})
            connection.assert_called_once_with("127.0.0.1", 11435, timeout=10)
            conn.request.assert_called_once_with(
                "POST",
                "/api/chat",
                encoded({"model": TAGS[0]}),
                headers={"Content-Type": "application/json"},
            )
            conn.close.assert_called_once()
            response.status = 200
            response.read.return_value = b"{}"
            with self.assertRaises(ModelError):
                _api("chat", {}, limit=1)
        with self.assertRaises(ValueError):
            ModelConfig("remote", endpoint="http://127.0.0.1:11435/api/chat")

    def test_cli_declines_credentialed_environment(self):
        with patch.dict(os.environ, {KEY_ENV: "fake"}), self.assertRaises(SystemExit):
            main(["pilot"])
        self.assertFalse(self.transport.requests)

    def test_identity_and_parameter_mismatch(self):
        for key, value in (("version", "other"), ("quant", "Q8"), ("remote", True)):
            original = getattr(self.transport, key)
            setattr(self.transport, key, value)
            with self.assertRaises((ModelError, ValueError)):
                self.model.verify()
            setattr(self.transport, key, original)
        self.cfg["ollama"]["seed"] = 42
        with self.assertRaises(ValueError):
            Ollama(self.cfg, TAGS[0])
        self.cfg["ollama"]["seed"] = 7201
        for key, value in (
            ("temperature", 1),
            ("retries", 1),
            ("endpoint", "https://other.example/chat"),
        ):
            with self.assertRaises(ValueError):
                Ollama(
                    {**self.cfg, "settings": {**self.cfg["settings"], key: value}},
                    TAGS[0],
                )
        self.assertFalse(self.transport.requests)

    def test_model_and_template_drift(self):
        self.transport.cfg = deepcopy(self.cfg)
        self.transport.cfg["models"][0]["manifest"] = "0" * 64
        with self.assertRaises(ModelError):
            self.model.verify()
        self.transport.cfg = self.cfg
        self.model.metadata["ollama"]["template_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.model.verify()
        self.assertFalse(self.transport.requests)

    def test_estimates_account_for_interactive_prefixes_and_replicates(self):
        # 14 fixed conditions, six calls per side for Interactive, two repeats.
        timings = {job.cell: 2 for job in jobs(self.cfg, "pilot")}
        timings["interactive"] = 12
        fixture = {
            "calls": 40,
            "telemetry": {
                "pairs_seconds": timings,
                "peak_bytes": 100,
                "observed_calls": 40,
            },
        }
        estimates = project(
            {"phase": "pilot", "models": dict.fromkeys(TAGS, fixture)}, 2**20
        )
        for n, calls in ((100, 6240), (50, 3120), (20, 1248)):
            self.assertEqual(estimates[n]["calls"], calls)
            self.assertEqual(estimates[n]["seconds"], calls)
            self.assertEqual(estimates[n]["peak_model_bytes"], 100)
        self.assertAlmostEqual(power(100, 0.10), 0.373077, places=6)

    def test_incomplete_local_pair_continues_without_resending_a(self):
        from echoshift.study import journal as storage

        original = storage._observe

        def interrupt(db, key, pos, *args):
            if pos == 2:
                raise KeyboardInterrupt
            return original(db, key, pos, *args)

        self.model.verify()
        with (
            journal(self.root, self.cfg, "compat", create=True) as db,
            patch.object(storage, "_observe", interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            collect_pair(db, self.cfg, self.job, self.model)
        with journal(self.root, self.cfg, "compat", create=True) as db:
            completed = collect_pair(db, self.cfg, self.job, self.model)
            self.assertEqual(completed["summary"]["calls"], 2)
            self.assertEqual(len(self.transport.requests), 2)

    def test_blob_digest_checked_against_manifest(self):
        directory = self.root / ".ollama/models"
        path = directory / "manifests/registry.ollama.ai/library/qwen2.5/0.5b"
        path.parent.mkdir(parents=True)
        blob = b"fake blob"
        layer = {
            "mediaType": "application/vnd.ollama.image.model",
            "digest": "sha256:" + sha(blob),
        }
        manifest = encoded({"layers": [layer]})
        path.write_bytes(manifest)
        weight = directory / "blobs" / ("sha256-" + sha(blob))
        weight.parent.mkdir()
        weight.write_bytes(blob)
        model = {
            "name": TAGS[0],
            "manifest": sha(manifest),
            "weights": sha(blob),
            "weight_bytes": len(blob),
        }
        with patch.object(Path, "home", return_value=self.root):
            verify_weights(model)
            (directory / "blobs" / ("sha256-" + sha(manifest))).write_bytes(manifest)
            reference = {
                "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                "digest": "sha256:" + sha(manifest),
                "size": len(manifest),
            }
            path.write_bytes(encoded({"layers": [layer, reference]}))
            verify_weights(model)
            path.write_bytes(encoded({"layers": [layer, {}, reference]}))
            with self.assertRaises(ValueError):
                verify_weights(model)
            path.write_bytes(manifest)
            weight.write_bytes(b"Fake blob")
            with self.assertRaises(ValueError):
                verify_weights(model)

    def test_unverified_or_other_resident_rejected(self):
        with self.assertRaises(ModelError):
            self.model.complete(())
        self.model.verify()
        self.model.complete((Message("user", "请回答"),))
        other = Ollama(self.cfg, TAGS[1])
        with self.assertRaises(ModelError):
            other.verify()
        self.model.unload()
        other.verify()

    def test_wire_content_replay_and_no_output_repair(self):
        self.model.verify()
        self.transport.text = 'explanation {"facts":[]}'
        trace = run(self.job.plan, self.model)
        for call, body in zip(trace["calls"], self.transport.requests):
            self.assertEqual(body["messages"], call["messages"])
            self.assertEqual(body["messages"][0]["content"], PROMPT)
            self.assertEqual(body["format"], SCHEMA)
            self.assertFalse(body["stream"] or body["truncate"])
            self.assertEqual(
                set(body),
                {
                    "model",
                    "messages",
                    "format",
                    "options",
                    "stream",
                    "keep_alive",
                    "truncate",
                },
            )
            self.assertEqual(
                body["options"],
                {
                    "seed": 7201,
                    "num_ctx": 4096,
                    "num_predict": 512,
                    "temperature": 0,
                    "top_p": 1,
                },
            )
            self.assertEqual(call["raw_answer"], self.transport.text)
            self.assertEqual(call["runtime"]["body_sha256"], sha(encoded(body)))
        self.assertEqual(trace["summary"]["outcomes"], {"format_error": 2})
        self.assertEqual(trace["summary"]["usage"]["prompt_tokens"]["sum"], 84)
        self.assertEqual(replay_trace(trace), trace)
        trace["calls"][0]["runtime"]["body_sha256"] = "0" * 64
        trace["checksum"] = digest({k: v for k, v in trace.items() if k != "checksum"})
        with self.assertRaises(ValueError):
            replay_trace(trace)

    def test_truncation_is_distinct_from_factual_error(self):
        self.model.verify()
        self.transport.reason = "length"
        result = run(self.job.plan, self.model)
        self.assertEqual(result["summary"]["outcomes"], {"output_truncated": 2})
        self.assertEqual(result["summary"]["valid"], 0)
        self.assertEqual(result["summary"]["metrics"]["pair_pass"]["denominator"], 1)

    def test_refusal_and_http_failure_keep_separate_outcomes(self):
        self.model.verify()
        self.transport.text = "我无法回答这个问题"
        trace = run(self.job.plan, self.model)
        self.assertEqual(trace["summary"]["outcomes"], {"refusal": 2})
        with patch.object(
            self.model, "complete", side_effect=ModelError("http_error", 500)
        ):
            trace = run(self.job.plan, self.model)
        self.assertEqual(trace["summary"]["outcomes"], {"request_error": 2})
        self.assertEqual(trace["summary"]["call_errors"], {"http_error": 2})
        self.assertEqual(replay_trace(trace), trace)

    def test_swap_pause_unloads_without_submitting_another_pair(self):
        with (
            redirect_stdout(StringIO()),
            patch(
                "echoshift.study.local.swap_mib", side_effect=[0, 0, 1100, 1100, 1100]
            ),
            self.assertRaisesRegex(ValueError, "swap increased"),
        ):
            collect(self.cfg, "compat", self.root)
        self.assertIsNone(self.transport.loaded)
        self.assertEqual(len(self.transport.requests), 2)

    def test_separate_journals_and_no_cloud_or_mock_substitution(self):
        cloud = load_config()
        self.assertNotEqual(study_id(cloud), study_id(self.cfg))
        with journal(self.root, self.cfg, "pilot", create=True) as db:
            current = next(jobs(self.cfg, "pilot"))
            with self.assertRaises(ValueError):
                collect_pair(db, self.cfg, current, MockModel())
            with self.assertRaises(ValueError):
                collect_pair(db, cloud, next(jobs(cloud, "pilot")))
        with self.assertRaises(ValueError), journal(self.root, cloud, "pilot"):
            self.fail("mixed journals")
        with self.assertRaises(ValueError):
            collect(self.cfg, "main", self.root)
        with self.assertRaises(FileNotFoundError):
            collect(self.cfg, "pilot", self.root)

    def test_real_protocol_rehearsal_no_inference_or_repeat_on_resume(self):
        with redirect_stdout(StringIO()):
            collect(self.cfg, "compat", self.root)
            self.assertEqual(len(self.transport.requests), 4)
            collect(self.cfg, "pilot", self.root)
            self.assertIsNone(self.transport.loaded)
            self.assertEqual(len(self.transport.requests), 84)
            self.assertEqual(sum("format" in b for b in self.transport.requests), 64)
            collect(self.cfg, "pilot", self.root)
            data = analyze(self.cfg, self.root)
        self.assertEqual(len(self.transport.requests), 84)
        self.assertFalse(data["inference"])
        self.assertNotIn("p_exact", data["primary"])
        self.assertNotIn("raw_answer", json.dumps(data))
        self.assertEqual(data["models"][TAGS[1]]["all_conditions"]["planned"], 30)
        strata = data["models"][TAGS[1]]["all_conditions"]["by_evidence"]
        self.assertEqual(strata["visible"]["pairs"], 13)
        self.assertEqual(strata["hidden"]["pairs"], 2)
        for stratum in strata.values():
            for m in stratum["metrics"].values():
                self.assertEqual(m["contributing_seeds"], int(m["denominator"] > 0))
        files = list((self.root / "pilot").glob("*.trace.json"))
        self.assertEqual(len(files), 30)
        self.assertEqual(load_trace(files[0])["model"]["adapter"], "Ollama")


class PublishedPilotTests(unittest.TestCase):
    """Check the public aggregates without the private database or an Ollama server."""

    def test_registered_counts_and_missing_denominators(self):
        cfg = load_config(LOCAL_CONFIG)
        folder = Path("docs/m7/local")
        raw = (folder / "pilot.json").read_text(encoding="utf-8")
        for key in ("raw_answer", "messages", "request_id", "run_id", "p_exact"):
            self.assertNotIn(f'"{key}"', raw)
        data = json.loads(raw)
        self.assertEqual(data["study_id"], study_id(cfg))
        self.assertEqual(data["seeds"], [901])
        self.assertFalse(data["inference"])
        self.assertEqual(set(data["models"]), set(TAGS))
        with (folder / "counts.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        cells = {job.cell for job in jobs(cfg, "pilot")}
        expected = {
            (tag, cell, metric)
            for tag in TAGS
            for cell in cells | {"baseline", "all_conditions"}
            for metric in LABELS
        }
        for row in rows:
            tag, cell, metric = row["model"], row["cell"], row["metric"]
            expected.remove((tag, cell, metric))
            self.assertEqual(row["seeds"], "1")
            self.assertFalse(row["low95"] or row["high95"])
            x, n = int(row["numerator"]), int(row["denominator"])
            self.assertTrue(0 <= x <= n)
            self.assertEqual(row["rate"], str(x / n) if n else "")
            if cell not in cells:
                m = data["models"][tag][cell]["metrics"][metric]
                self.assertEqual((x, n), (m["numerator"], m["denominator"]))
        self.assertFalse(expected)
        self.assertEqual(
            data["plans"]["100"]["calls"],
            project(data, data["storage_bytes"])[100]["calls"],
        )
