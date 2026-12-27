"""M2–M4 parity, API contracts, isolation, deletion and replay."""

from unittest.mock import patch

from echoshift.offline import MockModel
from echoshift.runner import CHECKPOINTS, RunPlan, run
from echoshift.trace import inspect_request, load_trace, replay_trace

from .support import APITest


class Routes(APITest):
    def setUp(self):
        super().setUp()
        self.start()

    def test_openapi_auth_and_default_offline_end_to_end(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        spec = self.client.get("/openapi.json").json()
        self.assertIn("security", spec["paths"]["/runs"]["post"])
        for headers in (
            {},
            {"Authorization": "Bearer chosen-by-client"},
            {"X-Session-ID": self.auth["Authorization"]},
            {"Authorization": self.auth["Authorization"][:-1]},
        ):
            self.assertEqual(self.client.get("/runs", headers=headers).status_code, 401)
        url = self.create()
        job = self.wait_for(url)
        self.assertEqual(job["completed_samples"], job["total_samples"])
        self.assertEqual(job["call_budget"], 10)
        self.assertEqual(self.get("/runs"), [job])
        self.assertEqual(self.get("/runs?offset=1"), [])
        report = self.get(url + "/summary")
        self.assertEqual(report["summary"], run()["summary"])
        self.assertEqual(len(report["summary"]["metrics"]), 8)
        self.assertEqual(len(report["summary"]["pairs"]), 5)
        self.assertEqual(self.get(url + "/results?errors_only=true"), [])
        trace = self.get(url + "/export/trace")
        self.assertEqual(replay_trace(trace), trace)
        self.assertEqual(trace["conditions_id"], report["conditions_id"])
        self.assertEqual(trace["model"]["adapter"], "MockModel")
        self.assertEqual(
            self.get(url + "/export/results"), {**report, "results": trace["results"]}
        )
        self.transport.assert_not_called()

    def test_interactive_stale_trace_matches_m4_cli_and_detail(self):
        plan = RunPlan(
            seeds=(42,),
            tasks=("update",),
            mode="interactive",
            lengths=(12,),
            distances=(4,),
            checkpoints=CHECKPOINTS,
        )
        url = self.create(**plan.export(), scenario="stale")
        self.assertEqual(self.wait_for(url)["call_budget"], 28)
        response = self.client.get(url + "/export/trace", headers=self.auth)
        self.assertIn("attachment", response.headers["content-disposition"])
        self.assertIn("no-store", response.headers["cache-control"])
        path = self.path.parent / "download.trace.json"
        path.write_bytes(response.content)
        trace = load_trace(path)
        expected = run(plan, MockModel("stale"))
        for field in ("plan", "model", "conditions_id", "summary", "cases", "results"):
            self.assertEqual(trace[field], expected[field])
        for table in ("results", "calls", "cases"):
            self.assertEqual(
                self.get(url + f"/{table}?offset=1&limit=2"), trace[table][1:3]
            )
        errors = self.get(url + "/results?errors_only=true")
        self.assertEqual(len(errors), 4)
        self.assertEqual(
            errors[0]["fields"]["algebra.exam_date"]["errors"], ["stale_value"]
        )
        for key in (trace["calls"][3]["request_id"], errors[0]["request_id"]):
            self.assertEqual(
                self.get(url + "/trace/" + key), inspect_request(trace, key)
            )
        self.assertEqual(
            self.client.get(url + "/trace/" + "0" * 64, headers=self.auth).status_code,
            404,
        )

    def test_blocked_probes_preserve_root_cause_and_denominators(self):
        url = self.create(
            tasks=["conflict"], mode="interactive", checkpoints=list(CHECKPOINTS)
        )
        self.wait_for(url)
        # Reuse the same request IDs in another run, with different observations.
        with patch.object(MockModel, "complete", side_effect=TimeoutError):
            other = self.create(
                tasks=["conflict"], mode="interactive", checkpoints=list(CHECKPOINTS)
            )
            self.wait_for(other)
        trace = replay_trace(self.get(other + "/export/trace"))
        self.assertEqual(trace["summary"]["calls"], 2)
        self.assertEqual(trace["summary"]["metrics"]["valid_coverage"]["rate"], 0)
        self.assertEqual(trace["summary"]["metrics"]["pair_pass"]["denominator"], 3)
        key = trace["results"][0]["request_id"]
        detail = self.get(other + "/trace/" + key)
        self.assertEqual(detail, inspect_request(trace, key))
        self.assertEqual(detail["cause"]["error"], "timeout")
        self.assertIsNone(detail["call"])
        self.assertIsNotNone(self.get(url + "/trace/" + key)["call"])

    def test_cross_session_and_deleted_run_identical_on_every_route(self):
        url = self.create(tasks=["addition"])
        self.wait_for(url)
        key = self.get(url + "/calls")[0]["request_id"]
        outsider = self.session()
        self.assertEqual(self.client.get("/runs", headers=outsider).json(), [])
        routes = [
            ("GET", suffix)
            for suffix in (
                "",
                "/summary",
                "/results",
                "/cases",
                "/calls",
                "/trace/" + key,
                "/export/results",
                "/export/trace",
            )
        ]
        routes += [("POST", "/cancel"), ("DELETE", "")]
        self.assertEqual(self.sizes(), [1, 2, 2, 2])
        for headers in (outsider, self.auth):
            for method, suffix in routes:
                response = self.client.request(method, url + suffix, headers=headers)
                self.assertEqual(response.status_code, 404, (method, suffix))
                self.assertEqual(response.json(), {"error": "not_found"})
            if headers == outsider:
                self.assertEqual(
                    self.client.post(url + "/cancel", headers=self.auth).status_code,
                    409,
                )
                self.assertEqual(
                    self.client.delete(url, headers=self.auth).status_code, 204
                )
        self.assertEqual(self.sizes(), [0, 0, 0, 0])
        self.assertEqual(self.get("/runs"), [])
        self.assertFalse(list(self.path.parent.glob("*.json")))

    def test_reject_invalid_json_unbounded_input_unknown_fields_and_urls(self):
        for options in (
            {"tasks": []},
            {"tasks": ["no"]},
            {"seeds": [False]},
            {"seeds": ["2"]},
            {"lengths": [6, 12], "distances": [2]},
            {"distances": [0]},
            {"seeds": [1, 1]},
            {"mode": "other"},
            {"scenario": "other"},
            {"checkpoints": ["before", "before"]},
            {"seeds": list(range(11))},
            {"lengths": [49]},
            {"context_turns": 49},
            {"mode": "interactive", "lengths": [48], "seeds": [0, 1]},
            {"provider": "https://elsewhere.example"},
            {"allow_paid": 1},
            {"allow_paid": True},
            {"api_key": self.key},
            {"endpoint": "https://elsewhere.example"},
            {"messages": [{"role": "user", "content": self.key}]},
            {"owner": "intruder"},
        ):
            with self.subTest(options=options):
                r = self.client.post("/runs", headers=self.auth, json=options)
                self.assertEqual(r.status_code, 422, r.text)
                self.assertNotIn(self.key, r.text)
                self.assertEqual(set(r.json()), {"error"})
        for data in (
            b'{"mode":"interactive","mode":"fixed"}',
            b'{"invalid"',
            b"\xff",
            b"[" * 2000,
        ):
            r = self.client.post("/runs", headers=self.auth, content=data)
            self.assertEqual(r.status_code, 422)
        r = self.client.post(
            "/runs", headers=self.auth, content=iter([b" " * 9000, b" " * 9000])
        )
        self.assertEqual(r.status_code, 413)
        for query in ("limit=51", "offset=-1", "owner=intruder"):
            self.assertEqual(
                self.client.get("/runs?" + query, headers=self.auth).status_code, 422
            )
        self.assertEqual(self.get("/runs"), [])
        self.transport.assert_not_called()
