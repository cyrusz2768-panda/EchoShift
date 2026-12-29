"""Explicit smoke test against running local services: python -m tests.smoke_m6."""

import json
import os
import time
import unittest
from http.client import HTTPConnection

from echoshift.trace import replay_trace


def request(port, path, method="GET", data=None, token=None):
    # Direct local connections only. Do not follow redirects with a credential.
    connection = HTTPConnection("127.0.0.1", port, timeout=15)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        connection.request(
            method, path, None if data is None else json.dumps(data), headers
        )
        response = connection.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw and response.getheader(
            "Content-Type", ""
        ).startswith("application/json") else raw
    finally:
        connection.close()


class LiveServices(unittest.TestCase):
    port = int(os.getenv("ECHOSHIFT_API_PORT", "8000"))

    def api(self, path, method="GET", data=None, status=200):
        code, body = request(self.port, path, method, data, self.token)
        self.assertEqual(code, status, path)
        return body

    def test_offline_workflow(self):
        self.token = None
        self.assertEqual(
            request(int(os.getenv("ECHOSHIFT_UI_PORT", "8501")), "/_stcore/health")[0],
            200,
        )
        self.assertEqual(self.api("/health"), {"status": "ok"})
        self.token = self.api("/sessions", "POST", status=201)["token"]
        plan = {
            "mode": "interactive",
            "lengths": [12],
            "seeds": [42],
            "distances": [4],
            "checkpoints": ["before", "after", "final"],
            "tasks": ["update"],
        }
        self.assertEqual(self.api("/estimate", "POST", plan)["call_budget"], 28)
        job = self.api(
            "/runs", "POST", {**plan, "scenario": "stale", "provider": "mock"}, 202
        )
        path = "/runs/" + job["run_id"]
        try:
            for _ in range(100):
                job = self.api(path)
                if job["status"] not in ("queued", "running"):
                    break
                time.sleep(0.1)
            self.assertEqual(job["status"], "succeeded")
            report = self.api(path + "/summary")
            self.assertEqual(report["summary"]["metrics"]["pair_pass"]["numerator"], 1)
            probe = self.api(path + "/analysis")["probes"][2]
            self.assertIn("stale_value", probe["errors"])
            url = path + "/timeline/" + probe["request_id"]
            self.assertEqual(len(self.api(url)["turns"]), 11)
            other = self.api("/sessions", "POST", status=201)["token"]
            self.assertEqual(request(self.port, url, token=other)[0], 404)
            trace = replay_trace(self.api(path + "/export/trace"))
            self.assertEqual(
                self.api(path + "/export/results"),
                {**report, "results": trace["results"]},
            )
        finally:
            self.api(path, "DELETE", status=204)
        self.api(path + "/export/trace", status=404)


if __name__ == "__main__":
    unittest.main()
