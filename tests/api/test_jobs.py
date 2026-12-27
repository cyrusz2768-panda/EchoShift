"""Transactional recovery, bounded concurrency and deterministic cancellation races."""

import json
import sqlite3
from threading import Event, Lock
from unittest.mock import patch

from fastapi.testclient import TestClient

from echoshift.api.app import create_app
from echoshift.api.config import Settings
from echoshift.api.service import cost
from echoshift.api.store import Stopped, Store
from echoshift.offline import MockModel
from echoshift.runner import RunPlan, run
from echoshift.trace import replay_trace

from .support import APITest


class Database(APITest):
    def test_atomic_sample_insert_and_restart_without_retry(self):
        plan = RunPlan(tasks=("addition",))
        trace = run(plan)
        calls, grades = trace["calls"][:1], trace["results"][:1]
        with self.store.lifespan():
            token = self.store.session()
            owner = self.store.authenticate(token)
            for _ in range(2):
                self.store.enqueue(owner, plan, "mock", "correct", 2, 2, 2)
            key = self.store.claim()["run_id"]
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.append(key, trace["cases"][0], calls, grades * 2)
            self.assertEqual(self.sizes(), [2, 0, 0, 0])
            self.assertEqual(self.store.status(owner, key)["completed_samples"], 0)
            self.store.append(key, trace["cases"][0], calls, grades)
            self.assertEqual(self.sizes(), [2, 1, 1, 1])
            with (
                self.assertRaises(sqlite3.OperationalError),
                Store(self.path).lifespan(),
            ):
                self.fail("second instance accepted")
        self.start()
        history = self.client.get(
            "/runs", headers={"Authorization": "Bearer " + token}
        ).json()
        self.assertEqual(len(history), 2)
        self.assertTrue(
            all(
                j["status"] == "failed" and j["error"] == "interrupted" for j in history
            )
        )
        self.assertEqual(self.sizes(), [2, 0, 0, 0])
        with self.assertRaises(Stopped):
            self.store.append(key, trace["cases"][1], [], [])
        self.assertFalse(self.path.stat().st_mode & 0o077)
        self.assertFalse(self.path.parent.stat().st_mode & 0o077)
        self.transport.assert_not_called()

    def test_persistent_identity_and_stream_deletion(self):
        settings = Settings(database=self.path)
        with TestClient(create_app(settings)) as self.client:
            self.auth = self.session()
            token = self.auth["Authorization"].split()[1]
            url = self.create()
            job = self.wait_for(url)
            summary = self.get(url + "/summary")
        self.assertNotIn(token.encode(), self.path.read_bytes())
        with TestClient(create_app(settings)) as self.client:
            self.assertEqual(self.get("/runs"), [job])
            self.assertEqual(self.get(url + "/summary"), summary)
            trace = self.get(url + "/export/trace")
            self.assertEqual(replay_trace(trace), trace)
            stream = self.store.export(
                self.store.authenticate(token), job["run_id"], "trace"
            )
            prefix = ""
            for chunk in stream:
                prefix += chunk
                if '"raw_answer"' in chunk:
                    break
            self.assertNotIn(trace["calls"][-1]["request_id"], prefix)
            self.assertEqual(
                self.client.delete(url, headers=self.auth).status_code, 204
            )
            self.assertEqual(list(stream), [])
            self.assertEqual(self.sizes(), [0, 0, 0, 0])
        with TestClient(create_app(settings)) as self.client:
            self.assertEqual(self.get("/runs"), [])
            self.assertEqual(
                self.client.get(url + "/export/trace", headers=self.auth).status_code,
                404,
            )

    def test_checksum_detects_changed_stored_record(self):
        self.start()
        url = self.create(tasks=["update"])
        self.wait_for(url)
        with self.store.transaction(write=True) as db:
            db.execute("UPDATE calls SET data='{}'")
        with self.assertRaises(ValueError):
            replay_trace(self.get(url + "/export/trace"))


class Workers(APITest):
    def test_timed_out_attempt_keeps_its_slot_across_runs(self):
        self.start(workers=1)
        release = Event()

        def stuck(*args):
            release.wait(10)
            raise TimeoutError

        with (
            patch(
                "echoshift.api.service.MockModel", return_value=MockModel(timeout=0.05)
            ),
            patch.object(MockModel, "complete", side_effect=stuck) as complete,
        ):
            try:
                first = self.create(tasks=["update"])
                self.wait_for(first)
                second = self.create(tasks=["update"])
                self.wait_for(second)
                self.assertEqual(complete.call_count, 1)
                self.assertEqual(
                    self.get(first + "/summary")["summary"]["call_errors"],
                    {"timeout": 1, "worker_limit": 1},
                )
                self.assertEqual(
                    self.get(second + "/summary")["summary"]["call_errors"],
                    {"worker_limit": 2},
                )
            finally:
                release.set()

    def test_progress_and_failure_discard_staged_rows_and_worker_recovers(self):
        self.start(workers=1)
        original = Store.append

        def fail_after_first(store, *args):
            original(store, *args)
            raise RuntimeError("/private/tmp/" + self.key)

        with patch.object(Store, "append", fail_after_first):
            url = self.create()
            failed = self.wait_for(url, "failed")
        self.assertEqual(failed["error"], "execution_failed")
        self.assertEqual(failed["completed_samples"], 1)
        self.assertNotIn(self.key, json.dumps(self.get("/runs")))
        self.assertEqual(self.sizes(), [1, 0, 0, 0])
        self.assertEqual(
            self.client.get(url + "/export/results", headers=self.auth).status_code, 409
        )
        self.wait_for(self.create(tasks=["addition"]))

    def test_storage_recovery_retries_only_failure_and_releases_capacity(self):
        self.start(workers=1, max_pending=1)
        original_fail = Store.fail
        attempts = []

        def fail_while_locked(store, run_id):
            attempts.append(run_id)
            if len(attempts) <= 2:
                raise sqlite3.OperationalError("database is locked")
            original_fail(store, run_id)

        with (
            patch.object(
                Store,
                "succeed",
                side_effect=sqlite3.OperationalError("database is locked"),
            ) as publish,
            patch.object(Store, "fail", fail_while_locked),
            patch.object(
                MockModel, "complete", autospec=True, side_effect=MockModel.complete
            ) as complete,
        ):
            url = self.create(tasks=["update"])
            failed = self.wait_for(url, "failed")

        self.assertEqual(attempts, [failed["run_id"]] * 3)
        publish.assert_called_once()
        self.assertEqual(complete.call_count, 2)  # One call per side, no replay.
        self.assertEqual(failed["error"], "execution_failed")
        self.assertIsNotNone(failed["finished_at"])
        self.assertEqual(self.sizes(), [1, 0, 0, 0])
        self.wait_for(self.create(tasks=["addition"]))

    def test_parallel_workers_and_queue_limit_without_blocking_api(self):
        self.start(workers=2, max_pending=3)
        started, release = Event(), Event()
        lock = Lock()
        active = peak = 0
        original = MockModel.complete

        def slow(model, messages):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 2:
                    started.set()
            release.wait(10)
            with lock:
                active -= 1
            return original(model, messages)

        with patch.object(MockModel, "complete", slow):
            try:
                first, second, third = [self.create(tasks=["update"]) for _ in range(3)]
                self.assertTrue(started.wait(5))
                self.assertEqual(self.get("/health"), {"status": "ok"})
                for url in (first, second):
                    self.assertEqual(self.get(url)["status"], "running")
                    self.assertEqual(
                        self.client.get(
                            url + "/summary", headers=self.auth
                        ).status_code,
                        409,
                    )
                self.assertEqual(self.get(third)["status"], "queued")
                self.assertEqual(
                    self.client.post("/runs", json={}, headers=self.auth).status_code,
                    429,
                )
                self.assertEqual(
                    self.client.post(third + "/cancel", headers=self.auth).json()[
                        "status"
                    ],
                    "cancelled",
                )
                fourth = self.create(tasks=["update"])
                self.assertEqual(
                    self.client.delete(fourth, headers=self.auth).status_code, 204
                )
            finally:
                release.set()
            self.wait_for(first)
            self.wait_for(second)
        self.assertEqual(peak, 2)
        self.assertEqual(self.sizes(), [3, 4, 4, 4])

    def test_cancel_and_delete_during_call_cannot_resurrect_data(self):
        self.start(workers=1)
        original = MockModel.complete
        for action in ("cancel", "delete"):
            started, release = Event(), Event()
            calls = []

            def slow_second(
                model, messages, calls=calls, started=started, release=release
            ):
                calls.append(messages)
                if len(calls) == 2:
                    started.set()
                    release.wait(10)
                return original(model, messages)

            with (
                self.subTest(action=action),
                patch.object(MockModel, "complete", slow_second),
            ):
                try:
                    url = self.create()
                    self.assertTrue(started.wait(5))
                    self.assertEqual(self.get(url)["completed_samples"], 1)
                    intruder = self.session()
                    self.assertEqual(
                        self.client.post(url + "/cancel", headers=intruder).status_code,
                        404,
                    )
                    self.assertEqual(
                        self.client.delete(url, headers=intruder).status_code, 404
                    )
                    if action == "cancel":
                        for _ in range(2):
                            response = self.client.post(
                                url + "/cancel", headers=self.auth
                            )
                            self.assertEqual(response.json()["status"], "cancelled")
                        self.assertEqual(self.sizes(), [1, 0, 0, 0])
                    else:
                        self.assertEqual(
                            self.client.delete(url, headers=self.auth).status_code, 204
                        )
                        self.assertEqual(self.sizes(), [0, 0, 0, 0])
                finally:
                    release.set()
            # A subsequent job on the same worker is a barrier for the late reply.
            barrier = self.create(tasks=["addition"])
            self.wait_for(barrier)
            self.assertEqual(len(calls), 2)
            self.client.delete(barrier, headers=self.auth)
            if action == "cancel":
                self.assertEqual(self.get(url)["status"], "cancelled")
                self.assertEqual(
                    self.client.get(url + "/results", headers=self.auth).status_code,
                    409,
                )
                self.client.delete(url, headers=self.auth)
            self.assertEqual(self.client.get(url, headers=self.auth).status_code, 404)
            self.assertEqual(self.sizes(), [0, 0, 0, 0])

    def test_attempt_budget_matches_m4_prefix_and_branch_counts(self):
        for mode in ("fixed", "interactive"):
            for checks in (("before",), ("after",), ("before", "after", "final")):
                plan = RunPlan(
                    lengths=(9, 12),
                    distances=(1, 4),
                    tasks=("update",),
                    mode=mode,
                    checkpoints=checks,
                )
                trace = run(plan)
                self.assertEqual(cost(plan), (len(trace["cases"]), len(trace["calls"])))
        self.start(max_calls=10, max_turns=8, max_samples=2)
        url = self.create(
            tasks=["addition"], mode="interactive", checkpoints=["before"]
        )
        self.assertEqual(self.wait_for(url)["call_budget"], 10)
        for options in (
            {"tasks": ["addition"], "mode": "interactive"},
            {"tasks": ["update"], "lengths": [9]},
            {},
        ):
            self.assertEqual(
                self.client.post("/runs", headers=self.auth, json=options).json(),
                {"error": "budget_exceeded"},
            )
