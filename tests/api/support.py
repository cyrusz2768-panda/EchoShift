"""Each app gets an empty database. Never use a real key or transport."""

import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from echoshift.api.app import create_app
from echoshift.api.config import Settings
from echoshift.api.store import Store
from echoshift.models import KEY_ENV


class APITest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "private", "test.sqlite3")
        self.store = Store(self.path)
        self.key = uuid4().hex
        env = patch.dict(os.environ, {KEY_ENV: self.key})
        env.start()
        self.addCleanup(env.stop)
        transport = patch("echoshift.chat.HTTPSConnection")
        self.transport = transport.start()
        self.addCleanup(transport.stop)

    def start(self, **options):
        settings = Settings(database=self.path, **options)
        client = TestClient(create_app(settings))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.client = client
        self.auth = self.session()

    def session(self):
        response = self.client.post("/sessions")
        self.assertEqual(response.status_code, 201)
        self.assertIn("no-store", response.headers["cache-control"])
        return {"Authorization": "Bearer " + response.json()["token"]}

    def create(self, **options):
        response = self.client.post("/runs", headers=self.auth, json=options)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["status"], "queued")
        return "/runs/" + response.json()["run_id"]

    def get(self, path):
        response = self.client.get(path, headers=self.auth)
        self.assertEqual(response.status_code, 200, response.text[:100])
        return response.json()

    def wait_for(self, path, status="succeeded"):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            job = self.get(path)
            if job["status"] == status:
                return job
            if job["status"] in ("failed", "cancelled", "succeeded"):
                self.fail(job)
            time.sleep(0.01)
        self.fail("worker did not reach expected state")

    def sizes(self):
        with self.store.transaction() as db:
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            return [
                db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("runs", "cases", "calls", "results")
            ]
