"""Run actual Streamlit widgets against a private in-process FastAPI service."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from unittest.mock import patch
from urllib.parse import urlsplit

from streamlit.testing.v1 import AppTest

if find_spec("fastapi") is None:
    raise unittest.SkipTest("Install .[api,ui,test] to run UI integration tests")

from echoshift.offline import MockModel
from tests.api.support import APITest

APP = Path(__file__).parents[2] / "echoshift/ui/app.py"


class AppFlow(APITest):
    def setUp(self):
        super().setUp()
        self.start()

        def local(method, url, **kwargs):
            kwargs.pop("trust_env")
            kwargs.pop("timeout")
            uri = urlsplit(url)
            return self.client.stream(
                method, uri.path + ("?" + uri.query if uri.query else ""), **kwargs
            )

        for p in (
            patch("echoshift.ui.client.httpx.stream", local),
            patch.dict(os.environ, {"ECHOSHIFT_API_URL": "http://127.0.0.1:8000"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def app(self):
        app = AppTest.from_file(APP, default_timeout=10).run()
        self.assertFalse(app.exception)
        self.auth = {"Authorization": "Bearer " + app.session_state.token}
        return app

    def click(self, app, label):
        next(b for b in app.button if b.label == label).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def test_two_sessions_metrics_evidence_and_confirmed_deletion(self):
        first = self.app()
        self.click(first, "旧值误用对照")
        self.click(first, "开始评测")
        path = "/runs/" + first.session_state.monitor
        job = self.wait_for(path)
        self.assertEqual(job["call_budget"], 140)
        first.run()
        self.click(first, "查看结果")
        self.assertEqual(first.session_state.page, "board")
        self.assertEqual(len(first.get("plotly_chart")), 2)
        self.click(first, "回放错误")
        self.assertEqual(first.session_state.page, "trace")
        self.assertIn(
            "algebra.exam_date",
            [s.value for s in first.selectbox if s.label == "检查字段"],
        )
        second = self.app()
        self.assertNotEqual(second.session_state.token, first.session_state.token)
        self.click(second, "历史实验")
        self.assertNotIn("删除实验", [b.label for b in second.button])
        self.assertEqual(self.get("/runs"), [])
        self.auth = {"Authorization": "Bearer " + first.session_state.token}
        self.click(first, "历史实验")
        self.click(first, "删除实验")
        self.assertEqual(self.get(path)["status"], "succeeded")
        self.click(first, "保留实验")
        self.assertEqual(self.get(path)["status"], "succeeded")
        self.click(first, "删除实验")
        self.click(first, "确认永久删除")
        self.assertEqual(self.get("/runs"), [])
        self.transport.assert_not_called()

    def test_cancel_active_run_and_disable_invalid_plan(self):
        app = self.app()
        app.text_input(key="lengths").set_value("4").run()
        self.assertTrue(app.button(key="launch").disabled)
        self.click(app, "恢复默认配置")
        started, release = Event(), Event()
        original = MockModel.complete

        def wait(model, messages):
            started.set()
            release.wait(10)
            return original(model, messages)

        with patch.object(MockModel, "complete", wait):
            try:
                self.click(app, "开始评测")
                self.assertTrue(started.wait(5))
                self.click(app, "取消任务")
                self.assertEqual(self.get("/runs")[0]["status"], "cancelled")
            finally:
                release.set()
