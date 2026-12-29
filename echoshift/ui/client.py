"""HTTP only. No shared clients, cookies, credential forwarding or result cache."""

import json
import os
import re
from urllib.parse import urlsplit

import httpx

MESSAGES = {
    401: "会话凭证无效。请恢复已有会话，或创建新会话。",
    403: "当前会话没有执行此操作的权限。",
    404: "找不到该实验或记录，请刷新历史实验。",
    409: "任务状态已变化或结果尚未就绪，请刷新。",
    413: "计划内容过长，请减少参数。",
    422: "参数无效或超过服务预算，请检查实验配置。",
    429: "服务队列已满，请稍后重试。",
}
MAX_EXPORT = 100 * 1024 * 1024


class ServiceError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class API:
    def __init__(self, token=None):
        self.base = os.getenv("ECHOSHIFT_API_URL", "http://127.0.0.1:8000").rstrip("/")
        try:
            url = urlsplit(self.base)
            if (
                not url.hostname
                or url.username is not None
                or url.path
                or url.query
                or url.fragment
                or url.port == 0
                or url.netloc.endswith(":")
                or (
                    url.scheme != "https"
                    and not (
                        url.scheme == "http"
                        and url.hostname in {"127.0.0.1", "localhost", "::1", "api"}
                    )
                )
            ):
                raise ValueError
        except ValueError:
            raise ServiceError("服务地址无效，请检查 ECHOSHIFT_API_URL。") from None
        if token is not None and not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            raise ServiceError(MESSAGES[401], 401)
        self._token = token

    def request(self, path, *, method="GET", body=None, download=False):
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        try:
            with httpx.stream(
                method,
                self.base + path,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(45 if download else 12, connect=3),
                trust_env=False,
                follow_redirects=False,
            ) as response:
                if not response.is_success:
                    status = response.status_code
                    raise ServiceError(
                        MESSAGES.get(status, "服务请求失败，请稍后重试。"), status
                    )
                if response.status_code == 204:
                    return None
                if download:
                    content = bytearray()
                    for chunk in response.iter_bytes():
                        if len(content) + len(chunk) > MAX_EXPORT:
                            raise ServiceError("文件超过 100 MiB，请通过 M5 流式导出。")
                        content.extend(chunk)
                    # Deleting a run mid-stream can end the response after a
                    # complete JSON row, but before its enclosing array ends.
                    try:
                        json.loads(content)
                    except ValueError:
                        raise ServiceError("导出中断，请检查任务状态后重试。") from None
                    return content.decode("utf-8")
                response.read()
                return response.json()
        except httpx.TimeoutException:
            raise ServiceError(
                "请求超时。提交后请先核对历史实验，避免重复运行。"
            ) from None
        except (httpx.HTTPError, httpx.InvalidURL):
            raise ServiceError(
                "无法连接评测服务，请检查 FastAPI 和网络连接。"
            ) from None
        except (ValueError, RecursionError):
            raise ServiceError("服务返回了无法解析的数据，请检查版本。") from None

    def history(self):
        runs = []
        while True:
            page = self.request(f"/runs?offset={len(runs)}&limit=50")
            runs.extend(page)
            if len(page) < 50:
                return list({r["run_id"]: r for r in runs}.values())

    def submit(self, plan, scenario):
        # A UI session never has authority to submit paid work.
        return self.request(
            "/runs",
            method="POST",
            body={
                **plan,
                "provider": "mock",
                "scenario": scenario,
                "allow_paid": False,
            },
        )

    def export(self, run_id, kind):
        return self.request(f"/runs/{run_id}/export/{kind}", download=True)
