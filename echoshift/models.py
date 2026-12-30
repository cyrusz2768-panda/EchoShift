"""Stateless model boundary and bounded, observable attempts."""

import os
import re
import socket
import time
from dataclasses import dataclass
from http.client import HTTPException
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from typing import Optional, Protocol
from urllib.parse import urlsplit

KEY_ENV = "ECHOSHIFT_API_KEY"
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_CREDENTIAL = re.compile(r"(?i)\b(?:sk-[\w-]{8,}|bearer\s+\S+)")
_ESCAPE = re.compile(r'\\(?:u([0-9a-fA-F]{4})|(["\\/]))')
_MODEL_NAME = re.compile(r"[\w./:-]{1,160}")
ERROR_CODES = frozenset(
    {
        "timeout",
        "network_error",
        "request_error",
        "http_error",
        "invalid_response",
        "response_too_large",
        "sensitive_response",
        "worker_limit",
    }
)


def sensitive(text: str) -> bool:
    """Never copy a credential into a trace or a later conversation turn."""
    key = os.environ.get(KEY_ENV)
    return bool((key and key in text) or _CREDENTIAL.search(text))


@dataclass(frozen=True)
class ModelConfig:
    """Public configuration only. No credentials or arbitrary extra headers."""

    name: str
    endpoint: Optional[str] = None
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    timeout: float = 30.0
    retries: int = 0
    max_response_bytes: int = 65536

    def __post_init__(self) -> None:
        if not _MODEL_NAME.fullmatch(self.name) or sensitive(self.name):
            raise ValueError("invalid model name")
        if self.endpoint is not None:
            url = urlsplit(self.endpoint)
            if (
                url.scheme != "https"
                or not url.hostname
                or url.port == 0
                or url.username is not None
                or not re.fullmatch(
                    r"https://[\w.:\[\]-]+/[\w./-]+", self.endpoint, re.ASCII
                )
                or sensitive(self.endpoint)
            ):
                raise ValueError(
                    "expected a public HTTPS URL without credentials or query"
                )
        for name, upper in (
            ("temperature", 2),
            ("top_p", 1),
            ("timeout", 300),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= upper:
                raise ValueError("invalid sampling or timeout setting")
            object.__setattr__(self, name, float(value))
        if self.timeout == 0 or self.top_p == 0:
            raise ValueError("timeout and top_p must be positive")
        for value, lower, upper in (
            (self.max_tokens, 1, 32768),
            (self.retries, 0, 3),
            (self.max_response_bytes, 1, 1048576),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("invalid request limit")


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Optional[dict] = None
    refusal: Optional[str] = None
    finish_reason: Optional[str] = None
    response_model: Optional[str] = None
    runtime: Optional[dict] = None


class ModelAdapter(Protocol):
    """Each attempt gets only a fresh immutable transcript, never a sample."""

    config: ModelConfig

    def complete(self, messages: tuple[Message, ...]) -> Reply: ...


class ModelError(Exception):
    def __init__(self, code: str, http_status: Optional[int] = None):
        self.code = code if code in ERROR_CODES else "request_error"
        self.http_status = (
            http_status
            if type(http_status) is int and 100 <= http_status <= 599
            else None
        )
        super().__init__(self.code)


def decode_escapes(text: str) -> str:
    """Inspect JSON escapes even in malformed replies, without altering scoring."""
    return _ESCAPE.sub(lambda m: m[2] or chr(int(m[1], 16)), text)


def _check_text(text: str, limit: int) -> None:
    if not isinstance(text, str):
        raise ModelError("invalid_response")
    if len(text) > limit or len(text.encode("utf-8")) > limit:
        raise ModelError("response_too_large")
    if sensitive(text):
        raise ModelError("sensitive_response")
    if "\\" in text and sensitive(decode_escapes(text)):
        raise ModelError("sensitive_response")


def empty_reply() -> dict:
    return {
        "raw_answer": None,
        "response_model": None,
        "refusal": None,
        "finish_reason": None,
        "usage": None,
    }


def checked_reply(reply: Reply, limit: int) -> dict:
    """Allowlist provider metadata and isolate malformed or oversized replies."""
    if not isinstance(reply, Reply):
        raise ModelError("invalid_response")
    _check_text(reply.text, limit)
    if reply.refusal is not None:
        _check_text(reply.refusal, limit)
    usage = {}
    if isinstance(reply.usage, dict):
        for key in USAGE_KEYS:
            value = reply.usage.get(key)
            if type(value) is int and 0 <= value <= 2**63 - 1:
                usage[key] = value
    finish = reply.finish_reason
    if finish not in (
        None,
        "stop",
        "length",
        "content_filter",
        "tool_calls",
        "function_call",
    ):
        finish = "other"
    name = reply.response_model
    if not isinstance(name, str) or not _MODEL_NAME.fullmatch(name) or sensitive(name):
        name = None
    result = {
        "raw_answer": reply.text,
        "response_model": name,
        "refusal": reply.refusal,
        "finish_reason": finish,
        "usage": usage or None,
    }
    if reply.runtime is not None:
        numbers = {
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
            "size",
            "size_vram",
        }
        if (
            not isinstance(reply.runtime, dict)
            or set(reply.runtime) != numbers | {"body_sha256"}
            or not re.fullmatch("[0-9a-f]{64}", str(reply.runtime["body_sha256"]))
            or any(
                type(reply.runtime[k]) is not int or not 0 <= reply.runtime[k] < 2**63
                for k in numbers
            )
        ):
            raise ModelError("invalid_response")
        result["runtime"] = dict(reply.runtime)
    return result


def _attempt(
    model: ModelAdapter, messages: tuple[Message, ...]
) -> tuple[dict, Optional[str], Optional[int]]:
    try:
        reply = model.complete(messages)
        return checked_reply(reply, model.config.max_response_bytes), None, None
    except ModelError as exc:
        return {}, exc.code, exc.http_status
    except (TimeoutError, socket.timeout):
        return {}, "timeout", None
    except (OSError, HTTPException):
        return {}, "network_error", None
    except Exception:  # noqa: BLE001 - isolate third-party adapter failures
        # Provider errors can contain the full URL, headers and response body.
        return {}, "request_error", None


def retryable(error: Optional[str], status: Optional[int]) -> bool:
    return error in ("timeout", "network_error") or (
        error == "http_error" and status in (408, 429, 500, 502, 503, 504)
    )


class ModelClient:
    """One run, one bounded set of workers. Never retry an in-flight attempt."""

    def __init__(
        self, model: ModelAdapter, *, slots: Optional[BoundedSemaphore] = None
    ):
        self.model = model
        self._slots = slots if slots is not None else BoundedSemaphore(4)

    def _timed_attempt(
        self, messages: tuple[Message, ...]
    ) -> tuple[dict, Optional[str], Optional[int], bool]:
        output: Queue = Queue(maxsize=1)

        def work() -> None:
            try:
                result = _attempt(self.model, messages)
            finally:
                self._slots.release()
            output.put(result)

        # Socket timeouts alone don't bound DNS or a slow trickle of bytes.
        if not self._slots.acquire(blocking=False):
            return {}, "worker_limit", None, False
        try:
            Thread(target=work, daemon=True).start()
        except RuntimeError:
            self._slots.release()
            return {}, "worker_limit", None, False
        try:
            reply, error, status = output.get(timeout=self.model.config.timeout)
        except Empty:
            return {}, "timeout", None, False
        return reply, error, status, retryable(error, status)

    def invoke(self, messages: tuple[Message, ...]) -> dict:
        start = time.monotonic()
        attempts = []
        for index in range(self.model.config.retries + 1):
            if index:
                time.sleep(0.1 * 2 ** (index - 1))
            then = time.monotonic()
            reply, error, status, retry = self._timed_attempt(messages)
            attempts.append(
                {
                    "elapsed_ms": round((time.monotonic() - then) * 1000, 3),
                    "error": error,
                    "http_status": status,
                }
            )
            if not retry:
                break
        return {
            **(reply or empty_reply()),
            "error": error,
            "attempts": attempts,
            "retry_count": len(attempts) - 1,
            "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
        }
