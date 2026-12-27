"""HTTPS adapter for non-streaming, text-only Chat Completions."""

import json
import os
from dataclasses import asdict
from http.client import HTTPSConnection
from urllib.parse import urlsplit

from .answer import strict_json
from .models import KEY_ENV, Message, ModelConfig, ModelError, Reply, checked_reply


def _key() -> str:
    value = os.environ.get(KEY_ENV, "")
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ValueError(f"set {KEY_ENV} in the environment")
    return value


def _parse(body: bytes) -> Reply:
    try:
        data = strict_json(body.decode("utf-8"))
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
        refusal = message.get("refusal")
        finish = choice.get("finish_reason")
        if content is None and (refusal or finish == "content_filter"):
            content = ""
        return Reply(content, data.get("usage"), refusal, finish, data.get("model"))
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        RecursionError,
    ):
        raise ModelError("invalid_response") from None


class ChatCompletions:
    """Use an explicit endpoint and opt-in. Never follow a redirect with a key."""

    def __init__(self, config: ModelConfig, *, allow_paid: bool = False):
        if allow_paid is not True:
            raise ValueError("real model requests require explicit authorization")
        if not config.endpoint:
            raise ValueError("a Chat Completions HTTPS endpoint is required")
        _key()
        self.config = config

    def complete(self, messages: tuple[Message, ...]) -> Reply:
        config = self.config
        url = urlsplit(config.endpoint)
        body = json.dumps(
            {
                "model": config.name,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "max_completion_tokens": config.max_tokens,
                "messages": [asdict(m) for m in messages],
            },
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        key = _key()
        conn = HTTPSConnection(url.hostname, url.port, timeout=config.timeout)
        try:
            conn.request(
                "POST",
                url.path,
                body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ModelError("http_error", response.status)
            data = response.read(config.max_response_bytes + 1)
        finally:
            conn.close()
        if len(data) > config.max_response_bytes:
            raise ModelError("response_too_large")
        reply = _parse(data)
        checked_reply(reply, config.max_response_bytes)
        if key in reply.text or key in (reply.refusal or ""):
            raise ModelError("sensitive_response")
        return reply
