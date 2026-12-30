"""Private JSON export and deterministic replay without constructing an adapter."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional
from uuid import UUID

from .answer import strict_json
from .models import (
    ERROR_CODES,
    Message,
    ModelConfig,
    ModelError,
    Reply,
    checked_reply,
    empty_reply,
    retryable,
    sensitive,
)
from .runner import TRACE_VERSION, RunPlan, digest, execute


def save_trace(trace: dict, path: Path) -> None:
    """Create a new owner-only file. Never overwrite a previous experiment."""
    data = json.dumps(trace, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if sensitive(data):
        raise ValueError("sensitive trace")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
        "w",
        encoding="utf-8",
    ) as stream:
        stream.write(data)
        stream.write("\n")


def recorded_reply(call: dict, config: ModelConfig) -> dict:
    """Only observed reply and timing data may be reused during replay."""
    attempts = call["attempts"]
    if not 1 <= len(attempts) <= config.retries + 1:
        raise ValueError("invalid attempt count")
    for index, attempt in enumerate(attempts):
        if set(attempt) != {"elapsed_ms", "error", "http_status"}:
            raise ValueError("invalid attempt metadata")
        code, status = attempt["error"], attempt["http_status"]
        if code is not None and code not in ERROR_CODES:
            raise ValueError("unknown error")
        if status is not None and (type(status) is not int or not 100 <= status <= 599):
            raise ValueError("invalid HTTP status")
        if index < len(attempts) - 1 and not retryable(code, status):
            raise ValueError("unexpected retry")
    for item in (call, *attempts):
        elapsed = item["elapsed_ms"]
        if type(elapsed) not in (float, int) or elapsed < 0:
            raise ValueError("invalid timing")
    error = attempts[-1]["error"]
    response = empty_reply()
    if error is None:
        reply = Reply(
            call["raw_answer"],
            call["usage"],
            call["refusal"],
            call["finish_reason"],
            call["response_model"],
            call.get("runtime"),
        )
        response = checked_reply(reply, config.max_response_bytes)
    return {
        **response,
        "error": error,
        "attempts": [dict(a) for a in attempts],
        "retry_count": len(attempts) - 1,
        "elapsed_ms": call["elapsed_ms"],
    }


def replay_trace(trace: dict) -> dict:
    """Regenerate prompts, histories, grades and aggregates from recorded replies."""
    try:
        record = dict(trace)
        checksum = record.pop("checksum")
        if record["trace_version"] != TRACE_VERSION or digest(record) != checksum:
            raise ValueError("invalid trace")
        plan = RunPlan(**record["plan"])
        model = dict(record["model"])
        adapter = model.pop("adapter")
        if (
            not isinstance(adapter, str)
            or not adapter.isidentifier()
            or sensitive(adapter)
        ):
            raise ValueError("invalid adapter")
        local = {}
        if adapter == "Ollama":
            from .ollama import encoded, request_body, sha, validate_profile

            local = {k: model.pop(k) for k in ("identity", "ollama")}
        config = ModelConfig(**model)
        if local:
            validate_profile(config, local)
        run_id = UUID(record["run_id"]).hex
        calls = iter(record["calls"])

        def observe(messages: tuple[Message, ...]) -> dict:
            call = next(calls, None)
            if call is None or call["messages"] != [asdict(m) for m in messages]:
                raise ValueError("unexpected input")
            if (
                local
                and not call["error"]
                and (
                    call["runtime"]["body_sha256"]
                    != sha(encoded(request_body(config, local, messages)))
                    or call["response_model"] != config.name
                )
            ):
                raise ValueError("unexpected local input or model")
            return recorded_reply(call, config)

        rebuilt = execute(
            plan, {"adapter": adapter, **asdict(config), **local}, observe, run_id
        )
        if rebuilt["checksum"] != checksum:
            raise ValueError("trace does not match regenerated run")
        return rebuilt
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        ModelError,
        RecursionError,
    ):
        raise ValueError("invalid, inconsistent or incompatible trace") from None


def load_trace(path: Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
        if sensitive(text):
            raise ValueError("sensitive trace")
        data = strict_json(text)
        if not isinstance(data, dict):
            raise TypeError("invalid JSON object")
    except (ValueError, TypeError, RecursionError):
        raise ValueError("invalid trace file") from None
    return replay_trace(data)


def overview(trace: dict) -> dict:
    return {key: trace[key] for key in ("run_id", "conditions_id", "summary")}


def inspect_request(trace: dict, key: str) -> dict:
    call = next((c for c in trace["calls"] if c["request_id"] == key), None)
    result = next((r for r in trace["results"] if r["request_id"] == key), None)
    if not call and not result:
        raise ValueError("unknown request_id")
    detail = {
        "run_id": trace["run_id"],
        "model": trace["model"],
        "call": call,
        "result": result,
    }
    if result and result["blocked_by"]:
        detail["cause"] = next(
            c for c in trace["calls"] if c["request_id"] == result["blocked_by"]
        )
    if not result:
        case = next(c for c in trace["cases"] if c["case_id"] == call["case_id"])
        detail["state"] = case["turns"][call["turn"] - 1]
    return detail


class SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse would otherwise echo unknown options and their values.
        if sensitive(message) or "unrecognized arguments" in message:
            message = "参数无效，密钥只能通过环境变量提供"
        super().error(message)


def main(argv: Optional[list[str]] = None) -> None:
    parser = SafeParser(
        prog="python3 -m echoshift.trace",
        description="仅用本地记录重建对话并复算评分",
        allow_abbrev=False,
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--request-id", help="查看指定请求的输入、回答与评分或状态")
    args = parser.parse_args(argv)
    try:
        trace = load_trace(args.path)
        output = (
            inspect_request(trace, args.request_id)
            if args.request_id
            else overview(trace)
        )
    except (ValueError, OSError):
        parser.error("无法读取或验证 Trace，请检查文件、版本和请求编号")
    print(
        json.dumps(
            output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
