"""Local-only M4 adapter. No discovery, redirects, proxy, credentials or pulls."""

import hashlib
import json
import re
import time
from dataclasses import asdict
from http.client import HTTPConnection
from pathlib import Path
from threading import Lock

from .answer import strict_json
from .models import ModelConfig, ModelError, Reply

VERSION = "m7-local-v1"
TAGS = ("qwen2.5:0.5b", "qwen2.5:1.5b")
PORT = 11435
_SERIAL = Lock()


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _claim(active):
    # The grammar encodes the public M3 contract, never case-dependent choices.
    fields = {
        "entity": {
            "enum": [
                "physics",
                "statistics",
                "algebra",
                "calculus",
                "algorithms",
                "databases",
                "study",
            ]
        },
        "attribute": {
            "enum": ["exam_date", "exam_room", "lecture_date", "daily_hours"]
        },
        "status": {
            "enum": ["active", "historical"]
            if active
            else ["withdrawn", "pending", "clarify", "unknown"]
        },
    }
    if active:
        fields["value"] = {"type": ["string", "number", "boolean"]}
    return _object(fields)


SCHEMA = _object(
    {"facts": {"type": "array", "items": {"anyOf": [_claim(True), _claim(False)]}}}
)


def encoded(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def profile(cfg, name):
    identity = next(i for i in cfg["models"] if i["name"] == name)
    return {
        "identity": identity,
        "ollama": {
            **cfg["ollama"],
            "protocol": VERSION,
            "schema_sha256": sha(encoded(SCHEMA)),
        },
    }


def validate_profile(config, metadata):
    model, opts = metadata["identity"], metadata["ollama"]
    if (
        config.name not in TAGS
        or model["name"] != config.name
        or config.endpoint is not None
        or config.retries
        or config.temperature != 0
        or config.top_p != 1
        or config.max_tokens != 512
        or config.timeout != 120
        or config.max_response_bytes != 65536
        or set(model) != {"name", "manifest", "weights", "weight_bytes", "parameters"}
        or any(
            type(model[k]) is not int or model[k] < 1
            for k in ("weight_bytes", "parameters")
        )
        or not all(
            re.fullmatch("[0-9a-f]{64}", h)
            for h in (model["manifest"], model["weights"], opts["template_sha256"])
        )
        or not re.fullmatch(r"\d+\.\d+\.\d+", opts["version"])
        or opts
        != {
            "version": opts["version"],
            "template_sha256": opts["template_sha256"],
            "protocol": VERSION,
            "quantization": "Q4_K_M",
            "seed": 7201,
            "num_ctx": 4096,
            "format": "facts-schema-v1",
            "keep_alive": "3m",
            "schema_sha256": sha(encoded(SCHEMA)),
        }
        or any(type(opts[k]) is not int for k in ("num_ctx", "seed"))
    ):
        raise ValueError("unexpected local identity or settings")


def request_body(config, metadata, messages):
    opts = metadata["ollama"]
    body = {
        "model": config.name,
        "messages": [asdict(m) for m in messages],
        "options": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "num_predict": config.max_tokens,
            "num_ctx": opts["num_ctx"],
            "seed": opts["seed"],
        },
        "keep_alive": opts["keep_alive"],
        "stream": False,
        "truncate": False,
    }
    # In M2-v1 only the final user question begins with 请. Main turns are free text.
    if messages[-1].content.startswith("请"):
        body["format"] = SCHEMA
    return body


def _api(path, body=None, *, timeout=10, limit=1048576):
    conn = HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        conn.request(
            "GET" if body is None else "POST",
            "/api/" + path,
            None if body is None else encoded(body),
            headers={"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        if res.status != 200:
            raise ModelError("http_error", res.status)
        raw = res.read(limit + 1)
        if len(raw) > limit:
            raise ModelError("response_too_large")
        record = strict_json(raw.decode())
        if not isinstance(record, dict):
            raise ModelError("invalid_response")
        return record
    except (ValueError, RecursionError):
        raise ModelError("invalid_response") from None
    finally:
        conn.close()


def verify_weights(identity):
    directory = Path.home() / ".ollama" / "models"
    tag = identity["name"].split(":")[1]
    manifest = (
        directory / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / tag
    )
    raw = manifest.read_bytes()
    record = strict_json(raw)
    # Ollama 0.40 stores an extra reference to the original registry manifest.
    # Verify both the pinned bytes and the exact local layer list.
    if sha(raw) != identity["manifest"]:
        original = directory / "blobs" / ("sha256-" + identity["manifest"])
        raw = original.read_bytes()
        reference = {
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "digest": "sha256:" + identity["manifest"],
            "size": len(raw),
        }
        if record["layers"].pop() != reference or record != strict_json(raw):
            raise ValueError("different local layers")
    layers = [
        r
        for r in record["layers"]
        if r["mediaType"] == "application/vnd.ollama.image.model"
    ]
    if (
        sha(raw) != identity["manifest"]
        or len(layers) != 1
        or layers[0]["digest"] != "sha256:" + identity["weights"]
    ):
        raise ValueError("wrong model manifest")
    path = directory / "blobs" / ("sha256-" + identity["weights"])
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if (
        path.stat().st_size != identity["weight_bytes"]
        or h.hexdigest() != identity["weights"]
    ):
        raise ValueError("wrong weight blob")


class Ollama:
    def __init__(self, cfg, name):
        self.config = ModelConfig(name=name, **cfg["settings"])
        self.metadata = profile(cfg, name)
        validate_profile(self.config, self.metadata)
        self.ready = False

    def _tags(self):
        identity = self.metadata["identity"]
        tags = [m for m in _api("tags")["models"] if m["name"] == self.config.name]
        if (
            len(tags) != 1
            or tags[0].get("remote_host")
            or tags[0].get("remote_model")
            or tags[0]["digest"] != identity["manifest"]
            or tags[0]["details"]["quantization_level"] != "Q4_K_M"
        ):
            raise ModelError("invalid_response")

    def _loaded(self):
        models = _api("ps")["models"]
        if not models:
            return None
        if (
            len(models) != 1
            or models[0]["name"] != self.config.name
            or models[0]["digest"] != self.metadata["identity"]["manifest"]
            or models[0]["context_length"] != self.metadata["ollama"]["num_ctx"]
        ):
            raise ModelError("invalid_response")
        return models[0]

    def verify(self):
        self.ready = False
        self._tags()
        self._loaded()
        info = _api("show", {"model": self.config.name})
        opts = self.metadata["ollama"]
        if (
            info.get("remote_model")
            or info.get("remote_host")
            or _api("version")["version"] != opts["version"]
            or info["details"]["quantization_level"] != opts["quantization"]
            or info["model_info"]["general.parameter_count"]
            != self.metadata["identity"]["parameters"]
            or info["model_info"]["qwen2.context_length"] < opts["num_ctx"]
            or sha(info["template"].encode()) != opts["template_sha256"]
        ):
            raise ValueError("different runtime, model or template")
        verify_weights(self.metadata["identity"])
        self.ready = True

    def complete(self, messages):
        with _SERIAL:
            if not self.ready:
                raise ModelError("invalid_response")
            try:
                self._tags()
                self._loaded()
                body = request_body(self.config, self.metadata, messages)
                data = _api(
                    "chat",
                    body,
                    timeout=self.config.timeout - 2,
                    limit=self.config.max_response_bytes,
                )
                loaded = self._loaded()
                if (
                    not loaded
                    or data["done"] is not True
                    or data["model"] != self.config.name
                    or data["message"]["role"] != "assistant"
                    or data["done_reason"] not in ("length", "stop")
                ):
                    raise ModelError("invalid_response")
                p, c = data["prompt_eval_count"], data["eval_count"]
                if (
                    type(p) is not int
                    or type(c) is not int
                    or p <= 0
                    or not 0 <= c <= self.config.max_tokens
                    or p + c > body["options"]["num_ctx"]
                ):
                    raise ModelError("invalid_response")
                usage = {
                    "prompt_tokens": p,
                    "completion_tokens": c,
                    "total_tokens": p + c,
                }
                runtime = {
                    key: data[key]
                    for key in (
                        "total_duration",
                        "load_duration",
                        "prompt_eval_duration",
                        "eval_duration",
                    )
                }
                runtime.update(
                    size=loaded["size"],
                    size_vram=loaded["size_vram"],
                    body_sha256=sha(encoded(body)),
                )
                return Reply(
                    data["message"]["content"],
                    usage,
                    finish_reason=data["done_reason"],
                    response_model=data["model"],
                    runtime=runtime,
                )
            except (KeyError, TypeError, IndexError):
                raise ModelError("invalid_response") from None

    def unload(self):
        with _SERIAL:
            self.ready = False
            if not self._loaded():
                return
            _api(
                "generate",
                {"model": self.config.name, "keep_alive": 0, "stream": False},
            )
            for _ in range(100):
                if not self._loaded():
                    return
                time.sleep(0.1)
            raise ValueError("model still loaded")
