"""Strict, GPU-independent client for batched vLLM agent decisions.

Each logical agent remains a separate chat request. The synchronous batch
barrier permits server-side continuous batching without changing a simulation
round's information timing. There is no response cache and no policy/model
fallback. vLLM KV-prefix caching is independent of response caching.

This client targets the current ``structured_outputs`` API (vLLM >= 0.12).
Pin the actual vLLM/model/tokenizer revisions in the server launch manifest.
Seeds are preserved on transport retries, but online scheduling can still
change outputs without vLLM batch invariance on supported hardware/models.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import http.client
import json
import math
import os
import random
import re
import ssl
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit


@dataclass(frozen=True)
class DecisionRequest:
    request_id: str
    system: str
    user: str
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(self.system, str) or not isinstance(self.user, str):
            raise TypeError("system and user must be strings")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if not -(2**63) <= self.seed < 2**63:
            raise ValueError("seed must fit a signed 64-bit integer")


@dataclass(frozen=True)
class HTTPResult:
    """Transport result; injection of this interface makes CPU testing simple."""

    status: int
    body: bytes
    headers: Mapping[str, str]


Transport = Callable[[str, bytes, Mapping[str, str], float], HTTPResult]


class CompletionValidationError(ValueError):
    """An output cannot be used; retrying identical sampling is not a repair."""


def _finite_setting(value, label, *, positive):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{label} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(converted) or (converted <= 0 if positive else converted < 0):
        raise ValueError(f"{label} must be finite and {'positive' if positive else 'nonnegative'}")
    return converted


def _usage_error(usage):
    if usage is None:
        return None
    if not isinstance(usage, dict):
        return "server token usage must be an object"
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = usage.get(name)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return f"invalid reported token usage: {name}"
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        return "reported total_tokens must equal prompt_tokens + completion_tokens"
    return None


class BatchGenerationError(RuntimeError):
    """No partial batch may be applied to the simulation after this error."""

    def __init__(self, failures: dict[str, dict[str, Any]], results: list[Any]):
        self.failures = failures
        self.results = results
        self.failed_request_ids = tuple(failures)
        first = next(iter(failures.items()))
        super().__init__(
            f"{len(failures)} LLM request(s) failed; no fallback. "
            f"First: {first[0]}: {first[1]['message']}"
        )


class _HTTPStatusError(RuntimeError):
    def __init__(self, status: int):
        self.status = status
        self.retryable = status in {408, 425, 429, 500, 502, 503, 504}
        super().__init__(f"vLLM returned HTTP {status}; see raw response in audit")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _sha(value: str | bytes) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _json_object_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CompletionValidationError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise CompletionValidationError(f"nonfinite JSON constant {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise CompletionValidationError(f"nonfinite JSON number {value}")
    return result


def _parse_json(value: str) -> Any:
    try:
        return json.loads(
            value,
            object_pairs_hook=_json_object_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (json.JSONDecodeError, TypeError) as exc:
        raise CompletionValidationError(f"invalid JSON: {exc}") from exc


def _validator(schema: dict):
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RuntimeError(
            "LLM runtime requires jsonschema>=4.23; install the runtime dependencies"
        ) from exc
    Draft202012Validator.check_schema(schema)

    # Remote references are deliberately unsupported: validation must neither
    # fetch resources nor depend on mutable external schema documents.
    def check_refs(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"$ref", "$dynamicRef"} and not value.startswith("#"):
                    raise ValueError("only local JSON schema references are supported")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)

    check_refs(schema)
    return Draft202012Validator(schema)


@lru_cache(maxsize=64)
def _compiled_validator(schema_json: str):
    """Bounded cache of immutable schema definitions, never model responses.

    Canonical content is the key: mutating a caller's dict cannot reuse an old
    validator. Its private schema is detached from the transport request schema.
    """
    return _validator(_parse_json(schema_json))


def _wire_schema(node):
    """Keep uniqueness checks local. vLLM 0.33 xgrammar rejects uniqueItems.

    Visit schema positions only so a field named uniqueItems, a constant or
    an enum value is never silently changed. The original schema remains in
    the audit and is always enforced by the client, including during replay.
    """
    if not isinstance(node, dict):
        return node
    result = node.copy()
    result.pop("uniqueItems", None)
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if isinstance(node.get(key), dict):
            result[key] = {name: _wire_schema(value) for name, value in node[key].items()}
    for key in ("anyOf", "allOf", "oneOf", "prefixItems"):
        if isinstance(node.get(key), list):
            result[key] = [_wire_schema(branch) for branch in node[key]]
    for key in ("items", "additionalProperties", "not", "if", "then", "else", "contains"):
        if isinstance(node.get(key), dict):
            result[key] = _wire_schema(node[key])
    return result


def validate_server_manifest(path, *, model, revision, base_url):
    """Check a launch declaration without claiming the live weights were attested."""
    raw = Path(path).read_bytes()
    data = _parse_json(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("format") != "wolfbench_vllm_1":
        raise ValueError("use a fresh server manifest from scripts/serve_vllm.sh")
    argv = data.get("argv")
    if (
        not isinstance(argv, list)
        or len(argv) < 4
        or not all(isinstance(v, str) for v in argv)
        or argv[1] != "serve"
    ):
        raise ValueError("invalid server launch command")

    # Accept only settings issued by the study launcher. Passing extra CLI
    # arguments (including aliases) can change the tokenizer, template or
    # model after the declared revisions were supplied.
    if not argv[2].strip() or argv[2].startswith("-"):
        raise ValueError("invalid server model path")
    settings = {
        "--served-model-name",
        "--host",
        "--port",
        "--tensor-parallel-size",
        "--data-parallel-size",
        "--max-model-len",
        "--max-num-seqs",
        "--gpu-memory-utilization",
        "--dtype",
        "--seed",
        "--generation-config",
        "--structured-outputs-config.backend",
        "--max-num-batched-tokens",
        "--revision",
        "--tokenizer-revision",
    }
    switches = {
        "--enable-request-id-headers",
        "--enable-prefix-caching",
        "--disable-prefix-caching",
        "--enable-chunked-prefill",
        "--disable-chunked-prefill",
    }
    flags = {}
    tokens = iter(argv[3:])
    for flag in tokens:
        key = flag.replace("--disable-", "--enable-")
        if key in flags or flag not in settings | switches:
            raise ValueError("unexpected or duplicate server manifest argument")
        if flag in switches:
            flags[key] = flag.startswith("--enable-")
        else:
            arg = next(tokens, "")
            if not arg.strip() or arg.startswith("-"):
                raise ValueError("missing server manifest argument")
            flags[flag] = arg

    def value(name):
        if name not in flags:
            raise ValueError(f"missing server flag {name}")
        return flags[name]

    port = int(value("--port"))
    host = value("--host").lower()
    url = urlsplit(base_url)
    local = {"127.0.0.1", "localhost", "::1"}
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/") not in ("", "/v1")
        or url.port == 0
        or (url.port or (443 if url.scheme == "https" else 80)) != port
        or (host not in {"::", "0.0.0.0", url.hostname} and not {host, url.hostname} <= local)
    ):
        raise ValueError("endpoint differs from the declared server host or port")
    tokenizer = value("--tokenizer-revision")
    version = data.get("vllm_version")
    batch = data.get("batch_invariant")
    context = int(value("--max-model-len"))
    if (
        model != value("--served-model-name")
        or not model
        or revision != value("--revision")
        or revision != data.get("weight_revision")
        or tokenizer != data.get("tokenizer_revision")
        or not all(
            re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha) for sha in (revision, tokenizer)
        )
        or not isinstance(version, str)
        or not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+[a-zA-Z0-9.+_-]*", version)
        or batch not in ("0", "1")
        or context <= 1536
        or value("--generation-config") != "vllm"
        or "--enable-request-id-headers" not in argv
    ):
        raise ValueError("model, immutable revision or serving configuration mismatch")
    # Exclude machine-specific executable and bind address from the model identity.
    omit = {argv.index(flag) + delta for flag in ("--host", "--port") for delta in (0, 1)}
    launch = [token for i, token in enumerate(argv) if i and i not in omit]
    identity = {
        "model": model,
        "revision": revision,
        "tokenizer_revision": tokenizer,
        "vllm_version": version,
        "max_model_len": context,
        "batch_invariant": batch == "1",
        "launch_sha256": _sha(_canonical(launch)),
    }
    if Path(argv[2]).is_absolute():
        from wolfbench.society.model_files import snapshot_identity

        try:
            identity.update(snapshot_identity(data["local_snapshot"]))
        except (KeyError, TypeError) as exc:
            raise ValueError("missing local model inventory in server manifest") from exc
    elif "local_snapshot" in data:
        raise ValueError("local model inventory requires an absolute snapshot path")
    return {
        "identity": identity,
        "identity_sha256": _sha(_canonical(identity)),
        "manifest_sha256": _sha(raw),
        "endpoint_port": port,
    }


class _HTTPTransport:
    """Bounded keep-alive pool. A failed exchange is NEVER replayed here.

    A socket belongs to one attempt until its response is fully consumed. Idle
    connections survive worker-thread turnover; close() runs at the batch barrier.
    """

    def __init__(self, max_idle=1):
        self.max_idle = max_idle
        self._idle = []
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._closed = False
        self._ssl_context = None

    def close(self):
        with self._lock:
            self._closed = True
            for _, connection in self._idle:
                connection.close()
            self._idle.clear()

    def __call__(self, url, body, headers, timeout):
        parsed = urlsplit(url)
        origin = (parsed.scheme, parsed.hostname, parsed.port)
        started = time.monotonic()

        def remaining():
            left = timeout - (time.monotonic() - started)
            if left <= 0:
                raise TimeoutError(f"request exceeded {timeout:g}s deadline")
            return left

        with self._lock:
            if self._closed or os.getpid() != self._pid:
                raise RuntimeError("HTTP transport closed or inherited across fork")
            connection = None
            for index in range(len(self._idle) - 1, -1, -1):
                if self._idle[index][0] == origin:
                    _, connection = self._idle.pop(index)
                    break
            if connection is None:
                kwargs = {"timeout": remaining()}
                cls = http.client.HTTPConnection
                if parsed.scheme == "https":
                    cls = http.client.HTTPSConnection
                    if self._ssl_context is None:
                        self._ssl_context = ssl.create_default_context()
                    kwargs["context"] = self._ssl_context
                connection = cls(parsed.hostname, parsed.port, **kwargs)
        reusable = False
        try:
            connection.timeout = remaining()
            if connection.sock is None:
                connection.connect()
            sock = connection.sock
            sock.settimeout(remaining())
            target = parsed.path or "/"
            if parsed.query:
                target += "?" + parsed.query
            connection.request("POST", target, body=body, headers=dict(headers))
            sock.settimeout(remaining())
            # Some Python versions leave the response open after read1 consumes
            # Content-Length. Finish it before returning the socket to the pool.
            with connection.getresponse() as response:
                chunks = []
                while not response.isclosed() and response.length != 0:
                    sock.settimeout(remaining())
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                if response.length not in (None, 0):
                    raise http.client.IncompleteRead(b"".join(chunks), response.length)
                result = HTTPResult(response.status, b"".join(chunks), dict(response.getheaders()))
            reusable = response.status == 200 and not response.will_close
            return result
        finally:
            with self._lock:
                if reusable and not self._closed and len(self._idle) < self.max_idle:
                    self._idle.append((origin, connection))
                else:
                    connection.close()


def _http_post(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> HTTPResult:
    """Standalone one-shot transport; backends own a persistent pool instead."""
    transport = _HTTPTransport()
    try:
        return transport(url, body, headers, timeout)
    finally:
        transport.close()


class VLLMBackend:
    """One local vLLM model, bounded HTTP concurrency, strict JSON decisions.

    ``retries`` counts additional attempts for transient network/HTTP errors.
    Validation/length/refusal failures are never retried until a favorable
    sample appears. Retry payloads are byte-identical, including sampling seed.
    Audit stores all prompts, schema, raw bodies, attempts and reported usage;
    credentials are omitted. If an audit path is supplied, rows are flushed
    immediately when each logical request finishes, including failed batches.
    Use ``retain_audit_rows=False`` with a path for long experiments.
    Optional sampling controls are omitted from requests and provenance when
    ``None`` to preserve the identity of existing experiment configurations.
    """

    simulated = False
    synchronous = True
    batch_barrier = True
    name = "vllm_openai_http"

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        *,
        concurrency: int = 64,
        request_timeout: float = 120.0,
        retries: int = 2,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        api_key: str | None = None,
        audit_path: str | Path | None = None,
        model_revision: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        retry_backoff: float = 0.25,
        retain_audit_rows: bool = True,
        transport: Transport | None = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be explicitly specified")
        for label, value, minimum in [
            ("concurrency", concurrency, 1),
            ("retries", retries, 0),
            ("max_tokens", max_tokens, 1),
        ]:
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{label} must be an integer >= {minimum}")
        for label, value, positive in [
            ("request_timeout", request_timeout, True),
            ("retry_backoff", retry_backoff, False),
            ("temperature", temperature, False),
        ]:
            _finite_setting(value, label, positive=positive)
        for label, value in [("top_p", top_p), ("min_p", min_p)]:
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{label} must be a finite number")
            lower_ok = value > 0 if label == "top_p" else value >= 0
            if not lower_ok or value > 1 or not math.isfinite(value):
                interval = "(0, 1]" if label == "top_p" else "[0, 1]"
                raise ValueError(f"{label} must be in {interval}")
        if top_k is not None:
            # vLLM accepts both 0 and the legacy -1 value to disable top-k.
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < -1:
                raise ValueError("top_k must be an integer >= -1")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, a query or a fragment")
        self.model = model
        self.base_url = base_url.rstrip("/")
        if parsed.path in {"", "/"}:
            self.base_url += "/v1"
        self.endpoint = self.base_url + "/chat/completions"
        self.concurrency = concurrency
        self.request_timeout = float(request_timeout)
        self.retries = retries
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None
        self.top_k = top_k
        self.min_p = float(min_p) if min_p is not None else None
        self.api_key = api_key
        self.model_revision = model_revision
        self.chat_template_kwargs = copy.deepcopy(chat_template_kwargs)
        if self.chat_template_kwargs is not None:
            if not isinstance(self.chat_template_kwargs, dict):
                raise TypeError("chat_template_kwargs must be an object")
            _canonical(self.chat_template_kwargs)
        self.retry_backoff = float(retry_backoff)
        if type(retain_audit_rows) is not bool:
            raise ValueError("retain_audit_rows must be bool")
        self.retain_audit_rows = retain_audit_rows
        self.audit_path = Path(audit_path) if audit_path is not None else None
        if not retain_audit_rows and self.audit_path is None:
            raise ValueError("retain_audit_rows=False requires an audit_path")
        self._http_transport = _HTTPTransport(concurrency) if transport is None else None
        self._transport = transport or self._http_transport
        self._closed = False
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._audit_file = None
        self._audit_failure = None
        self.audit_rows: list[dict[str, Any]] = []
        self._batch_number = 0
        self._stats: dict[str, int | float] = {
            "batches": 0,
            "failed_batches": 0,
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "attempts": 0,
            "retries": 0,
            "recovered_requests": 0,
            "remote_attempts": 0,
            "simulated_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "usage_missing_attempts": 0,
            "usage_invalid_attempts": 0,
            "batch_seconds": 0.0,
            "request_seconds": 0.0,
            "http_seconds": 0.0,
            "cache_hits": 0,
        }

    @property
    def provenance(self) -> dict[str, Any]:
        config = {
            "backend": self.name,
            "model": self.model,
            "model_revision": self.model_revision,
            "revision_verified": False,
            "base_url": self.base_url,
            "concurrency": self.concurrency,
            "request_timeout": self.request_timeout,
            "retries": self.retries,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": copy.deepcopy(self.chat_template_kwargs),
            "retry_backoff": self.retry_backoff,
            "schema_api": "structured_outputs.json",
            "simulated": self.simulated,
            "response_cache": False,
            "reproducibility": "seeded; pin server/hardware and validate batch invariance",
        }
        for name in ("top_p", "top_k", "min_p"):
            value = getattr(self, name)
            if value is not None:
                config[name] = value
        config["configuration_sha256"] = _sha(_canonical(config))
        return config

    @property
    def fingerprint(self) -> str:
        return self.provenance["configuration_sha256"]

    @property
    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return dict(self._stats)

    @property
    def calls(self) -> int:
        return int(self.stats["requests"])

    @property
    def failures(self) -> int:
        return int(self.stats["failures"])

    @property
    def cache_hits(self) -> int:
        return 0

    def close(self) -> None:
        with self._batch_lock:
            self._closed = True
            if self._http_transport is not None:
                self._http_transport.close()
            with self._lock:
                if self._audit_file is not None:
                    self._audit_file.close()
                    self._audit_file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _payload(self, request: DecisionRequest, schema: dict) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "seed": request.seed,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "n": 1,
            "stream": False,
            "structured_outputs": {"json": _wire_schema(schema)},
        }
        for name in ("top_p", "top_k", "min_p"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        if self.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        return payload

    def _send(
        self, request: DecisionRequest, body: bytes, headers: Mapping[str, str]
    ) -> HTTPResult:
        return self._transport(self.endpoint, body, headers, self.request_timeout)

    def _prepare_audit(self) -> None:
        """Fail before dispatch if the durable audit destination is unusable."""
        with self._lock:
            if self._audit_failure is not None:
                raise RuntimeError(
                    "backend audit failed; no further requests are allowed: " + self._audit_failure
                )
            if self.audit_path is not None and self._audit_file is None:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                self._audit_file = self.audit_path.open("a", encoding="utf-8")

    def _record(self, row: dict) -> None:
        with self._lock:
            if self.audit_path is not None:
                try:
                    if self._audit_failure is not None:
                        raise OSError(self._audit_failure)
                    self._audit_file.write(_canonical(row) + "\n")
                    self._audit_file.flush()
                except (OSError, ValueError) as exc:
                    # The remote generation already happened. Keep its usage
                    # exactly once and make the whole batch unusable; retrying
                    # an audit write error must never resample the model.
                    self._audit_failure = str(exc)
                    row["status"] = "failure"
                    row["error"] = {
                        "type": "AuditPersistenceError",
                        "message": str(exc),
                        "retryable": False,
                    }
            if self.retain_audit_rows:
                self.audit_rows.append(copy.deepcopy(row))
            self._stats["requests"] += 1
            self._stats["successes" if row["status"] == "success" else "failures"] += 1
            count = len(row["attempts"])
            self._stats["attempts"] += count
            self._stats["retries"] += max(0, count - 1)
            self._stats["remote_attempts"] += 0 if self.simulated else count
            self._stats["simulated_requests"] += int(self.simulated)
            self._stats["recovered_requests"] += int(count > 1 and row["status"] == "success")
            self._stats["request_seconds"] += row["elapsed_seconds"]
            for attempt in row["attempts"]:
                self._stats["http_seconds"] += attempt["elapsed_seconds"]
                usage = attempt.get("usage")
                if _usage_error(usage) is not None:
                    self._stats["usage_invalid_attempts"] += 1
                if not isinstance(usage, dict) or not usage:
                    if attempt.get("http_status") == 200 and not self.simulated:
                        self._stats["usage_missing_attempts"] += 1
                    continue
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    count = usage.get(key)
                    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                        self._stats[key] += count

    def _decode(self, response: dict, validator) -> dict:
        if response.get("model") != self.model:
            raise CompletionValidationError(
                "server returned a different or missing model identifier"
            )
        if not isinstance(response.get("id"), str) or not response["id"]:
            raise CompletionValidationError("server response has no completion id")
        usage = response.get("usage")
        usage_error = _usage_error(usage)
        if usage_error is not None:
            raise CompletionValidationError(usage_error)
        if usage is not None and usage["completion_tokens"] > self.max_tokens:
            raise CompletionValidationError(
                "reported completion_tokens exceeds requested max_tokens"
            )
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise CompletionValidationError("exactly one completion choice is required")
        choice = choices[0]
        if (
            not isinstance(choice, dict)
            or type(choice.get("index")) is not int
            or choice["index"] != 0
        ):
            raise CompletionValidationError("completion choice index must be zero")
        if choice.get("finish_reason") != "stop":
            raise CompletionValidationError(
                f"incomplete or refused generation: finish_reason={choice.get('finish_reason')!r}"
            )
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("refusal"):
            raise CompletionValidationError("completion message is absent or refused")
        content = message.get("content")
        if not isinstance(content, str):
            raise CompletionValidationError("completion content must be JSON text")
        result = _parse_json(content)
        if not isinstance(result, dict):
            raise CompletionValidationError("decision JSON must be an object")
        errors = sorted(validator.iter_errors(result), key=lambda e: str(e.path))
        if errors:
            error = errors[0]
            raise CompletionValidationError(
                f"decision schema violation at {list(error.path)}: {error.message}"
            )
        return result

    def _generate_one(
        self,
        request: DecisionRequest,
        schema: dict,
        validator,
        batch_number: int,
        index: int,
        queued: float,
    ) -> tuple[Any, dict]:
        started = time.monotonic()
        body = _canonical(self._payload(request, schema)).encode("utf-8")
        # ASCII transport identity avoids restrictions on arbitrary agent ids.
        wire_id = "wolfbench-" + _sha(request.request_id)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Request-Id": wire_id,
        }
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        row = {
            "request_id": request.request_id,
            "wire_request_id": wire_id,
            "batch_number": batch_number,
            "input_index": index,
            "seed": request.seed,
            "system": request.system,
            "user": request.user,
            "schema": schema,
            "payload_sha256": _sha(body),
            "provenance": self.provenance,
            "simulated": self.simulated,
            "started_at": _utc_now(),
            "queue_seconds": started - queued,
            "attempts": [],
            "status": "failure",
        }
        result = None
        backoff = min(self.retry_backoff, 5.0)
        for attempt_index in range(self.retries + 1):
            attempt_started = time.monotonic()
            attempt = {
                "attempt": attempt_index + 1,
                "started_at": _utc_now(),
                "payload_sha256": _sha(body),
                "http_status": None,
                "response_id": None,
                "response_headers": {},
                "usage": None,
                "finish_reason": None,
                "raw_response": None,
                "error": None,
            }
            retryable = False
            try:
                http_result = self._send(request, body, headers)
                attempt["http_status"] = http_result.status
                attempt["response_headers"] = {
                    k: v
                    for k, v in http_result.headers.items()
                    if k.lower() in {"x-request-id", "content-type", "server", "retry-after"}
                }
                attempt["raw_response"] = http_result.body.decode("utf-8", errors="replace")
                invalid_utf8 = False
                try:
                    http_result.body.decode("utf-8")
                except UnicodeDecodeError:
                    invalid_utf8 = True
                    attempt["raw_response_base64"] = base64.b64encode(http_result.body).decode(
                        "ascii"
                    )
                if http_result.status != 200:
                    raise _HTTPStatusError(http_result.status)
                if invalid_utf8:
                    raise CompletionValidationError("server body is not valid UTF-8")
                response = _parse_json(attempt["raw_response"])
                if not isinstance(response, dict):
                    raise CompletionValidationError("server JSON response must be an object")
                attempt["response_id"] = response.get("id")
                attempt["usage"] = response.get("usage")
                choices = response.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    attempt["finish_reason"] = choices[0].get("finish_reason")
                echoed = next(
                    (v for k, v in http_result.headers.items() if k.lower() == "x-request-id"), None
                )
                if echoed is not None and echoed != wire_id:
                    raise CompletionValidationError("server echoed a different request id")
                result = self._decode(response, validator)
                row["status"] = "success"
                row["response_id"] = attempt["response_id"]
            except Exception as exc:
                retryable = isinstance(
                    exc, (TimeoutError, ConnectionError, OSError, http.client.HTTPException)
                )
                if isinstance(exc, _HTTPStatusError):
                    retryable = exc.retryable
                attempt["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "retryable": retryable,
                }
            finally:
                attempt["elapsed_seconds"] = time.monotonic() - attempt_started
                row["attempts"].append(attempt)
            if row["status"] == "success":
                break
            if not retryable or attempt_index == self.retries:
                row["error"] = attempt["error"]
                break
            attempt["retry_delay_seconds"] = backoff
            time.sleep(backoff)
            backoff = min(backoff * 2, 5.0)
        row["elapsed_seconds"] = time.monotonic() - started
        row["finished_at"] = _utc_now()
        if row["status"] == "success":
            row["decision"] = result
        self._record(row)
        return result if row["status"] == "success" else None, row

    def generate_batch(
        self, requests: Sequence[DecisionRequest], schema: dict | Sequence[dict]
    ) -> list[dict]:
        """Return input-order results only after every logical request settles.

        A batch error includes partial outputs for diagnostics, but never returns
        an incomplete list for use by the environment. IDs must be unique within
        the batch. Reusing an ID in a later invocation does not reuse its output.
        """
        materialized = list(requests)
        if any(not isinstance(req, DecisionRequest) for req in materialized):
            raise TypeError("generate_batch requires DecisionRequest instances")
        ids = [req.request_id for req in materialized]
        if len(ids) != len(set(ids)):
            raise ValueError("request_id values must be unique within a batch")
        schemas = [schema] * len(materialized) if isinstance(schema, dict) else schema
        if not isinstance(schemas, (list, tuple)) or any(not isinstance(s, dict) for s in schemas):
            raise TypeError("provide a JSON schema object or a sequence of schema objects")
        if len(schemas) != len(materialized):
            raise ValueError("need one decision schema per request")
        # Validate all schemas before any request reaches the server. Observations
        # constrain each agent to different available actions and visible IDs.
        encoded = [_canonical(s) for s in schemas]
        prepared = {key: (_parse_json(key), _compiled_validator(key)) for key in set(encoded)}
        if not materialized:
            return []
        # Serialize callers so concurrency also bounds the backend globally.
        with self._batch_lock:
            if self._closed or os.getpid() != self._pid:
                raise RuntimeError(
                    "backend closed or inherited across fork; create it in the worker"
                )
            self._prepare_audit()
            self._batch_number += 1
            batch_number = self._batch_number
            queued = time.monotonic()
            results: list[Any] = [None] * len(materialized)
            failures = {}

            def collect(index, request, outcome):
                result, row = outcome
                results[index] = result
                if row["status"] != "success":
                    failures[request.request_id] = row["error"]

            if len(materialized) == 1:
                request = materialized[0]
                collect(
                    0,
                    request,
                    self._generate_one(request, *prepared[encoded[0]], batch_number, 0, queued),
                )
            else:
                with ThreadPoolExecutor(
                    max_workers=min(self.concurrency, len(materialized)),
                    thread_name_prefix="wolfbench-vllm",
                ) as executor:
                    futures = {
                        executor.submit(
                            self._generate_one,
                            request,
                            *prepared[encoded[index]],
                            batch_number,
                            index,
                            queued,
                        ): (index, request)
                        for index, request in enumerate(materialized)
                    }
                    for future in as_completed(futures):
                        index, request = futures[future]
                        collect(index, request, future.result())
            with self._lock:
                self._stats["batches"] += 1
                self._stats["failed_batches"] += int(bool(failures))
                self._stats["batch_seconds"] += time.monotonic() - queued
            if failures:
                ordered_failures = {rid: failures[rid] for rid in ids if rid in failures}
                raise BatchGenerationError(ordered_failures, results)
            return results


def _mock_value(schema: Any, rng: random.Random, root: dict) -> Any:
    """Only a deterministic schema fixture generator, never a trading policy."""
    if schema is True:
        return None
    if schema is False:
        raise ValueError("cannot synthesize a false schema")
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        return _mock_value(target, rng, root)
    if "const" in schema:
        return copy.deepcopy(schema["const"])
    if "enum" in schema:
        return copy.deepcopy(rng.choice(schema["enum"]))
    if "default" in schema:
        return copy.deepcopy(schema["default"])
    if "oneOf" in schema or "anyOf" in schema:
        return _mock_value(rng.choice(schema.get("oneOf", schema.get("anyOf"))), rng, root)
    kind = schema.get("type", "object" if "properties" in schema else "null")
    if isinstance(kind, list):
        kind = next((t for t in kind if t != "null"), "null")
    if kind == "object":
        return {
            name: _mock_value(sub, rng, root) for name, sub in schema.get("properties", {}).items()
        }
    if kind == "array":
        return [
            _mock_value(schema.get("items", {}), rng, root)
            for _ in range(schema.get("minItems", 0))
        ]
    if kind == "string":
        return "x" * schema.get("minLength", 0)
    if kind in {"integer", "number"}:
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        high = schema.get("maximum", schema.get("exclusiveMaximum", max(low, 1)))
        if kind == "integer":
            value = math.ceil(low)
            if "exclusiveMinimum" in schema and value <= low:
                value += 1
            return value
        return (float(low) + float(high)) / 2.0
    if kind == "boolean":
        return bool(rng.randrange(2))
    return None


class MockBackend(VLLMBackend):
    """Explicit, prominently marked fixture backend for dry runs and tests."""

    simulated = True
    name = "simulated_schema_fixture"

    def __init__(
        self,
        *,
        responder: Callable[[DecisionRequest, dict], dict] | None = None,
        audit_path: str | Path | None = None,
        retain_audit_rows: bool = True,
    ):
        super().__init__(
            model="__simulated__",
            base_url="http://mock.invalid/v1",
            concurrency=1,
            retries=0,
            audit_path=audit_path,
            retain_audit_rows=retain_audit_rows,
        )
        self._responder = responder

    def _send(
        self, request: DecisionRequest, body: bytes, headers: Mapping[str, str]
    ) -> HTTPResult:
        schema = _parse_json(body.decode("utf-8"))["structured_outputs"]["json"]
        if self._responder is not None:
            result = self._responder(request, schema)
        elif {"orders", "message", "memory"} <= set(schema.get("properties", {})):
            result = {
                "orders": [],
                "message": {
                    "action": "none",
                    "asset": "",
                    "text": "",
                    "sentiment": 0,
                    "intensity": 0,
                    "confidence": 0.5,
                    "source_message_id": "",
                },
                "memory": "",
            }
        else:
            seed = int(_sha(f"{request.seed}\0{request.request_id}"), 16)
            result = _mock_value(schema, random.Random(seed), schema)
        response = {
            "id": "mock-" + _sha(request.request_id),
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": _canonical(result)},
                }
            ],
            "usage": None,
            "simulated": True,
        }
        return HTTPResult(
            200, _canonical(response).encode("utf-8"), {"X-Request-Id": headers["X-Request-Id"]}
        )


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def benchmark_main(argv: Sequence[str] | None = None) -> int:
    """Replay exported, real agent prompts; callable for CPU HTTP integration."""
    from wolfbench.society.llm import (
        LEGACY_REQUEST_LIMIT,
        RESEARCH_REQUEST_LIMIT,
        RequestBudget,
        verify_primary_binding,
    )

    parser = argparse.ArgumentParser(
        description="Benchmark actual WolfBench decision requests against vLLM", allow_abbrev=False
    )
    parser.add_argument("--requests-jsonl", required=True, type=Path)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--server-manifest", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--num-requests", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--chat-template-kwargs")
    parser.add_argument("--output", type=Path, default=Path("output/vllm_benchmark"))
    parser.add_argument(
        "--budget-ledger",
        type=Path,
        help="Path to the existing shared study ledger (fixed for CLI use)",
    )
    parser.add_argument(
        "--request-limit",
        type=int,
        choices=(LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT),
        default=LEGACY_REQUEST_LIMIT,
    )

    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    ledger = (root / "runs/campaign-real-requests.db").resolve()
    server = None
    if argv is None or (args.budget_ledger and args.budget_ledger.resolve() == ledger):
        # Direct module invocation must enforce the same ledger as the shell
        # wrapper. Programmatic callers use isolated test ledgers for fake HTTP.
        if args.budget_ledger is not None and args.budget_ledger.resolve() != ledger:
            parser.error("benchmark CLI cannot change the campaign ledger")
        if not (root / "research/experiment-budget.json").is_file() or not ledger.is_file():
            parser.error("benchmark requires an editable checkout with an existing pilot ledger")
        if not args.model_revision or not args.server_manifest:
            parser.error("benchmark requires --model-revision and --server-manifest")
        args.budget_ledger = ledger
    if args.server_manifest:
        if args.budget_ledger is None:
            parser.error("benchmark manifest requires the pilot ledger")
        try:
            server = validate_server_manifest(
                args.server_manifest,
                model=args.model,
                revision=args.model_revision,
                base_url=args.base_url,
            )
            verify_primary_binding(args.budget_ledger, server)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.budget_ledger is not None and args.retries != 0:
        parser.error("campaign benchmark requires --retries 0; every attempt must be reserved")
    if args.num_requests <= 0 or args.rounds <= 0:
        parser.error("num-requests and rounds must be positive")
    rows = []
    source_data = args.requests_jsonl.read_bytes()
    for line in source_data.decode("utf-8").splitlines():
        if line.strip():
            rows.append(_parse_json(line))
    if len(rows) < args.num_requests:
        parser.error(f"need {args.num_requests} actual requests; input has only {len(rows)}")
    # Completions are persisted in finish order. Sort before taking the
    # requested prefix, and keep each prompt paired with its own schema.
    if all("input_index" in row for row in rows):
        rows.sort(key=lambda row: (row.get("batch_number", 0), row["input_index"]))
    rows = rows[: args.num_requests]
    shared = _parse_json(args.schema.read_text(encoding="utf-8")) if args.schema else None
    schemas = [shared if args.schema else row.get("schema") for row in rows]
    if any(not isinstance(s, dict) for s in schemas):
        parser.error("provide --schema or input audit rows containing a JSON schema")
    if args.schema and any("schema" in row and row["schema"] != shared for row in rows):
        parser.error("cannot override an embedded per-request schema")
    for schema in schemas:
        _compiled_validator(_canonical(schema))
    source_requests = [
        DecisionRequest(row["request_id"], row["system"], row["user"], row["seed"]) for row in rows
    ]
    if len({req.request_id for req in source_requests}) != len(source_requests):
        parser.error("source requests must be distinct logical agent requests")
    args.output.mkdir(parents=True, exist_ok=True)
    # Do not overwrite or append an unrelated benchmark's provenance.
    audit_path = args.output / "requests.jsonl"
    report_path = args.output / "benchmark.json"
    if audit_path.exists() or report_path.exists():
        parser.error("output already contains a benchmark; choose a new --output directory")
    kwargs = _parse_json(args.chat_template_kwargs) if args.chat_template_kwargs else None
    backend = VLLMBackend(
        model=args.model,
        base_url=args.base_url,
        model_revision=args.model_revision,
        concurrency=args.concurrency,
        request_timeout=args.request_timeout,
        retries=args.retries,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        api_key=os.environ.get("VLLM_API_KEY"),
        audit_path=audit_path,
        chat_template_kwargs=kwargs,
    )
    budget = None
    if args.budget_ledger is not None:
        try:
            budget = RequestBudget(args.budget_ledger, kind="real", limit=args.request_limit)
            budget.check_benchmark_capacity(args.num_requests * args.rounds)
        except BaseException:
            if budget is not None:
                budget.close()
            backend.close()
            raise
    report = {
        "server_manifest": server,
        "budget": {"path": budget.path, "limit": budget.ceiling, "used_before": budget.used}
        if budget is not None
        else None,
        "created_at": _utc_now(),
        "simulated": False,
        "source_requests_path": str(args.requests_jsonl.resolve()),
        "source_sha256": _sha(source_data),
        "schema_sha256": _sha(_canonical(schemas[0]))
        if all(s == schemas[0] for s in schemas)
        else None,
        "ordered_schemas_sha256": _sha(_canonical(schemas)),
        "provenance": backend.provenance,
        "logical_agents_per_round": args.num_requests,
        "rounds": [],
        "notes": [
            "Nonstreaming HTTP: latency is complete-response latency, not TTFT.",
            "Later rounds may benefit from server KV-prefix reuse; no client response cache.",
            "This replays actual exported agent observations; it does not advance market state.",
            "Record server launch manifest and GPU inventory separately.",
        ],
    }

    def save_report() -> None:
        report["cumulative_stats"] = backend.stats
        if budget is not None:
            report["budget"]["used_after"] = budget.used
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(report_path)

    try:
        for round_index in range(args.rounds):
            requests = [
                DecisionRequest(
                    f"benchmark-{_sha(str(args.output.resolve()))[:24]}-{round_index}/{req.request_id}",
                    req.system,
                    req.user,
                    req.seed,
                )
                for req in source_requests
            ]
            first_row = len(backend.audit_rows)
            before = backend.stats
            started = time.monotonic()
            failure = None
            try:
                if budget is not None:
                    budget.reserve([request.request_id for request in requests])
                backend.generate_batch(requests, schemas)
            except BatchGenerationError as exc:
                failure = exc
            elapsed = time.monotonic() - started
            audit = backend.audit_rows[first_row:]
            durations = [row["elapsed_seconds"] for row in audit]
            total_latencies = [row["queue_seconds"] + row["elapsed_seconds"] for row in audit]
            after = backend.stats
            completion_tokens = after["completion_tokens"] - before["completion_tokens"]
            total_tokens = after["total_tokens"] - before["total_tokens"]
            summary = {
                "round": round_index,
                "elapsed_seconds": elapsed,
                "status": "failure" if failure else "success",
                "requests": len(requests),
                "successes": after["successes"] - before["successes"],
                "failures": after["failures"] - before["failures"],
                "attempts": after["attempts"] - before["attempts"],
                "requests_per_second": (after["successes"] - before["successes"]) / elapsed,
                "reported_completion_tokens": completion_tokens,
                "reported_total_tokens": total_tokens,
                "reported_completion_tokens_per_second": completion_tokens / elapsed,
                "reported_total_tokens_per_second": total_tokens / elapsed,
                "usage_missing_attempts": after["usage_missing_attempts"]
                - before["usage_missing_attempts"],
                "usage_invalid_attempts": after["usage_invalid_attempts"]
                - before["usage_invalid_attempts"],
                "request_latency_mean_seconds": statistics.mean(durations),
                "request_latency_p50_seconds": _percentile(durations, 0.50),
                "request_latency_p95_seconds": _percentile(durations, 0.95),
                "request_latency_p99_seconds": _percentile(durations, 0.99),
                "queue_plus_request_p95_seconds": _percentile(total_latencies, 0.95),
            }
            if failure:
                summary["errors"] = failure.failures
            elif budget is not None and (
                summary["usage_missing_attempts"] or summary["usage_invalid_attempts"]
            ):
                failure = ValueError("campaign benchmark requires valid token usage")
                summary["status"] = "failure"
                summary["errors"] = {"usage": str(failure)}
            report["rounds"].append(summary)
            save_report()
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            if failure:
                print(str(failure), file=sys.stderr)
                return 1
            # Persistent on-disk audits already contain full prompts and replies.
            backend.audit_rows.clear()
    finally:
        backend.close()
        if budget is not None:
            budget.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(benchmark_main())
