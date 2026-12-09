from __future__ import annotations

import json
import logging
import os
import re
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, TypeVar
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

from pydantic import BaseModel, JsonValue, ValidationError

from ._providers.contracts import ProviderControlLevel
from ._providers.local import RuntimeEnvironment, process_dispatch_suspended

if TYPE_CHECKING:
    from ._providers.contracts import ProviderAdapterV2, ProviderInvocationRequest
    from ._providers.local import LocalDeepSeek, LocalOpenAI
    from .storage import StoryStore


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse: ...


class _TraceSink(Protocol):
    def record_llm_trace(
        self,
        book_id: str,
        chapter_no: int,
        *,
        trace_id: str,
        span_id: str,
        stage: str,
        provider: str,
        model: str,
        evidence: dict[str, JsonValue],
    ) -> None: ...


_Model = TypeVar("_Model", bound=BaseModel)
_FENCED_JSON = re.compile(
    r"^[ \t]*\x60{3}(?:json)?[ \t]*\r?\n(.*?)^[ \t]*\x60{3}[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_JSON_START = re.compile(r'\{|\[(?=\s*(?:"|[\[\]{}]|-?\d|true\b|false\b|null\b))')


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 字段重复 {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON 不允许非有限数值 {value}")


_JSON_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_object, parse_constant=_reject_constant
)


def parse_json_strict(raw_text: str, model_cls: type[_Model]) -> _Model:
    source = raw_text.removeprefix("\ufeff").strip()
    fenced = _FENCED_JSON.findall(source)
    if len(fenced) > 1:
        raise ValueError("只允许一个 JSON 输出")
    if fenced:
        source = fenced[0].strip()
        _JSON_DECODER.decode(source)
        return model_cls.model_validate_json(source, strict=True)

    try:
        _JSON_DECODER.decode(source)
    except json.JSONDecodeError:
        match = _JSON_START.search(source)
        if match is None:
            raise
        _, end = _JSON_DECODER.raw_decode(source, match.start())
        if source[end:].lstrip().startswith(("]", "}")):
            raise ValueError("JSON 输出包含多余的闭合符号")
        if _JSON_START.search(source, end):
            raise ValueError("只允许一个 JSON 输出")
        source = source[match.start() : end]
    return model_cls.model_validate_json(source, strict=True)


def json_validation_errors(error: ValueError | RecursionError) -> list[str]:
    if isinstance(error, ValidationError):
        return [
            f"{'.'.join(map(str, detail['loc'])) or 'JSON'}：{detail['msg']}"
            for detail in error.errors(include_url=False, include_input=False)
        ]
    return [f"JSON：{error}"]


def text_digest(text: str) -> str:
    return "sha256:" + sha256(text.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class _CallTrace:
    store: _TraceSink
    book_id: str
    chapter_no: int
    trace_id: str
    metadata: dict[str, JsonValue]
    recorded: bool = False
    provider: str = "llm_port"
    model: str = "unknown"

    def record_call(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool,
        stage: str,
        provider: str,
        response: LLMResponse | None = None,
        evidence: dict[str, JsonValue] | None = None,
    ) -> None:
        details: dict[str, JsonValue] = {
            **self.metadata,
            "system_sha256": text_digest(system),
            "user_sha256": text_digest(user),
            "requested_temperature": temperature,
            "requested_json_mode": json_mode,
            "outcome": "success" if response is not None else "error",
            "cost": {"status": "UNKNOWN"},
            **(evidence or {}),
        }
        self.provider = provider
        if response is not None:
            self.model = response.model
            details.update(
                {
                    "output_sha256": text_digest(response.text),
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "latency_ms": response.latency_ms,
                }
            )
        self.recorded = True
        self.store.record_llm_trace(
            self.book_id,
            self.chapter_no,
            trace_id=self.trace_id,
            span_id="call",
            stage=stage or "completion",
            provider=provider,
            model=self.model,
            evidence=details,
        )

    def complete(
        self,
        llm: LLMClient,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        provider = getattr(llm, "provider", "llm_port")
        try:
            response = llm.complete(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            )
        except Exception as error:
            if not self.recorded:
                self.record_call(
                    system,
                    user,
                    temperature=temperature,
                    json_mode=json_mode,
                    stage=stage,
                    provider=provider,
                    evidence={"error_type": type(error).__name__},
                )
            raise
        if not self.recorded:
            self.record_call(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
                provider=provider,
                response=response,
            )
        return response

    def record_gate(self, stage: str, evidence: dict[str, JsonValue]) -> None:
        self.store.record_llm_trace(
            self.book_id,
            self.chapter_no,
            trace_id=self.trace_id,
            span_id="gate",
            stage=stage,
            provider=self.provider,
            model=self.model,
            evidence={**self.metadata, **evidence},
        )


_active_trace: ContextVar[_CallTrace | None] = ContextVar("v2_llm_trace", default=None)


@contextmanager
def llm_trace_context(
    store: _TraceSink,
    book_id: str,
    chapter_no: int,
    *,
    metadata: dict[str, JsonValue] | None = None,
) -> Iterator[_CallTrace]:
    trace = _CallTrace(store, book_id, chapter_no, uuid4().hex, metadata or {})
    token = _active_trace.set(trace)
    try:
        yield trace
    finally:
        _active_trace.reset(token)


class _RequestBinder(Protocol):
    def __call__(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool,
        stage: str,
    ) -> ProviderInvocationRequest: ...


class ProviderCompletionError(RuntimeError):
    def __init__(self, outcome: str, *, retriable: bool = True) -> None:
        self.outcome = outcome
        self.retriable = retriable
        super().__init__(f"Provider completion did not yield usable text ({outcome})")


class ProviderOutputTruncated(ProviderCompletionError):
    finish_reason = "length"

    def __init__(self) -> None:
        super().__init__("incomplete_output")

    def __str__(self) -> str:
        return f"{super().__str__()} (finish_reason={self.finish_reason}, token limit reached)"


def _token_count(usage: Mapping[str, object], key: str) -> int | None:
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


_LOGGER = logging.getLogger(__name__)
BLUEPRINT_STAGES = frozenset(
    {"blueprint_theme_world", "blueprint_outline_cast", "blueprint_arcs"}
)
_BLUEPRINT_MODEL_STAGES = BLUEPRINT_STAGES | {"blueprint_roll_volume"}
_SKELETON_STAGES = frozenset({"chapter_skeleton", "skeleton_revision"})
_VNEXT_DIRECTOR_STAGES = frozenset(
    {
        "vnext_back_patch",
        "vnext_reconcile",
        "vnext_pass0_branch",
        "vnext_pass0_select",
        "vnext_pass1_chapter_ir",
        "vnext_daemon",
    }
)
_STAGE_MODELS = {
    "story_planning": "NOVEL_FORGE_V2_PLANNER_MODEL",
    "scene_writing": "NOVEL_FORGE_V2_WRITER_MODEL",
    "scene_patching": "NOVEL_FORGE_V2_WRITER_MODEL",
    "scene_rewrite": "NOVEL_FORGE_V2_WRITER_MODEL",
    "prose_polishing": "NOVEL_FORGE_V2_POLISHER_MODEL",
    "continuity_audit": "NOVEL_FORGE_V2_AUDITOR_MODEL",
    "plan_replay_check": "NOVEL_FORGE_V2_AUDITOR_MODEL",
    "delta_extraction": "NOVEL_FORGE_V2_EXTRACTOR_MODEL",
    "ledger_delta_extraction": "NOVEL_FORGE_V2_EXTRACTOR_MODEL",
}


_LAB_STAGES = frozenset({"lab_distill_domain", "lab_distill_novel"})


def provider_for_stage(stage: str) -> str:
    planning = os.environ.get("NOVEL_FORGE_PLANNING_PROVIDER", "").strip().lower()
    general = os.environ.get("NOVEL_FORGE_MODEL_PROVIDER", "").strip().lower()
    return (
        (planning or general)
        if stage == "story_planning"
        or stage in _BLUEPRINT_MODEL_STAGES | _SKELETON_STAGES | _VNEXT_DIRECTOR_STAGES
        or stage in _LAB_STAGES
        else (general or planning)
    )


def _model_override(stage: str) -> str:
    legacy = ("NOVEL_FORGE_PLANNING_MODEL", "NOVEL_FORGE_DRAFT_MODEL")
    if stage in _SKELETON_STAGES:
        specific = ("NOVEL_FORGE_V2_SKELETON_MODEL", "NOVEL_FORGE_V2_PLANNER_MODEL")
    elif stage in _BLUEPRINT_MODEL_STAGES:
        specific = ("NOVEL_FORGE_V2_BLUEPRINT_MODEL", "NOVEL_FORGE_V2_PLANNER_MODEL")
    elif stage in _LAB_STAGES:
        specific = (
            "NOVEL_FORGE_LAB_MODEL",
            "NOVEL_FORGE_VNEXT_DIRECTOR_MODEL",
            "NOVEL_FORGE_V2_PLANNER_MODEL",
        )
    elif stage in _VNEXT_DIRECTOR_STAGES:
        specific = ("NOVEL_FORGE_VNEXT_DIRECTOR_MODEL", "NOVEL_FORGE_V2_PLANNER_MODEL")
        if stage == "vnext_daemon":
            specific = ("NOVEL_FORGE_VNEXT_DAEMON_MODEL", *specific)
    else:
        specific = (_STAGE_MODELS.get(stage, ""),)
    if stage in _LAB_STAGES:
        legacy = ()
    elif (
        stage != "story_planning"
        and stage
        not in _BLUEPRINT_MODEL_STAGES | _SKELETON_STAGES | _VNEXT_DIRECTOR_STAGES
    ):
        legacy = tuple(reversed(legacy))
    keys = (*specific, "NOVEL_FORGE_V2_DEFAULT_MODEL", *legacy)
    return next(
        (value for key in keys if (value := os.environ.get(key, "").strip())), ""
    )


def _max_tokens_override(provider: str, stage: str) -> int | None:
    keys = ["NOVEL_FORGE_V2_MAX_TOKENS"]
    if stage == "story_planning" or stage in _BLUEPRINT_MODEL_STAGES | _SKELETON_STAGES:
        keys.insert(0, "NOVEL_FORGE_V2_PLANNER_MAX_TOKENS")
    elif stage in {"continuity_audit", "plan_replay_check"}:
        keys.insert(0, "NOVEL_FORGE_V2_AUDITOR_MAX_TOKENS")
    api_limit = 393_216 if provider == "deepseek" else 2_147_483_647
    for key in keys:
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        if re.fullmatch(r"[0-9]{1,10}", raw) and 0 < (value := int(raw)) <= api_limit:
            return value
        raise ValueError(
            f"{key} must be an integer between 1 and {api_limit} for {provider}"
        )
    return None


def _receipt_model(
    evidence: dict[str, JsonValue],
    requested: str,
    raw: object,
    provider: str,
    stage: str,
) -> str:
    returned = raw if isinstance(raw, str) and raw else None
    mismatch = returned is not None and returned != requested
    evidence.update({"returned_model": returned, "model_mismatch": mismatch})
    if mismatch:
        _LOGGER.warning(
            "V2 model mismatch on %s/%s: requested_model=%s returned_model=%s",
            provider,
            stage or "completion",
            requested,
            returned,
        )
    return returned or requested


def _temperature_supported(provider: str, model: str) -> bool:
    name = model.lower()
    return (
        provider != "codex-cli"
        and not name.startswith(("deepseek-reasoner", "gpt-5"))
        and not re.match(r"^o[134](?:-|$)", name)
    )


def _unsupported_temperature(error: Exception) -> bool:
    body = getattr(error, "body", None)
    if isinstance(error, HTTPError):
        if error.code not in {400, 422}:
            return False
        try:
            body = json.loads(error.read(65_536))
        except (ValueError, OSError):
            return False
    elif getattr(error, "status_code", None) not in {400, 422}:
        return False
    if not isinstance(body, Mapping):
        return False
    details = body.get("error", body)
    if not isinstance(details, Mapping):
        return False
    message = str(details.get("message", "")).casefold()
    if details.get("param") == "temperature" and details.get("code") in (
        "unsupported_parameter",
        "unsupported_value",
    ):
        return True
    return "temperature" in message and any(
        phrase in message
        for phrase in (
            "not supported",
            "does not support",
            "unsupported",
            "only the default",
        )
    )


class ExistingProviderLLMAdapter:
    def __init__(
        self,
        provider: ProviderAdapterV2 | LocalDeepSeek | LocalOpenAI,
        bind_request: _RequestBinder | None = None,
        *,
        store: StoryStore | None = None,
        book_id: str | None = None,
        chapter_no: int | None = None,
    ) -> None:
        if (book_id is None) != (chapter_no is None):
            raise ValueError("book_id and chapter_no must be supplied together")
        if book_id is not None and chapter_no is not None:
            if store is None:
                raise ValueError("A story store is required for a bound trace context")
            if not book_id.strip() or chapter_no < 1:
                raise ValueError(
                    "Trace context requires a book_id and a positive chapter_no"
                )
            self._book_context: tuple[str, int] | None = (book_id, chapter_no)
        else:
            self._book_context = None
        self._provider = provider
        self._bind_request = bind_request
        self._store = store
        self.provider = provider.provider

    @contextmanager
    def _trace_context(self) -> Iterator[_CallTrace | None]:
        active = _active_trace.get()
        if active is not None:
            if self._store is not None and active.store is not self._store:
                raise ValueError("The active trace uses a different story store")
            if (
                self._book_context is not None
                and (active.book_id, active.chapter_no) != self._book_context
            ):
                raise ValueError("The active trace targets a different book or chapter")
            if active.recorded:
                raise ValueError("Each LLM call requires a fresh trace context")
            yield active
        elif self._store is not None:
            if self._book_context is None:
                raise ValueError(
                    "Supply book_id and chapter_no or enter llm_trace_context before calling the Provider"
                )
            with llm_trace_context(self._store, *self._book_context) as trace:
                yield trace
        else:
            yield None

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        with self._trace_context() as trace:
            if self._bind_request is None:
                return self._invoke_local(
                    system, user, temperature, json_mode, stage, trace
                )
            return self._invoke(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
                trace=trace,
            )

    def _send_local(self, payload: dict) -> dict:
        if self.provider == "openai":
            transport = self._provider.transport
            response = transport.client.chat.completions.create(
                **payload,
                timeout=transport._generation_timeout(),
            )
            return response.model_dump()
        request = Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": "Bearer " + self._provider._api_key,
                "Content-Type": "application/json",
            },
        )
        with self._provider._transport(request, timeout=30.0) as response:
            return json.loads(response.read(16_000_001))

    def _invoke_local(
        self,
        system: str,
        user: str,
        temperature: float,
        json_mode: bool,
        stage: str,
        trace: _CallTrace | None,
    ) -> LLMResponse:
        environment = RuntimeEnvironment.current()
        if environment.controlled or trace is None:
            raise ValueError(
                "Direct V2 model calls require a local environment and a book/chapter trace"
            )
        if process_dispatch_suspended():
            raise ProviderCompletionError("dispatch_paused")
        if self.provider not in {"openai", "deepseek"}:
            raise ValueError(
                "Direct completion requires OpenAI or DeepSeek; CLI providers use the admitted binder"
            )
        model = _model_override(stage)
        if not model and self.provider == "deepseek":
            model = "deepseek-flash"
        if not model:
            raise ValueError(
                "Configure a V2 stage model or NOVEL_FORGE_V2_DEFAULT_MODEL"
            )
        max_tokens = _max_tokens_override(self.provider, stage)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if max_tokens is not None:
            key = (
                "max_tokens" if self.provider == "deepseek" else "max_completion_tokens"
            )
            payload[key] = max_tokens
        if self.provider == "deepseek":
            payload["thinking"] = {
                "type": "enabled"
                if model.startswith("deepseek-reasoner")
                else "disabled"
            }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        temperature_applied = _temperature_supported(self.provider, model)
        if temperature_applied:
            payload["temperature"] = temperature
        else:
            _LOGGER.warning("V2 omits temperature for reasoning model %s", model)
        trace.model = model
        evidence: dict[str, JsonValue] = {
            "requested_model": model,
            "returned_model": None,
            "max_output_tokens": max_tokens,
            "temperature_applied": temperature_applied,
            "temperature_status": "forwarded"
            if temperature_applied
            else "omitted_for_reasoning_model",
            "transport": "v2_local_chat_completion",
            "payload_sha256": text_digest(
                json.dumps(payload, ensure_ascii=False, sort_keys=True)
            ),
            "system_sha256": text_digest(system),
            "user_sha256": text_digest(user),
        }
        trace.store.record_llm_trace(
            trace.book_id,
            trace.chapter_no,
            trace_id=trace.trace_id,
            span_id="intent",
            stage=stage or "completion",
            provider=self.provider,
            model=model,
            evidence={**trace.metadata, **evidence, "status": "prepared"},
        )
        response = None
        started = perf_counter()
        try:
            evidence["request_sent"] = None
            try:
                data = self._send_local(payload)
            except Exception as error:
                if "temperature" not in payload or not _unsupported_temperature(error):
                    raise
                evidence["request_sent"] = True
                trace.store.record_llm_trace(
                    trace.book_id,
                    trace.chapter_no,
                    trace_id=trace.trace_id,
                    span_id="temperature_rejected",
                    stage=stage or "completion",
                    provider=self.provider,
                    model=model,
                    evidence={
                        **trace.metadata,
                        **evidence,
                        "outcome": "unsupported_temperature",
                    },
                )
                del payload["temperature"]
                evidence.update(
                    {
                        "temperature_applied": False,
                        "temperature_status": "omitted_for_reasoning_model",
                        "payload_sha256": text_digest(
                            json.dumps(payload, ensure_ascii=False, sort_keys=True)
                        ),
                    }
                )
                trace.store.record_llm_trace(
                    trace.book_id,
                    trace.chapter_no,
                    trace_id=trace.trace_id,
                    span_id="retry_intent",
                    stage=stage or "completion",
                    provider=self.provider,
                    model=model,
                    evidence={
                        **trace.metadata,
                        **evidence,
                        "request_sent": None,
                        "status": "prepared",
                    },
                )
                evidence["request_sent"] = None
                data = self._send_local(payload)
            evidence.update(
                {"request_sent": True, "provider_request_id": data.get("id")}
            )
            returned_model = _receipt_model(
                evidence, model, data.get("model"), self.provider, stage
            )
            usage = data.get("usage") or {}
            token_details = usage.get("completion_tokens_details")
            if isinstance(token_details, Mapping):
                evidence["reasoning_tokens"] = _token_count(
                    token_details, "reasoning_tokens"
                )
            evidence.update(
                {
                    "prompt_tokens": _token_count(usage, "prompt_tokens"),
                    "completion_tokens": _token_count(usage, "completion_tokens"),
                }
            )
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            evidence["finish_reason"] = finish_reason
            if finish_reason == "length":
                evidence["truncated"] = True
                raise ProviderOutputTruncated()
            text = choice["message"].get("content")
            if finish_reason != "stop" or not isinstance(text, str) or not text.strip():
                raise ProviderCompletionError("incomplete_output")
            response = LLMResponse(
                text,
                returned_model,
                evidence["prompt_tokens"],
                evidence["completion_tokens"],
                (perf_counter() - started) * 1000,
            )
            return response
        except Exception as error:
            evidence["error_type"] = type(error).__name__
            evidence["latency_ms"] = (perf_counter() - started) * 1000
            evidence["reconciliation_required"] = evidence["request_sent"] is None
            if isinstance(error, ProviderCompletionError):
                evidence["outcome"] = error.outcome
                raise
            raise ProviderCompletionError("transport_or_response_unknown") from error
        finally:
            trace.record_call(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
                provider=self.provider,
                response=response,
                evidence=evidence,
            )

    def _invoke(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool,
        stage: str,
        trace: _CallTrace | None,
    ) -> LLMResponse:
        evidence: dict[str, JsonValue] = {"request_sent": False}
        request = None
        response = None
        started = perf_counter()
        try:
            request = self._bind_request(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            )
            evidence.update(
                {
                    "provider_trace_id": request.trace_id,
                    "provider_stage": request.stage,
                    "operation_id": request.operation_id,
                    "external_effect_id": request.external_effect_id,
                    "request_hash": request.request_hash,
                    "requested_model": request.model,
                    "returned_model": None,
                }
            )
            routed = _model_override(stage)
            if routed and routed != request.model:
                raise ValueError(
                    "The admitted request does not match the configured V2 stage model"
                )
            if self.provider in {"openai", "deepseek"}:
                admitted_cap = _token_count(
                    request.request_payload, "max_output_tokens"
                )
                evidence["max_output_tokens"] = admitted_cap
                configured_cap = _max_tokens_override(self.provider, stage)
                if configured_cap is not None and configured_cap != admitted_cap:
                    raise ValueError(
                        "The configured V2 token limit differs from the admitted request"
                    )
            if self.provider in {"codex-cli", "openai", "deepseek"}:
                evidence["temperature_status"] = (
                    "omitted_for_reasoning_model"
                    if self.provider != "codex-cli"
                    and not _temperature_supported(self.provider, request.model)
                    else "unavailable_in_admitted_transport"
                )
                _LOGGER.warning(
                    "Admitted Provider transport %s does not expose V2 temperature",
                    self.provider,
                )
            if request.provider != self.provider:
                raise ValueError(
                    "The bound Provider request targets a different adapter"
                )
            if (
                self._provider.capability_profile.control_level
                == ProviderControlLevel.V2_CONTROLLED
            ):
                if not request.provider_admission:
                    raise ValueError("PROVIDER_ADMISSION_REQUIRED")
                if process_dispatch_suspended():
                    raise ProviderCompletionError("dispatch_paused")
            started = perf_counter()
            evidence["request_sent"] = None
            result = self._provider.invoke(request)
            elapsed = (perf_counter() - started) * 1000
            evidence.update(
                {
                    "outcome": result.outcome,
                    "request_sent": result.request_sent,
                    "provider_request_id": result.handle.provider_request_id
                    if result.handle
                    else None,
                    "latency_ms": elapsed,
                }
            )
            data = result.evidence
            returned_model = _receipt_model(
                evidence,
                request.model,
                data.get("served_model_id") or data.get("model_id"),
                self.provider,
                stage,
            )
            finish_reason = data.get("finish_reason")
            evidence["finish_reason"] = finish_reason
            if finish_reason == "length":
                evidence["truncated"] = True
            raw_usage = data.get("usage")
            usage = raw_usage if isinstance(raw_usage, Mapping) else {}
            prompt_tokens = _token_count(usage, "input_tokens")
            completion_tokens = _token_count(usage, "output_tokens")
            evidence.update(
                {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
            )
            cost = data.get("cost")
            if isinstance(cost, dict):
                evidence["cost"] = cost
            if finish_reason == "length" and result.request_sent is True:
                raise ProviderOutputTruncated()
            if result.outcome != "success":
                raise ProviderCompletionError(
                    result.outcome, retriable=result.request_sent is not None
                )
            message = data.get("message")
            text = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(text, str):
                text = data.get("raw_output_text")
            if not isinstance(text, str):
                output = data.get("result")
                if not isinstance(output, dict):
                    raise ProviderCompletionError("missing_output")
                text = json.dumps(output, ensure_ascii=False)
            response = LLMResponse(
                text,
                returned_model,
                prompt_tokens,
                completion_tokens,
                elapsed,
            )
            return response
        except Exception as error:
            evidence["error_type"] = type(error).__name__
            evidence.setdefault("latency_ms", (perf_counter() - started) * 1000)
            if evidence["request_sent"] is None:
                evidence["request_sent"] = getattr(error, "request_sent", None)
            if isinstance(error, ProviderCompletionError):
                evidence["outcome"] = error.outcome
            raise
        finally:
            if trace is not None:
                if request is not None:
                    trace.model = request.model
                trace.record_call(
                    system,
                    user,
                    temperature=temperature,
                    json_mode=json_mode,
                    stage=stage,
                    provider=self.provider,
                    response=response,
                    evidence=evidence,
                )


_FakeResponse = LLMResponse | str


class FakeLLMClient:
    provider = "fake"

    def __init__(
        self,
        responses: Iterable[_FakeResponse] = (),
        *,
        responses_by_stage: Mapping[str, _FakeResponse | Iterable[_FakeResponse]]
        | None = None,
    ) -> None:
        self._responses = deque(responses)
        self._by_stage = {
            stage: deque([items] if isinstance(items, (str, LLMResponse)) else items)
            for stage, items in (responses_by_stage or {}).items()
        }
        self.calls: list[tuple[str, str, float, bool, str]] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        self.calls.append((system, user, temperature, json_mode, stage))
        queue = self._by_stage.get(stage, self._responses)
        if not queue:
            raise RuntimeError(f"No fake response queued for stage {stage!r}")
        value = queue.popleft()
        return (
            value
            if isinstance(value, LLMResponse)
            else LLMResponse(value, "fake", 0, 0, 0)
        )
