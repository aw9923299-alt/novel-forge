"""SECURITY: Lab provider traces retain only selected metadata and digests."""

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from novel_forge.v2.llm_port import LLMClient, LLMResponse, llm_trace_context

from ._io import asset_path, canonical_json

_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,95}")
_HASH = re.compile(r"sha256:[a-f0-9]{64}")
_HASH_FIELDS = ("system_sha256", "user_sha256", "payload_sha256", "output_sha256")
_COUNT_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "max_output_tokens",
)
_FLAG_FIELDS = (
    "request_sent",
    "truncated",
    "temperature_applied",
    "reconciliation_required",
)
_LABEL_FIELDS = (
    "requested_model",
    "returned_model",
    "provider_request_id",
    "status",
    "outcome",
    "finish_reason",
    "error_type",
)


class LabRequestLimitError(RuntimeError):
    pass


class _LabTraceSink:
    def __init__(self, lab_dir: Path, max_requests: int | None):
        self.max_requests = max_requests
        self.request_count = 0
        self.run_id = f"lab-{uuid4().hex}"
        self.path = asset_path(lab_dir, "traces", f"{self.run_id}.jsonl")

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
        evidence: dict,
    ) -> None:
        if book_id != self.run_id:
            raise ValueError("provider trace targets a different lab run")
        if span_id in {"intent", "retry_intent"}:
            # INVARIANT: The V2 local adapter writes intent before starting each send.
            self.check_request_limit()
            self.request_count += 1
        row = {
            "run_id": self.run_id,
            "call_no": chapter_no,
            "trace_id": trace_id,
            "span_id": span_id,
            "stage": stage,
            "recorded_at": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
        }
        for field, value in {"provider": provider, "model": model}.items():
            if _LABEL.fullmatch(value):
                row[field] = value
        for field in _HASH_FIELDS:
            if isinstance(value := evidence.get(field), str) and _HASH.fullmatch(value):
                row[field] = value
        for field in _COUNT_FIELDS:
            if type(value := evidence.get(field)) is int and value >= 0:
                row[field] = value
        for field in _FLAG_FIELDS:
            if field in evidence and (
                type(evidence[field]) is bool or evidence[field] is None
            ):
                row[field] = evidence[field]
        for field in _LABEL_FIELDS:
            if isinstance(value := evidence.get(field), str) and _LABEL.fullmatch(
                value
            ):
                row[field] = value
        latency = evidence.get("latency_ms")
        if type(latency) in (int, float) and math.isfinite(latency) and latency >= 0:
            row["latency_ms"] = latency
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical_json(row) + "\n")

    def check_request_limit(self, attempts: int = 0) -> None:
        if (
            self.max_requests is not None
            and max(self.request_count, attempts) >= self.max_requests
        ):
            raise LabRequestLimitError(
                f"Lab request limit reached ({self.max_requests})"
            )


class LabTracedPort:
    def __init__(self, port: LLMClient, lab_dir: Path, max_requests: int | None = None):
        if max_requests is not None and (
            type(max_requests) is not int or max_requests < 1
        ):
            raise ValueError("max_requests must be a positive integer")
        self._port = port
        self._sink = _LabTraceSink(lab_dir, max_requests)
        self._call_no = 0

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        self._sink.check_request_limit(self._call_no)
        self._call_no += 1
        # COMPATIBILITY: The V2 book/chapter slots carry a lab run and call ordinal.
        with llm_trace_context(self._sink, self._sink.run_id, self._call_no) as trace:
            return trace.complete(
                self._port,
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            )
