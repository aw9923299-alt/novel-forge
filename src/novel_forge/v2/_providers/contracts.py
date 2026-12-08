"""COMPATIBILITY: The V2 adapter can consume externally admitted request and receipt shapes."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


class ProviderControlLevel(StrEnum):
    V2_CONTROLLED = "V2_CONTROLLED"
    FIXTURE_CONTROLLED = "FIXTURE_CONTROLLED"
    LEGACY_UNCONTROLLED = "LEGACY_UNCONTROLLED"


@dataclass(frozen=True, slots=True)
class ProviderInvocationRequest:
    provider: str
    model: str
    capability: str
    stage: str
    stable_idempotency_key: str
    request_payload: dict[str, Any]
    request_hash: str
    timeout_seconds: int
    trace_id: str
    correlation_id: str
    operation_id: str
    external_effect_id: str
    budget_reservation_id: str = ""
    provider_admission: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        required = (
            self.provider,
            self.capability,
            self.stage,
            self.stable_idempotency_key,
            self.request_hash,
            self.trace_id,
            self.correlation_id,
            self.operation_id,
            self.external_effect_id,
        )
        if not all(required) or self.timeout_seconds <= 0:
            raise ValueError("provider invocation request is incomplete")
        if self.provider_admission is not None and not isinstance(
            self.provider_admission, dict
        ):
            raise ValueError("provider admission receipt must be an object")


@dataclass(frozen=True, slots=True)
class ProviderInvocationHandle:
    provider_request_id: str
    provider_correlation_id: str
    accepted_at: str
    completion_mode: str
    query_supported: bool
    cancel_supported: bool
    callback_supported: bool
    idempotency_supported: bool


@dataclass(frozen=True, slots=True)
class ProviderInvocationResult:
    outcome: str
    handle: ProviderInvocationHandle | None
    evidence: dict[str, Any]
    request_sent: bool

    def __post_init__(self) -> None:
        if self.outcome not in {
            "success",
            "retryable_failure",
            "final_failure",
            "unknown",
            "not_found",
            "ambiguous",
            "cancelled",
            "already_completed",
        }:
            raise ValueError("provider invocation outcome is invalid")
        if (
            self.request_sent
            and self.handle is None
            and not (
                self.outcome
                in {"unknown", "ambiguous", "retryable_failure", "final_failure"}
                and self.evidence.get("submission_state")
                in {"UNKNOWN", "REJECTED_BEFORE_EXECUTION"}
            )
        ):
            raise ValueError(
                "a sent provider request requires a provider request handle"
            )
        if self.handle is not None and not self.handle.provider_request_id:
            raise ValueError("provider request ID is required after submission")


class ProviderCapability(Protocol):
    @property
    def control_level(self) -> ProviderControlLevel: ...


class ProviderAdapterV2(Protocol):
    provider: str
    capability_profile: ProviderCapability

    def invoke(
        self, request: ProviderInvocationRequest
    ) -> ProviderInvocationResult: ...
