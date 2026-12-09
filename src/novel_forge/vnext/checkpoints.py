"""Non-authoritative per-unit work receipts and stable artifact identities."""

from hashlib import sha256
import os
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from novel_forge.v2.llm_port import (
    _max_tokens_override,
    _model_override,
    provider_for_stage,
)
from novel_forge.v2.models import AuditIssue, ChapterArtifact

from .models import ChapterIR, Contract, canonical_sha256

Phase = Literal[
    "pass0", "pass1", "pass3_preflight", "pass4_scene", "pass4_audit", "pass4_commit"
]
CheckpointStatus = Literal["IN_PROGRESS", "COMPLETED", "STALE", "FAILED"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, Field(min_length=1)]


class RunCheckpoint(Contract):
    run_key: Name
    book_id: Name
    volume_no: int = Field(gt=0)
    phase: Phase
    unit_id: Name
    input_digest: Digest
    base_commit_digest: Digest
    effective_blueprint_digest: Digest
    stage_version: Name
    payload_refs_json: dict[str, JsonValue] = Field(default_factory=dict)
    bounded_payload_json: dict[str, JsonValue] = Field(default_factory=dict)
    output_digest: Digest | Literal[""] = ""
    status: CheckpointStatus = "IN_PROGRESS"

    @model_validator(mode="after")
    def _completed_has_digest(self):
        if self.status == "COMPLETED" and not self.output_digest:
            raise ValueError("completed checkpoint requires an output digest")
        return self


# The v3.3 schema has five physical phases. Its native audit units are "chapter:round".
_PREFLIGHT_UNIT = "@vnext/preflight/"
_ESCAPED_AUDIT = "@vnext/audit/"


def sql_checkpoint_unit(phase: Phase, unit_id: str) -> tuple[str, str]:
    if phase == "pass3_preflight":
        return "pass4_audit", _PREFLIGHT_UNIT + unit_id
    if phase == "pass4_audit" and unit_id.startswith((_PREFLIGHT_UNIT, _ESCAPED_AUDIT)):
        return phase, _ESCAPED_AUDIT + unit_id
    return phase, unit_id


def checkpoint_from_sql(data: dict) -> RunCheckpoint:
    if data["phase"] == "pass4_audit":
        unit = data["unit_id"]
        if unit.startswith(_PREFLIGHT_UNIT):
            data = dict(
                data,
                phase="pass3_preflight",
                unit_id=unit.removeprefix(_PREFLIGHT_UNIT),
            )
        elif unit.startswith(_ESCAPED_AUDIT):
            data = dict(data, unit_id=unit.removeprefix(_ESCAPED_AUDIT))
    return RunCheckpoint.model_validate(data)


def stage_route(client, stage: str) -> dict[str, JsonValue]:
    provider = provider_for_stage(stage) or getattr(client, "provider", "")
    binder = os.environ.get("NOVEL_FORGE_V2_REQUEST_BINDER", "").strip()
    model = _model_override(stage) or getattr(client, "model", None)
    if not model and provider == "deepseek" and not binder:
        model = "deepseek-flash"
    return {
        "stage": stage,
        "adapter": type(client).__qualname__,
        "binder": binder,
        "provider": provider,
        "model": model,
        "limit": _max_tokens_override(provider, stage),
    }


def chapter_ir_digest(chapter: ChapterIR) -> str:
    return canonical_sha256(chapter.model_dump(mode="json", exclude={"lifecycle"}))


def final_text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _text_evidence(final: str) -> AuditIssue:
    return AuditIssue(
        severity="info",
        category="final_text_hash",
        excerpt=final_text_hash(final),
        suggestion="按 UTF-8 编码对已提交的 polished_prose 原文计算 SHA-256，与本条摘要核对。",
    )


def artifact_has_final_text_hash(artifact: ChapterArtifact | None) -> bool:
    if (
        artifact is None
        or artifact.status != "committed"
        or not artifact.polished_prose
    ):
        return False
    return _text_evidence(artifact.polished_prose) in artifact.audit_issues


def bind_final_text_hash(artifact: ChapterArtifact) -> ChapterArtifact:
    if artifact_has_final_text_hash(artifact):
        return artifact
    if artifact.status != "committed" or not artifact.polished_prose:
        raise ValueError("only committed prose can receive final text evidence")
    return artifact.model_copy(
        update={
            "audit_issues": [
                *artifact.audit_issues,
                _text_evidence(artifact.polished_prose),
            ]
        }
    )
