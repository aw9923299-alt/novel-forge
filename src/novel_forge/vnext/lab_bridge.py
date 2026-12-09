"""SECURITY: The compiler receives only Plane A's verified micro-asset projections."""

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from novel_forge.lab.bridge import query_domain_mechanisms, query_pacing_templates
from novel_forge.lab.models import DomainMechanismNode, PacingTemplate

from .models import canonical_sha256


def _fingerprint(
    mechanisms: Sequence[DomainMechanismNode], templates: Sequence[PacingTemplate]
) -> str:
    return canonical_sha256(
        {
            "mechanisms": [item.model_dump(mode="json") for item in mechanisms],
            "templates": [item.model_dump(mode="json") for item in templates],
        }
    )


class LabAdvisoryContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lab_dir: str
    domain: str | None = None
    genre_tags: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    domain_mechanisms: list[DomainMechanismNode] = Field(
        default_factory=list, max_length=3
    )
    pacing_templates: list[PacingTemplate] = Field(default_factory=list, max_length=2)
    advisory_sha256: str

    @model_validator(mode="after")
    def _check_selection(self):
        if self.advisory_sha256 != _fingerprint(
            self.domain_mechanisms, self.pacing_templates
        ):
            raise ValueError(
                "Lab advisory fingerprint differs from its selected assets"
            )
        return self

    def audit_summary(self) -> dict:
        return {
            "advisory_sha256": self.advisory_sha256,
            "mechanism_ids": [item.node_id for item in self.domain_mechanisms],
            "template_ids": [item.template_id for item in self.pacing_templates],
            "domain": self.domain,
            "genre_tags": list(self.genre_tags),
        }


def load_lab_advisory(
    lab_dir: Path | None,
    domain: str | None = None,
    genre: str | None = None,
    tags: Sequence[str] | None = None,
    max_mechanisms: int = 3,
    max_templates: int = 2,
) -> LabAdvisoryContext | None:
    if lab_dir is None or not lab_dir.is_dir():
        return None
    # SECURITY: These read-only queries validate the source asset and its passed report.
    mechanisms = query_domain_mechanisms(
        lab_dir, domain=domain, tags=tags, limit=min(max_mechanisms, 3)
    )
    templates = query_pacing_templates(
        lab_dir, genre_tag=genre, limit=min(max_templates, 2)
    )
    if not (mechanisms or templates):
        return None
    return LabAdvisoryContext(
        lab_dir=str(lab_dir),
        domain=domain,
        tags=list(tags or ()),
        genre_tags=[genre]
        if genre
        else list(
            dict.fromkeys(tag for template in templates for tag in template.genre_tags)
        ),
        domain_mechanisms=mechanisms,
        pacing_templates=templates,
        advisory_sha256=_fingerprint(mechanisms, templates),
    )


def _short(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


def _prompt_json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_pass0_advisory(ctx: LabAdvisoryContext) -> str:
    return (
        "以下去污资料仅作规划参考。分支用黄金三章强冲突节奏与终局当场结算；选型理由纳入节奏契合度。\n"
        + _prompt_json(
            {
                "pacing": [
                    {
                        "golden_three_conflict_density": template.golden_three_conflict_density,
                        "suppression_to_payoff_ratio": template.suppression_to_payoff_ratio,
                        "climax_settlement_pattern": _short(
                            template.climax_settlement_pattern, 100
                        ),
                        "beats": [
                            [
                                beat.chapter_index,
                                _short(beat.chapter_mode, 24),
                                beat.suppression_level,
                                beat.antagonist_pressure,
                                beat.payoff_tier,
                            ]
                            for beat in (template.beats[:8] + template.beats[8:][-4:])
                        ],
                    }
                    for template in ctx.pacing_templates
                ],
                "mechanisms": [
                    {
                        "title": _short(node.title, 48),
                        "bottleneck": _short(node.bottleneck, 100),
                    }
                    for node in ctx.domain_mechanisms
                ],
            }
        )
    )


def render_pass1_advisory(ctx: LabAdvisoryContext) -> str:
    return (
        "仅作因果冲突与智斗设计参考。用真实瓶颈构造障碍，用内行破局构造转折；严禁抄写或掉书袋。\n"
        + _prompt_json(
            {
                "mechanisms": [
                    {
                        "title": _short(node.title, 48),
                        "invariant": _short(node.invariant, 100),
                        "bottleneck": _short(node.bottleneck, 120),
                        "naive_failure": _short(node.naive_failure, 120),
                        "expert_leverage": _short(node.expert_leverage, 140),
                        "jargon_terms": [
                            _short(term, 20) for term in node.jargon_terms
                        ],
                        "anti_infodump_note": _short(node.anti_infodump_note, 100),
                    }
                    for node in ctx.domain_mechanisms
                ],
            }
        )
    )
