"""INVARIANT: Lab assets validate independently of authoring contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ._io import digest

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[int, Field(gt=0)]
Nonnegative = Annotated[int, Field(ge=0)]
Ratio = Annotated[float, Field(ge=0, le=1)]
SourceFormat = Literal["txt", "epub", "jsonl"]
PayoffTier = Literal["none", "micro_win", "mid_climax", "grand_payoff"]


class LabContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


def char_count(text: str) -> int:
    return sum(not char.isspace() for char in text)


def han_count(text: str) -> int:
    return sum(
        0x3400 <= ord(char) <= 0x4DBF
        or 0x4E00 <= ord(char) <= 0x9FFF
        or 0xF900 <= ord(char) <= 0xFAFF
        or 0x20000 <= ord(char) <= 0x323AF
        for char in text
    )


class NormalizedChapter(LabContract):
    work_id: Text
    volume_title: str = ""
    chapter_index: Positive
    title: Text
    body_text: Text
    char_count: Positive
    source_format: SourceFormat
    content_sha256: SHA256

    @model_validator(mode="after")
    def _check_body(self):
        if self.char_count != char_count(
            self.body_text
        ) or self.content_sha256 != digest(self.body_text):
            raise ValueError("chapter count or content hash does not match")
        return self

    @property
    def han_chars(self) -> int:
        return han_count(self.body_text)


class CleanlinessReport(LabContract):
    passed: bool
    ngram_size: Positive
    max_ngram_overlap: Nonnegative
    leaked_spans: list[Text] = Field(default_factory=list, max_length=10)
    leaked_proper_nouns: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_result(self):
        if self.passed and (
            self.leaked_spans
            or self.leaked_proper_nouns
            or self.max_ngram_overlap >= self.ngram_size
        ):
            raise ValueError("a passed report cannot contain collisions")
        return self


class DomainMechanismNode(LabContract):
    node_id: Text
    domain: Text
    title: Text
    invariant: Text
    bottleneck: Text
    naive_failure: Text
    expert_leverage: Text
    jargon_terms: list[Text] = Field(max_length=5)
    anti_infodump_note: Text
    tags: list[Text] = Field(default_factory=list)


class DomainMechanismGraph(LabContract):
    graph_id: Text
    domain: Text
    source_title: Text
    source_sha256: SHA256
    nodes: list[DomainMechanismNode] = Field(min_length=1)
    cleanliness_report: CleanlinessReport
    created_at: Text

    @model_validator(mode="after")
    def _check_nodes(self):
        if any(node.domain != self.domain for node in self.nodes):
            raise ValueError("node domain differs from graph")
        if len({node.node_id for node in self.nodes}) != len(self.nodes):
            raise ValueError("duplicate node ID")
        return self


class PacingBeatSample(LabContract):
    chapter_index: Positive
    chapter_mode: Text
    suppression_level: Nonnegative
    antagonist_pressure: Nonnegative
    payoff_tier: PayoffTier
    hook_type: Text
    summary_abstract: Text


class PacingTemplate(LabContract):
    template_id: Text
    genre_tags: list[Text]
    chapter_window: Positive
    beats: list[PacingBeatSample] = Field(min_length=1)
    golden_three_conflict_density: Ratio
    suppression_to_payoff_ratio: Annotated[float, Field(ge=0)]
    climax_settlement_pattern: Text
    map_switch_signals: list[Text] = Field(default_factory=list)


class DeidentifiedSceneSkeleton(LabContract):
    scene_no: Positive
    abstract_goal: Text
    abstract_obstacle: Text
    abstract_turn: Text
    blocking_pattern: Text
    emotion_shift: Text
    craft_ids: list[Text] = Field(default_factory=list)
    candidate_new_crafts: list[Text] = Field(default_factory=list)


class ChapterDistillation(LabContract):
    chapter_index: Positive
    pacing_beat: PacingBeatSample
    scenes: list[DeidentifiedSceneSkeleton] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_sequence(self):
        if self.pacing_beat.chapter_index != self.chapter_index:
            raise ValueError("pacing beat chapter differs from chapter")
        if [scene.scene_no for scene in self.scenes] != list(
            range(1, len(self.scenes) + 1)
        ):
            raise ValueError("scene numbers must be consecutive from 1")
        return self


class StyleMetricsProfile(LabContract):
    chapter_count: Nonnegative
    total_han_chars: Nonnegative
    avg_sentence_len: Annotated[float, Field(ge=0)]
    short_sentence_ratio: Ratio
    dialogue_ratio: Ratio
    paragraph_avg_chars: Annotated[float, Field(ge=0)]


class NovelDistillationBundle(LabContract):
    bundle_id: Text
    genre_tags: list[Text]
    source_sha256: SHA256
    pacing_template: PacingTemplate
    chapters: list[ChapterDistillation] = Field(min_length=1)
    style_profile: StyleMetricsProfile
    craft_frequency: dict[Text, Positive]
    cleanliness_report: CleanlinessReport
    created_at: Text
