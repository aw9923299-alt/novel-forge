"""CONSTRAINT: Novel raw text is used only to produce checked abstract assets."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from ._distillation import created_at, distill_clean, require_clean, source_digest
from ._io import DEFAULT_PROMPTS, asset_path, canonical_json, digest, write_asset
from .catalog import CraftCatalog
from .deidentify import AntiPlagiarismGate, compute_style_metrics
from .models import (
    ChapterDistillation,
    DeidentifiedSceneSkeleton,
    LabContract,
    NormalizedChapter,
    NovelDistillationBundle,
    PacingBeatSample,
    PacingTemplate,
)

if TYPE_CHECKING:
    from novel_forge.v2.llm_port import LLMClient


class _NovelOutput(LabContract):
    pacing_beat: PacingBeatSample
    scenes: list[DeidentifiedSceneSkeleton] = Field(min_length=1)


def _template(
    identity: str, genre: list[str], chapters: list[ChapterDistillation]
) -> PacingTemplate:
    beats = [chapter.pacing_beat for chapter in chapters]
    opening = beats[:3]
    # WHY: Density measures opening chapters with pressure; an unpaid debt remains countable.
    density = sum(
        bool(beat.antagonist_pressure or beat.suppression_level) for beat in opening
    ) / len(opening)
    suppressed = sum(beat.suppression_level > 0 for beat in beats)
    paid = [beat for beat in beats if beat.payoff_tier != "none"]
    climax = next(
        (
            beat
            for beat in reversed(paid)
            if beat.chapter_mode in {"volume_climax", "finale"}
        ),
        paid[-1] if paid else None,
    )
    pattern = (
        f"第 {climax.chapter_index} 章以 {climax.payoff_tier} 兑现，余韵为 {climax.hook_type}。"
        if climax
        else "观察窗内未结算。"
    )
    return PacingTemplate(
        template_id=identity,
        genre_tags=genre,
        chapter_window=len(beats),
        beats=beats,
        golden_three_conflict_density=density,
        suppression_to_payoff_ratio=suppressed / max(1, len(paid)),
        climax_settlement_pattern=pattern,
        map_switch_signals=list(
            dict.fromkeys(
                beat.hook_type
                for beat in beats
                if any(
                    word in beat.hook_type.lower()
                    for word in ("转场", "换图", "区域切换", "map_switch")
                )
            )
        ),
    )


class NovelDistiller:
    def __init__(
        self,
        llm_port: "LLMClient",
        catalog: CraftCatalog | None = None,
        prompts_dir: Path | None = None,
        gate: AntiPlagiarismGate | None = None,
    ):
        self.llm_port = llm_port
        self.catalog = catalog if catalog is not None else CraftCatalog()
        self.prompts_dir = (
            Path(prompts_dir) if prompts_dir is not None else DEFAULT_PROMPTS
        )
        self.gate = gate if gate is not None else AntiPlagiarismGate()

    def distill(
        self,
        chapters: Sequence[NormalizedChapter],
        genre_tags: Sequence[str],
        lab_dir: Path,
        forbidden_names: Sequence[str] = (),
        max_rewrites: int = 1,
    ) -> NovelDistillationBundle:
        source_sha256 = source_digest(chapters)
        genre = list(dict.fromkeys(tag.strip() for tag in genre_tags if tag.strip()))
        require_clean(self.gate, genre, chapters, forbidden_names)
        legal = self.catalog.all_ids()
        catalog = self.catalog.render_compact_index()
        results = []
        for chapter in chapters:

            def normalize(output: _NovelOutput) -> _NovelOutput:
                return _normalize_chapter(output, chapter.chapter_index, legal)

            output = distill_clean(
                self.llm_port,
                self.prompts_dir,
                "distill_novel",
                _NovelOutput,
                {
                    "chapter_index": str(chapter.chapter_index),
                    "catalog": catalog,
                    "title": chapter.title,
                    "body": chapter.body_text,
                },
                chapters,
                self.gate,
                forbidden_names,
                max_rewrites,
                normalize,
            )
            results.append(
                ChapterDistillation(
                    chapter_index=chapter.chapter_index,
                    pacing_beat=output.pacing_beat,
                    scenes=output.scenes,
                )
            )
        chapter_data = [chapter.model_dump(mode="json") for chapter in results]
        suffix = digest(canonical_json([source_sha256, genre, chapter_data]))[:24]
        pacing = _template(f"pacing-{suffix}", genre, results)
        frequency = Counter(
            mechanism
            for chapter in results
            for scene in chapter.scenes
            for mechanism in scene.craft_ids
        )
        report = require_clean(
            self.gate,
            {"pacing_template": pacing, "chapters": results},
            chapters,
            forbidden_names,
        )
        bundle = NovelDistillationBundle(
            bundle_id=f"novel-{suffix}",
            genre_tags=genre,
            source_sha256=source_sha256,
            pacing_template=pacing,
            chapters=results,
            style_profile=compute_style_metrics(chapters),
            craft_frequency=dict(sorted(frequency.items())),
            cleanliness_report=report,
            created_at=created_at(),
        )
        write_asset(
            asset_path(Path(lab_dir), "novels", f"{bundle.bundle_id}.json"), bundle
        )
        return bundle


def _normalize_chapter(
    output: _NovelOutput, chapter_index: int, legal: set[str]
) -> _NovelOutput:
    if output.pacing_beat.chapter_index != chapter_index or [
        scene.scene_no for scene in output.scenes
    ] != list(range(1, len(output.scenes) + 1)):
        raise ValueError("reply has the wrong chapter index or scene sequence")
    scenes = []
    for scene in output.scenes:
        labels = dict.fromkeys([*scene.craft_ids, *scene.candidate_new_crafts])
        scenes.append(
            scene.model_copy(
                update={
                    "craft_ids": [value for value in labels if value in legal],
                    "candidate_new_crafts": [
                        value for value in labels if value not in legal
                    ],
                }
            )
        )
    return output.model_copy(update={"scenes": scenes})
