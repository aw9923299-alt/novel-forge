"""Verified volume boundary shared by compilation, replay and rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from re import fullmatch

from novel_forge.v2.blueprint import blueprint_digest, merge_volume_arc_freezes
from novel_forge.v2.models import BookBlueprint
from novel_forge.v2.storage import StoryStore

from .blueprint_bridge import (
    bootstrap_director_from_blueprint,
    bootstrap_world_from_blueprint,
)
from .checkpoints import chapter_ir_digest, final_text_hash
from .lowering import world_state_to_v2_ledger
from .models import DirectorState, WorldState, canonical_sha256

if TYPE_CHECKING:
    from .storage import VNextStore


@dataclass(frozen=True)
class VolumeContext:
    book_id: str
    volume_no: int
    global_chapter_start: int
    global_chapter_end: int
    _world_json: str
    _director_json: str
    _blueprint_json: str
    effective_blueprint_digest: str
    parent_volume_commit_digest: str
    entity_index_watermark: int
    frozen_blueprint_digest: str | None

    @property
    def base_world(self) -> WorldState:
        return WorldState.model_validate_json(self._world_json)

    @property
    def director_state(self) -> DirectorState:
        return DirectorState.model_validate_json(self._director_json)

    @property
    def effective_blueprint(self) -> BookBlueprint:
        return BookBlueprint.model_validate_json(self._blueprint_json)


def terminal_volume_digest(manifest, legacy_world_hash, legacy_text_hash):
    if manifest:
        return canonical_sha256(manifest)
    if legacy_world_hash and legacy_text_hash:
        return canonical_sha256(
            {"world": legacy_world_hash, "legacy_text": legacy_text_hash}
        )
    return None


def has_frozen_evidence(roadmap, number, receipt):
    manifest = roadmap.get("commit_manifest", {}).get(str(number))
    if manifest is not None:
        return bool(
            receipt
            and receipt.status == "COMPLETED"
            and receipt.input_digest == manifest.get("input_digest")
            and receipt.output_digest == manifest.get("final_text_hash")
            and receipt.payload_refs_json.get("manifest_digest")
            == canonical_sha256(manifest)
        )
    legacy = roadmap.get("rendered_chapters", {}).get(str(number))
    return isinstance(legacy, str) and fullmatch(r"[a-f0-9]{64}", legacy) is not None


def _prior_commit(book, prior, report, vnext_store, v2_store):
    end = prior.chapter_end
    artifact = v2_store.get_chapter_artifact(book, end)
    if (
        artifact is None
        or artifact.status != "committed"
        or not (artifact.polished_prose or "").strip()
    ):
        raise ValueError("preceding volume lacks its final committed prose")
    manifest = prior.roadmap.get("commit_manifest", {}).get(str(end))
    text = artifact.polished_prose
    if manifest:
        receipt = vnext_store.get_checkpoint(
            book, prior.volume_no, "pass4_commit", str(end)
        )
        if (
            manifest.get("final_text_hash") != final_text_hash(text)
            or manifest.get("chapter_ir_digest")
            != chapter_ir_digest(prior.chapters[-1])
            or receipt is None
            or receipt.status != "COMPLETED"
            or receipt.payload_refs_json.get("manifest_digest")
            != canonical_sha256(manifest)
            or receipt.input_digest != manifest.get("input_digest")
            or receipt.output_digest != manifest.get("final_text_hash")
        ):
            raise ValueError(
                "preceding volume final manifest differs from its committed chapter"
            )
    recorded_text = prior.roadmap.get("rendered_chapters", {}).get(str(end))
    if recorded_text != canonical_sha256(text):
        raise ValueError(
            "preceding volume final prose does not match its compiled record"
        )
    return terminal_volume_digest(
        manifest, report.chapter_snapshots_meta[end].world_sha256, recorded_text
    )


def _index_watermark(book, volume_no, store):
    watermark = 0
    for number in range(1, volume_no):
        ast = store.get_volume_ast(book, number)
        if ast is None:
            break
        manifests = ast.roadmap.get("commit_manifest", {})
        receipts = {
            r.unit_id: r for r in store.list_checkpoints(book, number, "pass4_commit")
        }
        for chapter in ast.chapters:
            n = chapter.chapter_no
            receipt = receipts.get(str(n))
            manifest = manifests.get(str(n))
            if (
                n != watermark + 1
                or not manifest
                or not receipt
                or receipt.status != "COMPLETED"
                or receipt.input_digest != manifest.get("input_digest")
                or receipt.output_digest != manifest.get("final_text_hash")
            ):
                return watermark
            watermark = n
    return watermark


def build_volume_context(
    book_id: str,
    volume_no: int,
    vnext_store: VNextStore,
    v2_store: StoryStore,
    book_blueprint: BookBlueprint,
) -> VolumeContext:
    if book_blueprint.book_id != book_id:
        raise ValueError("volume context blueprint belongs to a different book")
    frozen = v2_store.get_latest_frozen_blueprint(book_id)
    if frozen is not None and frozen[0] != book_blueprint:
        raise ValueError("volume context differs from the frozen book blueprint")
    base_digest = (
        frozen[1].blueprint_sha256 if frozen else blueprint_digest(book_blueprint)
    )
    freezes = [
        item
        for item in v2_store.get_volume_arc_freezes(book_id)
        if item.volume_no <= volume_no
    ]
    effective = merge_volume_arc_freezes(
        book_blueprint, freezes, base_digest
    ).model_copy(deep=True)
    volume = next(
        (item for item in effective.volumes if item.volume_no == volume_no), None
    )
    if volume is None:
        raise ValueError(f"frozen blueprint has no volume {volume_no}")
    if volume_no == 1:
        world = bootstrap_world_from_blueprint(effective)
        director = bootstrap_director_from_blueprint(effective, volume_no)
        parent = canonical_sha256(world.model_dump(mode="json"))
        watermark = 0
    else:
        prior = vnext_store.get_volume_ast(book_id, volume_no - 1)
        previous_spec = next(
            (v for v in effective.volumes if v.volume_no == volume_no - 1), None
        )
        if (
            prior is None
            or previous_spec is None
            or prior.chapter_start != previous_spec.chapter_start
            or prior.chapter_end != previous_spec.chapter_end
            or prior.base_world_chapter != previous_spec.chapter_start - 1
            or prior.chapter_end != volume.chapter_start - 1
            or [ch.chapter_no for ch in prior.chapters]
            != list(range(prior.base_world_chapter + 1, volume.chapter_start))
            or not prior.chapters
            or any(
                ch.lifecycle not in {"RENDERED_PROSE", "PUBLISHED_FROZEN"}
                for ch in prior.chapters
            )
        ):
            raise ValueError(
                "render the preceding volume before compiling this chapter range"
            )
        for chapter in prior.chapters:
            if chapter.lifecycle == "PUBLISHED_FROZEN" and not has_frozen_evidence(
                prior.roadmap,
                chapter.chapter_no,
                vnext_store.get_checkpoint(
                    book_id, volume_no - 1, "pass4_commit", str(chapter.chapter_no)
                ),
            ):
                raise ValueError(
                    "preceding frozen chapter lacks committed prose evidence"
                )
        report = vnext_store.get_volume_replay_report(
            book_id, volume_no - 1, prior.ast_revision
        )
        if (
            not report
            or not report.is_clean
            or report.ast_sha256 != prior.replay_input_sha256()
            or report.final_state.as_of_chapter != prior.chapter_end
        ):
            raise ValueError("preceding volume lacks verified replay evidence")
        world = report.final_state.model_copy(deep=True)
        director = DirectorState.model_validate(
            prior.roadmap["director_state"]
        ).model_copy(deep=True)
        if (director.book_id, director.volume_no) != (book_id, volume_no - 1):
            raise ValueError("preceding director belongs to another volume")
        previous_ledger = world_state_to_v2_ledger(
            world,
            director,
            effective,
            blueprint_sha256=frozen[1].blueprint_sha256 if frozen else None,
        )
        if v2_store.get_ledger(book_id, prior.chapter_end) != previous_ledger:
            raise ValueError(
                "preceding committed V2 ledger differs from the exact world projection"
            )
        director.volume_no = volume_no
        director.pending_daemon_moves = []
        parent = _prior_commit(book_id, prior, report, vnext_store, v2_store)
        watermark = _index_watermark(book_id, volume_no, vnext_store)
    if world.as_of_chapter + 1 != volume.chapter_start:
        raise ValueError("volume start does not follow the verified world")
    return VolumeContext(
        book_id,
        volume_no,
        volume.chapter_start,
        volume.chapter_end,
        world.model_dump_json(),
        director.model_dump_json(),
        effective.model_dump_json(),
        canonical_sha256(effective.model_dump(mode="json")),
        parent,
        watermark,
        frozen[1].blueprint_sha256 if frozen else None,
    )
