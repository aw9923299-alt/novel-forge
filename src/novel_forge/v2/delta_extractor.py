import json
import logging
import re
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

from .context_assembler import frozen_blueprint_for_ledger
from .llm_port import (
    LLMClient,
    ProviderCompletionError,
    llm_trace_context,
    parse_json_strict,
    text_digest,
)
from .models import (
    TACTICS_WINDOW,
    AuditIssue,
    AuditRepair,
    ChapterArtifact,
    ChapterPlan,
    CharacterPatch,
    ChronicleEntry,
    EntityEventRecord,
    FactionState,
    GenreFacets,
    LedgerPatch,
    PayoffDebt,
    ProgressionEntry,
    PropState,
    SceneDraft,
    StateLedger,
    VolumeBlueprint,
    WorldClock,
)
from .prompts import DEFAULT_PROMPTS, render_prompt
from .storage import StoryStore

_Item = TypeVar("_Item")
_LOGGER = logging.getLogger(__name__)
_SENTENCE_END = re.compile(r"[。！？!?；;\n]+[”’」』]*")


def _merge(
    existing: dict[str, _Item],
    updates: dict[str, _Item],
    new: list[_Item],
    identity: Callable[[_Item], str],
    field: str,
) -> dict[str, _Item]:
    result = existing.copy()
    for key, item in updates.items():
        if key not in existing or identity(item) != key:
            raise ValueError(f"{field}.{key} 必须指向已有且身份一致的账本项。")
        result[key] = item
    for item in new:
        key = identity(item)
        if not key or key in result:
            raise ValueError(f"{field} 包含无效或重复的新标识 {key!r}。")
        result[key] = item
    return result


def compact_hot_ledger(
    ledger: StateLedger,
    active_window: int = 3,
    *,
    volumes: Sequence[VolumeBlueprint] = (),
) -> StateLedger:
    if active_window < 0:
        raise ValueError("active_window 须为非负数。")
    gaps, hooks = ledger.info_gaps.copy(), ledger.open_hooks.copy()
    entries = {
        (entry.volume_no, entry.chapter_range): entry
        for entry in ledger.archived_chronicle
    }
    archived_truths = {
        item for entry in entries.values() for item in entry.resolved_truth_ids
    }
    archived_hooks = {
        item for entry in entries.values() for item in entry.archived_hook_ids
    }
    cutoff = ledger.current_chapter - active_window

    def archive(chapter: int, summary: str, **fields: object) -> None:
        volume = next(
            (
                v.volume_no
                for v in volumes
                if v.chapter_start <= chapter <= v.chapter_end
            ),
            volumes[0].volume_no if volumes else 1,
        )
        group = volume, str(chapter)
        entry = entries.get(group) or ChronicleEntry(
            volume_no=volume, chapter_range=str(chapter), summary=""
        )
        data = entry.model_dump()
        for field, value in fields.items():
            data[field] = (
                {**data[field], **value}
                if isinstance(value, dict)
                else [*data[field], value]
            )
        data["summary"] = f"{entry.summary}；{summary[:65]}".lstrip("；")[:200]
        entries[group] = ChronicleEntry.model_validate(data)

    for collection, closed, id_field, text_field, archived in (
        (gaps, {"resolved"}, "resolved_truth_ids", "fact_truth", archived_truths),
        (
            hooks,
            {"paid_off", "expired"},
            "archived_hook_ids",
            "description",
            archived_hooks,
        ),
    ):
        for key, item in sorted(collection.items()):
            chapter = item.last_changed_chapter
            if chapter is None:
                chapter = item.introduced_chapter
            if item.status not in closed or chapter >= cutoff:
                continue
            del collection[key]
            if key in archived:
                continue
            archive(
                chapter,
                f"{key}（{item.status}）{getattr(item, text_field).strip()}",
                **{id_field: key},
            )

    payoff_bank = ledger.genre_facets.payoff_bank.copy()
    for key, debt in sorted(ledger.genre_facets.payoff_bank.items()):
        if (
            debt.status == "paid_off"
            and debt.paid_chapter is not None
            and debt.paid_chapter <= cutoff
        ):
            del payoff_bank[key]
            archive(
                debt.paid_chapter,
                f"{key}（已兑现）{debt.setup_description.strip()}",
                archived_payoffs={key: debt},
            )
    return ledger.model_copy(
        update={
            "info_gaps": gaps,
            "open_hooks": hooks,
            "archived_chronicle": list(entries.values()),
            "genre_facets": ledger.genre_facets.model_copy(
                update={"payoff_bank": payoff_bank}
            ),
        }
    )


def _apply_props(previous: StateLedger, patch: LedgerPatch) -> dict[str, PropState]:
    props = previous.props.copy()
    seen = set()
    for change in patch.prop_updates:
        if not change.prop_id.strip() or change.prop_id in seen:
            raise ValueError(f"prop_updates 道具 ID 不可为空或重复：{change.prop_id!r}")
        seen.add(change.prop_id)
        existing = props.get(change.prop_id)
        fields = change.model_dump(exclude_none=True, exclude={"transfer_evidence"})
        values = {**(existing.model_dump() if existing else {}), **fields}
        if (
            change.location
            and change.location.strip()
            and not (change.holder_id or "").strip()
        ):
            values["holder_id"] = None
        updated = PropState.model_validate(values)
        if updated != existing:
            props[change.prop_id] = updated.model_copy(
                update={"last_changed_chapter": previous.current_chapter + 1}
            )
    return props


def _apply_genre_facets(
    previous: StateLedger, patch: LedgerPatch, chapter: int
) -> GenreFacets:
    facets = previous.genre_facets.model_copy(deep=True)
    for debt in facets.payoff_bank.values():
        if debt.status in {"planted", "building"}:
            debt.buildup_chapters += 1
    changes = patch.genre_patch
    if changes is None:
        return facets
    if changes.elapsed_days_delta or changes.new_current_date is not None:
        clock = facets.world_clock or WorldClock()
        clock.elapsed_days += changes.elapsed_days_delta
        if changes.new_current_date is not None:
            clock.current_date = changes.new_current_date
        facets.world_clock = clock
    for change in changes.progression_updates:
        entry = facets.progression.get(change.entity_id) or ProgressionEntry(
            entity_id=change.entity_id
        )
        if change.realm_or_rank is not None:
            entry.realm_or_rank = change.realm_or_rank
        if change.abilities_add or change.abilities_remove:
            removed = set(change.abilities_remove)
            entry.abilities_or_cards = list(
                dict.fromkeys(
                    [
                        *(
                            ability
                            for ability in entry.abilities_or_cards
                            if ability not in removed
                        ),
                        *change.abilities_add,
                    ]
                )
            )
        for resource, delta in change.numeric_resource_deltas.items():
            balance = entry.numeric_resources.get(resource, 0)
            if isinstance(balance, int) and isinstance(delta, int):
                total = balance + delta
            else:
                total = float(Decimal(str(balance)) + Decimal(str(delta)))
            if total < 0:
                _LOGGER.warning(
                    "第 %s 章 %s 的数值资源 %s 低于零，钳位到 0。",
                    chapter,
                    change.entity_id,
                    resource,
                )
                total = 0
            entry.numeric_resources[resource] = total
        facets.progression[change.entity_id] = ProgressionEntry.model_validate(
            entry.model_dump()
        )
    for change in changes.faction_updates:
        existing = facets.factions.get(change.faction_id)
        facets.factions[change.faction_id] = FactionState.model_validate(
            {
                **(existing.model_dump() if existing else {}),
                **change.model_dump(exclude_none=True),
                "last_seen_chapter": chapter,
            }
        )
    archived = {
        key for entry in previous.archived_chronicle for key in entry.archived_payoffs
    }
    for change in changes.payoff_updates:
        if change.debt_id in archived:
            continue
        debt = facets.payoff_bank.get(change.debt_id)
        if debt is None:
            debt = PayoffDebt.model_validate(
                {
                    **change.model_dump(exclude_none=True),
                    "introduced_chapter": chapter,
                }
            )
        elif debt.status in {"paid_off", "expired"}:
            continue
        else:
            debt = debt.model_copy(update=change.model_dump(exclude_none=True))
        if debt.status == "paid_off":
            debt.paid_chapter = chapter
        facets.payoff_bank[debt.debt_id] = debt
    return facets


def _entity_excerpt(prose: str, name: str) -> str:
    index = prose.find(name) if name else -1
    if index < 0:
        return ""
    start = 0
    for boundary in _SENTENCE_END.finditer(prose):
        if boundary.end() > index:
            end = boundary.end()
            break
        start = boundary.end()
    else:
        end = len(prose)
    if end - start > 300:
        start = max(start, min(index - 80, end - 300))
        start = max(start, index + min(len(name), 300) - 300)
    return prose[start : min(end, start + 300)].strip()


def build_entity_events_for_chapter(
    chapter_no: int,
    plan: ChapterPlan,
    patch: LedgerPatch,
    ledger_after: StateLedger,
    final_prose: str,
) -> list[EntityEventRecord]:
    cast = {char_id for scene in plan.scenes for char_id in scene.cast_ids}
    characters = (
        cast
        | patch.character_updates.keys()
        | {char.char_id for char in patch.new_characters}
    )
    changes = patch.genre_patch
    deltas: dict[str, list[str]] = {}
    for delta in patch.committed_deltas:
        deltas.setdefault(delta.target_id, []).append(f"{delta.before} → {delta.after}")
    events = []
    if changes is not None:
        characters.update(item.entity_id for item in changes.progression_updates)
    for key in sorted((characters | deltas.keys()) & ledger_after.characters.keys()):
        char = ledger_after.characters[key]
        snapshot = char.model_dump(mode="json")
        if progression := ledger_after.genre_facets.progression.get(key):
            snapshot["progression"] = progression.model_dump(mode="json")
        notes = [
            f"退场状态：{char.status}，地点：{char.location}，目标：{char.current_goal}",
            *deltas.get(key, []),
        ]
        events.append(
            EntityEventRecord(
                entity_type="character",
                entity_id=key,
                entity_name=char.name,
                chapter_no=chapter_no,
                summary="；".join(notes)[:120],
                state_snapshot=snapshot,
                prose_excerpt=_entity_excerpt(final_prose, char.name),
            )
        )
    for change in patch.prop_updates:
        prop = ledger_after.props[change.prop_id]
        if prop.last_changed_chapter == chapter_no:
            summary = f"归属：{prop.holder_id or prop.location}，状况：{prop.condition}；{change.transfer_evidence}"
            events.append(
                EntityEventRecord(
                    entity_type="prop",
                    entity_id=prop.prop_id,
                    entity_name=prop.name,
                    chapter_no=chapter_no,
                    summary=summary[:120],
                    state_snapshot=prop.model_dump(mode="json"),
                    prose_excerpt=_entity_excerpt(final_prose, prop.name),
                )
            )
    for key in sorted(
        {item.faction_id for item in changes.faction_updates} if changes else set()
    ):
        faction = ledger_after.genre_facets.factions[key]
        summary = f"立场：{faction.stance_to_protagonist}，区域：{faction.region}；{faction.power_summary}"
        events.append(
            EntityEventRecord(
                entity_type="faction",
                entity_id=key,
                entity_name=faction.name,
                chapter_no=chapter_no,
                summary=summary[:120],
                state_snapshot=faction.model_dump(mode="json"),
                prose_excerpt=_entity_excerpt(final_prose, faction.name),
            )
        )
    return events


def apply_ledger_patch(
    previous: StateLedger,
    patch: LedgerPatch,
    *,
    volumes: Sequence[VolumeBlueprint] = (),
    chapter_cast: set[str] | None = None,
) -> StateLedger:
    chapter = previous.current_chapter + 1
    updates = {}
    for key, change in patch.character_updates.items():
        if isinstance(change, CharacterPatch):
            if key not in previous.characters:
                raise ValueError(f"characters.{key} 必须指向已有账本项。")
            original = previous.characters[key]
            fields = change.model_dump(
                exclude_none=True,
                exclude={"resources_add", "resources_remove", "relationships_upsert"},
            )
            if change.resources_add or change.resources_remove:
                removed = set(change.resources_remove)
                fields["resources"] = list(
                    dict.fromkeys(
                        [
                            *(
                                resource
                                for resource in original.resources
                                if resource not in removed
                            ),
                            *change.resources_add,
                        ]
                    )
                )
            if change.relationships_upsert:
                fields["relationships"] = (
                    original.relationships | change.relationships_upsert
                )
            change = original.model_copy(update=fields)
        updates[key] = change
    characters = _merge(
        previous.characters,
        updates,
        patch.new_characters,
        lambda item: item.char_id,
        "characters",
    )
    info_gaps = _merge(
        previous.info_gaps,
        patch.info_gap_updates,
        patch.new_info_gaps,
        lambda item: item.gap_id,
        "info_gaps",
    )
    hooks = _merge(
        previous.open_hooks,
        patch.hook_updates,
        patch.new_hooks,
        lambda item: item.hook_id,
        "open_hooks",
    )
    for collection, old in (
        (info_gaps, previous.info_gaps),
        (hooks, previous.open_hooks),
    ):
        for key, item in collection.items():
            prior = old.get(key)
            if prior is not None and item.model_dump(
                exclude={"last_changed_chapter"}
            ) == prior.model_dump(exclude={"last_changed_chapter"}):
                collection[key] = prior
            else:
                changed = (
                    None
                    if prior is None and item.introduced_chapter == chapter
                    else chapter
                )
                collection[key] = item.model_copy(
                    update={"last_changed_chapter": changed}
                )
    props = _apply_props(previous, patch)
    prop_aliases = {
        alias
        for prop in (*props.values(), *previous.props.values())
        for alias in (prop.prop_id, prop.name)
    }
    for key, character in characters.items():
        fields = {}
        if chapter_cast is not None:
            if key in chapter_cast:
                fields["last_seen_chapter"] = chapter
            elif key in previous.characters:
                fields["last_seen_chapter"] = previous.characters[key].last_seen_chapter
        if prop_aliases.intersection(character.resources):
            fields["resources"] = [
                resource
                for resource in character.resources
                if resource not in prop_aliases
            ]
        if fields:
            characters[key] = character.model_copy(update=fields)
    for delta in patch.committed_deltas:
        if delta.before.strip() == delta.after.strip():
            raise ValueError(f"committed_deltas 中 {delta.target_id!r} 没有实质变化。")
    tactics_history = {
        number: labels
        for number, labels in previous.tactics_history.items()
        if chapter - TACTICS_WINDOW < number < chapter
    }
    if chapter > 1 and not previous.tactics_history and previous.recent_tactics:
        tactics_history[chapter - 1] = previous.recent_tactics
    tactics_history[chapter] = list(
        dict.fromkeys(tag.strip() for tag in patch.chapter_tactics if tag.strip())
    )
    ledger = previous.model_copy(
        update={
            "current_chapter": chapter,
            "characters": characters,
            "info_gaps": info_gaps,
            "open_hooks": hooks,
            "recent_conflict_tags": patch.chapter_conflict_tags,
            "props": props,
            "genre_facets": _apply_genre_facets(previous, patch, chapter),
            "recent_tactics": list(
                dict.fromkeys(
                    tag
                    for number in sorted(tactics_history)
                    for tag in tactics_history[number]
                )
            ),
            "tactics_history": tactics_history,
        },
    ).model_copy(deep=True)
    return compact_hot_ledger(ledger, volumes=volumes)


class StateDeltaExtractor:
    def __init__(
        self, store: StoryStore, llm: LLMClient, prompts_dir: Path = DEFAULT_PROMPTS
    ) -> None:
        self._store = store
        self._llm = llm
        self._prompts_dir = prompts_dir

    def extract_and_commit(
        self,
        book_id: str,
        plan: ChapterPlan,
        final_prose: str,
        *,
        raw_prose: str | None = None,
        audit_issues: Sequence[AuditIssue] = (),
        auto_repair: AuditRepair | None = None,
        expected_drafts: Sequence[SceneDraft] | None = None,
        expected_ledger: StateLedger | None = None,
    ) -> StateLedger:
        chapter_no = plan.chapter_no
        previous = self._store.get_ledger(book_id)
        if previous is None or previous.current_chapter != chapter_no - 1:
            raise ValueError(
                f"第 {chapter_no} 章入账需要第 {chapter_no - 1} 章是当前账本前沿。"
            )
        if expected_ledger is not None and previous != expected_ledger:
            raise ValueError("终稿核查使用的账本在提取前发生变化。")
        if not final_prose.strip():
            raise ValueError("不可从空白正文提取状态变化。")
        patch_schema = LedgerPatch.model_json_schema()
        patch_schema["properties"]["character_updates"]["additionalProperties"] = {
            "$ref": "#/$defs/CharacterPatch"
        }
        schema = json.dumps(patch_schema, ensure_ascii=False)
        system, user = render_prompt(
            self._prompts_dir,
            "extractor",
            chapter_no=chapter_no,
            prose=final_prose,
            ledger=previous.model_dump_json(
                exclude={
                    "blueprint_sha256",
                    "pacing_history",
                    "archived_chronicle",
                    "tactics_history",
                }
            ),
            schema=schema,
        )
        stage = "delta_extraction"
        blueprint = frozen_blueprint_for_ledger(self._store, previous)
        cast = {char_id for scene in plan.scenes for char_id in scene.cast_ids}
        retry = "\n上次输出过长被截断，仅返回最关键的 3 条变更，每项 ≤ 20 字。"
        retry += "保留这些变更的必要原子更新，使用空集合省略其余内容，输出完整 JSON。"
        for attempt in range(1, 4):
            with llm_trace_context(
                self._store,
                book_id,
                chapter_no,
                metadata={
                    "attempt": attempt,
                    "output_schema": "LedgerPatch",
                    "schema_sha256": text_digest(schema),
                    "ledger_chapter": previous.current_chapter,
                    "final_prose_sha256": text_digest(final_prose),
                },
            ) as trace:
                try:
                    result = trace.complete(
                        self._llm,
                        system + (retry if attempt > 1 else ""),
                        user,
                        temperature=0.2,
                        json_mode=True,
                        stage=stage,
                    )
                    patch = parse_json_strict(result.text, LedgerPatch)
                except (ProviderCompletionError, json.JSONDecodeError) as error:
                    incomplete = isinstance(error, json.JSONDecodeError) or (
                        error.outcome == "incomplete_output" and error.retriable
                    )
                    trace.record_gate(
                        stage,
                        {
                            "status": "rejected",
                            "reason": "incomplete_output"
                            if incomplete
                            else error.outcome,
                        },
                    )
                    if incomplete and attempt < 3:
                        continue
                    raise
                except (ValueError, RecursionError):
                    trace.record_gate(
                        stage, {"status": "rejected", "reason": "invalid_ledger_patch"}
                    )
                    raise
                try:
                    ledger = apply_ledger_patch(
                        previous,
                        patch,
                        volumes=blueprint.volumes if blueprint else (),
                        chapter_cast=cast,
                    )
                except ValueError:
                    trace.record_gate(
                        stage, {"status": "rejected", "reason": "invalid_ledger_patch"}
                    )
                    raise
                artifact = ChapterArtifact(
                    status="committed",
                    raw_prose=raw_prose,
                    polished_prose=final_prose,
                    audit_issues=list(audit_issues),
                    auto_repair=auto_repair,
                    committed_deltas=patch.committed_deltas,
                )
                self._store.commit_chapter(
                    previous,
                    ledger,
                    artifact,
                    expected_drafts=expected_drafts,
                    entity_events=build_entity_events_for_chapter(
                        chapter_no, plan, patch, ledger, final_prose
                    ),
                )
                trace.record_gate(
                    stage,
                    {"status": "passed", "snapshot_chapter": ledger.current_chapter},
                )
                return ledger
        raise AssertionError("Extraction attempts were exhausted without a result")


DeltaExtractor = StateDeltaExtractor
