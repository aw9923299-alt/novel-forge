import json
from uuid import uuid4

import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore, PostgresStoryStore
from novel_forge.vnext import (
    ChapterBeatSpec,
    ChapterIR,
    InMemoryVNextStore,
    PostgresVNextStore,
    SceneIR,
    VolumeAST,
    VolumeCompiler,
    VolumeRoadmap,
)


def stores(backend, request, tmp_path):
    if backend == "memory":
        return InMemoryVNextStore(), InMemoryStoryStore(tmp_path)
    dsn = request.getfixturevalue("postgres_dsn")
    next_store = PostgresVNextStore(dsn)
    story = PostgresStoryStore(dsn, tmp_path, role="test")
    next_store.ensure_schema()
    story.ensure_schema()
    return next_store, story


def chapter(number, events=()):
    return ChapterIR(
        chapter_no=number,
        goal="查盐账",
        title=f"潮线{number}",
        scenes=[
            SceneIR(
                scene_no=i,
                pov_char_id="CHAR-01",
                cast_ids=["CHAR-01"],
                location="盐栈",
                goal="核对铜印",
                physical_blocking="俯身检视盐封",
                key_dialogue_beats=["闭窗。", "数印。"],
                exit_physical_state="铜印留在台上",
                events=list(events) if i == 1 else [],
            )
            for i in range(1, 4)
        ],
    )


def road(volume, start, end):
    return VolumeRoadmap(
        volume_no=volume,
        chapter_start=start,
        chapter_end=end,
        strategy_label="校印",
        chapters=[
            ChapterBeatSpec(
                chapter_no=i,
                working_title=f"潮线{i}",
                chapter_mode="setup",
                core_conflict="核对盐账",
                payoff_tier="micro_win",
                key_turn="发现裂纹",
            )
            for i in range(start, end + 1)
        ],
    )


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_frontier_excludes_drafts_and_superseded_revisions(
    backend, request, tmp_path, make_event
):
    store, _ = stores(backend, request, tmp_path)
    book = f"v33-frontier-{uuid4().hex}"

    def entry(n, event_id, lifecycle):
        return ChapterIR(
            chapter_no=n,
            lifecycle=lifecycle,
            events=[
                make_event(
                    "ADVANCE_CLOCK",
                    {"elapsed_days_delta": 1},
                    chapter=n,
                    event_id=event_id,
                    region="北湾",
                )
            ],
        )

    first = VolumeAST(
        book_id=book,
        volume_no=1,
        chapters=[
            entry(1, "superseded", "RENDERED_PROSE"),
            entry(2, "future", "LOCKED_IR"),
        ],
    )
    store.save_volume_compilation(first)
    second = first.model_copy(
        update={
            "ast_revision": 2,
            "chapters": [
                entry(1, "selected", "RENDERED_PROSE"),
                entry(2, "edited-future", "LOCKED_IR"),
            ],
        }
    )
    store.save_volume_compilation(second)
    assert [
        x.event_id for x in store.query_events_by_entities(book, [], ["北湾"], 9, None)
    ] == ["selected"]

    legacy_book = f"v33-frozen-{uuid4().hex}"
    legacy = VolumeAST(
        book_id=legacy_book,
        volume_no=1,
        chapters=[entry(1, "ghost", "PUBLISHED_FROZEN")],
    )
    store.save_volume_compilation(legacy)
    assert not store.query_events_by_entities(legacy_book, [], ["北湾"], 9, None)


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_resume_replays_verified_chapters_without_dispatch(
    backend, request, tmp_path, tide_blueprint, make_event
):
    store, story = stores(backend, request, tmp_path)
    tide_blueprint.book_id = f"v33-resume-{uuid4().hex}"
    tide_blueprint.volumes[0].chapter_end = 3
    first = FakeLLMClient(
        responses_by_stage={
            "vnext_pass0_branch": [road(1, 1, 3).model_dump_json()],
            "vnext_pass1_chapter_ir": [
                chapter(
                    i,
                    [
                        make_event(
                            "MUTATE_RESOURCE",
                            {"owner_id": "CHAR-01", "resource_key": "salt", "delta": 1},
                            chapter=i,
                        )
                    ],
                ).model_dump_json()
                for i in [1, 2]
            ],
        }
    )
    compiler = VolumeCompiler(store, story, first, tide_blueprint, tmp_path, daemons=[])
    with pytest.raises(RuntimeError, match="No fake response"):
        compiler.compile_volume(1, branches=1, run_pass2=False)
    assert store.get_volume_ast(tide_blueprint.book_id, 1) is None
    assert not store.query_events_by_entities(
        tide_blueprint.book_id, ["CHAR-01"], [], 4, None
    )
    last = FakeLLMClient(
        responses_by_stage={"vnext_pass1_chapter_ir": [chapter(3).model_dump_json()]}
    )
    resumed = VolumeCompiler(
        store, story, last, tide_blueprint, tmp_path, daemons=[]
    ).compile_volume(1, branches=1, run_pass2=False, resume=True)
    assert [row[-1] for row in last.calls] == ["vnext_pass1_chapter_ir"]
    assert resumed.world_state.resources["CHAR-01"]["salt"] == 6.5


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_two_volumes_keep_director_frozen_windows_and_entity_history(
    backend, request, tmp_path, tide_blueprint, make_event, monkeypatch
):
    from novel_forge.v2.blueprint import prepare_blueprint_freeze, volume_arcs_digest
    from novel_forge.v2.entity_memory import COLD_MEMORY_HEADING, recall_entity_memory
    from novel_forge.v2.models import (
        NarrativeArcSegment,
        VolumeArcFreeze,
        ValueConflict,
    )
    from novel_forge.vnext import DaemonProfile, world_state_to_v2_ledger
    from novel_forge.vnext import lock_chapters
    from novel_forge.vnext.volume_context import build_volume_context

    store, story = stores(backend, request, tmp_path)
    book = tide_blueprint.book_id = f"v33-volumes-{uuid4().hex}"
    first = tide_blueprint.volumes[0]
    first.chapter_end = 2
    tide_blueprint.volumes.append(
        first.model_copy(
            update={
                "volume_no": 2,
                "chapter_start": 3,
                "chapter_end": 4,
                "volume_goal": "夺回海图",
            }
        )
    )
    arc = NarrativeArcSegment(
        arc_id="ebb",
        volume_no=2,
        name="卷二独有细弧",
        goal="收割盐税",
        chapter_start=3,
        chapter_end=4,
        emotion_curve=["紧张"],
        arc_cadence="起承",
    )
    tide_blueprint.theme.value_conflicts = [
        ValueConflict(choice="开闸", cost="触法", thematic_tension="守约还是救人")
    ]
    for truth in tide_blueprint.ground_truths:
        truth.reveal_window_start = 4
        truth.reveal_window_end = 4
    tide_blueprint.arcs = [
        arc.model_copy(
            update={
                "arc_id": "tide",
                "name": "卷一查印",
                "volume_no": 1,
                "chapter_start": 1,
                "chapter_end": 2,
            }
        )
    ]
    _, manifest = prepare_blueprint_freeze(
        tide_blueprint, tmp_path, freeze_id="initial"
    )
    story.save_frozen_blueprint(tide_blueprint, manifest)
    windows = [{"truth_id": "GT-01", "reveal_window_start": 3, "reveal_window_end": 4}]
    story.save_volume_arc_freeze(
        VolumeArcFreeze(
            book_id=book,
            volume_no=2,
            freeze_id="ebb",
            arcs=[arc],
            calibrated_truth_windows=windows,
            arcs_sha256=volume_arcs_digest([arc], windows),
            frozen_at="2026-12-10T00:00:00+00:00",
        )
    )
    actions = [
        make_event(
            "PLANT_LATENT_CLUE",
            {"clue_id": "longline:tide", "surface_desc": "齿痕"},
            chapter=1,
            actor_id="CHAR-01",
            entity_refs=["PROP-SEAL", "盐帮"],
        )
    ]
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass0_branch": [
                road(1, 1, 2).model_dump_json(),
                road(2, 3, 4).model_dump_json(),
            ],
            "vnext_pass1_chapter_ir": [
                chapter(i, actions if i == 1 else ())
                .model_copy(update={"tactics_tags": [f"步{i}"]})
                .model_dump_json()
                for i in range(1, 5)
            ],
            "vnext_daemon": [
                json.dumps(
                    {
                        "execute_at_chapter": 2,
                        "visibility": "COVERT_OFFSCREEN",
                        "rationale": "藏好账本",
                        "observable_tell": "书脊折了一角",
                        "planned_events": [
                            make_event(
                                "PLANT_LATENT_CLUE",
                                {
                                    "clue_id": "longline:fold",
                                    "surface_desc": "书脊折了一角",
                                },
                                chapter=2,
                            ).model_dump(mode="json")
                        ],
                    }
                )
            ],
            "scene_writing": [f"盐仓的第{i}根柱子上落下一滴水。" for i in range(12)],
            "continuity_audit": ['{"issues":[]}'] * 4,
            "prose_polishing": [f"灰墙前，第{i}枚潮钉没入泥中。" for i in range(12)],
        }
    )
    compiler = VolumeCompiler(
        store,
        story,
        fake,
        tide_blueprint,
        tmp_path,
        daemons=[
            DaemonProfile(
                daemon_id="warden",
                actor_id="CHAR-03",
                watched_entities=["PROP-SEAL"],
                trigger_interval_chapters=50,
            )
        ],
    )
    for volume in [1, 2]:
        context = build_volume_context(book, volume, store, story, tide_blueprint)
        compiled = compiler.compile_volume(volume, branches=1, run_pass2=False)
        assert (
            compiled.volume_ast.roadmap["effective_blueprint_digest"]
            == context.effective_blueprint_digest
        )
        if volume == 2:
            assert context.director_state.tactics_history[1] == ["步1"]
            assert (
                context.director_state.payoff_bank["payoff-1"].setup_description
                == "铜印缺口"
            )
            assert context.director_state.last_triggered_chapter == {"warden": 1}
            assert world_state_to_v2_ledger(context) == story.get_ledger(book, 2)
            assert (
                world_state_to_v2_ledger(context).blueprint_sha256
                == manifest.blueprint_sha256
            )
            assert context.entity_index_watermark == 2
            assert context.effective_blueprint.ground_truths[0].reveal_window_start == 3
            assert context.base_world.latent_clues["longline:tide"].planted_chapter == 1
            assert (
                "卷二独有细弧"
                in [c[1] for c in fake.calls if c[-1] == "vnext_pass0_branch"][-1]
            )
        lock_chapters(
            compiled.volume_ast,
            context.base_world,
            store,
            sliding_lock_count=2,
            blueprint=context.effective_blueprint,
        )
        result = compiler.run_pass4_render(volume)
        assert result.volume_ast.roadmap["entity_index_watermark"] == 2 * volume
        assert compiler.export_volume_manuscript(volume, tmp_path / "exports").is_file()
        prompt = [c[1] for c in fake.calls if c[-1] == "continuity_audit"][-2]
        decoder = json.JSONDecoder()
        checked = decoder.raw_decode(
            prompt.split("## 冻结蓝图核查依据", 1)[1].lstrip()
        )[0]
        hidden = {
            x["truth_id"]: x["reveal_window_start"]
            for x in checked["early_leak_forbidden"]
        }
        if volume == 1:
            assert hidden["GT-01"] == 4
        else:
            assert "GT-01" not in hidden
        if volume == 1:
            frozen_context = build_volume_context(book, 2, store, story, tide_blueprint)
            from novel_forge.vnext.models import canonical_sha256

            assert frozen_context.parent_volume_commit_digest == canonical_sha256(
                result.volume_ast.roadmap["commit_manifest"]["2"]
            )
            exposed = frozen_context.base_world
            exposed.actors["CHAR-01"].status = "DEAD"
            assert frozen_context.base_world.actors["CHAR-01"].status == "ALIVE"
    if backend == "postgres":
        from novel_forge.vnext.cli import main

        workspace = tmp_path / "new-workspace"
        monkeypatch.setenv("NOVEL_FORGE_DATABASE_ROLE", "test")
        assert (
            main(
                [
                    "--workspace",
                    str(workspace),
                    "render",
                    book,
                    "--volume",
                    "2",
                    "--rebuild-exports",
                ]
            )
            == 0
        )
        assert (workspace / book / "vnext_renders/vol02/ch03_receipt.json").is_file()
        assert (
            len(list((workspace / book / "training_shards/vol02").glob("*.json"))) == 6
        )
    original_list = store.list_checkpoints
    with monkeypatch.context() as patch:
        patch.setattr(
            store,
            "list_checkpoints",
            lambda *args: [cp for cp in original_list(*args) if cp.unit_id != "1"],
        )
        assert (
            build_volume_context(
                book, 2, store, story, tide_blueprint
            ).entity_index_watermark
            == 0
        )
    from novel_forge.vnext.models import canonical_sha256

    orphan = store.get_volume_ast(book, 2).model_copy(deep=True)
    orphan.ast_revision += 1
    orphan.roadmap["parent_volume_commit_digest"] = canonical_sha256("abandoned")
    orphan.chapters[0].events.append(
        make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, chapter=3, region="弃线")
    )
    store.save_volume_compilation(orphan)
    assert not store.query_events_by_entities(book, [], ["弃线"], 5, None)
    ledger = story.get_ledger(book, 2)
    assert ledger.volume_arc_goal == first.volume_goal
    assert story.get_ledger(book, 3).volume_arc_goal == "夺回海图"
    recall = recall_entity_memory(
        story, ledger, chapter_no=10, references=["PROP-SEAL"]
    )
    assert recall[COLD_MEMORY_HEADING][0]["关键变更"][0]["chapter_no"] == 1
    assert story.query_entity_history(book, "faction", "盐帮")
    assert story.query_entity_history(book, "prop", "clue:longline:tide")


@pytest.mark.parametrize("changed", ["blueprint", "model"])
def test_pass0_input_digest_binds_effective_blueprint_and_model(
    changed, tmp_path, tide_blueprint, monkeypatch
):
    book = tide_blueprint.book_id
    tide_blueprint.volumes[0].chapter_end = 2
    store, story = InMemoryVNextStore(), InMemoryStoryStore(tmp_path)

    def stop_after_roadmap(resume):
        fake = FakeLLMClient(
            responses_by_stage={"vnext_pass0_branch": [road(1, 1, 2).model_dump_json()]}
        )
        compiler = VolumeCompiler(
            store, story, fake, tide_blueprint, tmp_path, daemons=[]
        )
        with pytest.raises(RuntimeError, match="vnext_pass1_chapter_ir"):
            compiler.compile_volume(1, branches=1, resume=resume, run_pass2=False)
        assert [call[-1] for call in fake.calls] == [
            "vnext_pass0_branch",
            "vnext_pass1_chapter_ir",
        ]
        return store.get_checkpoint(book, 1, "pass0", "roadmap")

    first = stop_after_roadmap(False)
    if changed == "blueprint":
        tide_blueprint.title += " · 修订"
    else:
        monkeypatch.setenv("NOVEL_FORGE_VNEXT_DIRECTOR_MODEL", "revised-offline-model")
    second = stop_after_roadmap(True)
    assert first.base_commit_digest == second.base_commit_digest
    assert first.input_digest != second.input_digest
