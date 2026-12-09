import json
from uuid import uuid4

import psycopg
import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore, PostgresStoryStore
from novel_forge.vnext import (
    ChapterBeatSpec,
    ChapterIR,
    ChapterNotLockedError,
    DaemonProfile,
    InMemoryVNextStore,
    PostgresVNextStore,
    SceneIR,
    SkeletonProsePair,
    VolumeCompiler,
    VolumeRoadmap,
    chapter_ir_to_v2_plan_and_skeleton,
    lock_chapters,
)
from novel_forge.vnext.cli import make_parser


def _json(model):
    return model.model_dump_json()


def _scene(number, events):
    return SceneIR(
        scene_no=number,
        pov_char_id="CHAR-01",
        cast_ids=["CHAR-01", "CHAR-03"],
        location="洗盐码头",
        goal=f"第 {number} 场核对航旗",
        entry_physical_state="盐车停在拴船桩边",
        physical_blocking="陈潮俯身摸过盐车底板",
        exit_physical_state="陈潮把账匣推回底板",
        key_dialogue_beats=["先闭窗。", "我去看盐封。"],
        events=events,
    )


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_volume_compiles_daemon_patch_lock_v2_render_export(
    tmp_path,
    tide_blueprint,
    make_event,
    backend,
    request,
):
    book = f"slice3-{uuid4().hex}"
    tide_blueprint.book_id = book
    tide_blueprint.volumes[0].chapter_end = 4
    tide_blueprint.characters.append(
        tide_blueprint.characters[1].model_copy(
            update={
                "char_id": "CHAR-OLD",
                "name": "旧港守灯人",
                "role": "退隐守灯人",
            }
        )
    )
    workspace = tmp_path / "workspace"
    if backend == "memory":
        store, story = InMemoryVNextStore(), InMemoryStoryStore(workspace)
    else:
        dsn = request.getfixturevalue("postgres_dsn")
        store, story = (
            PostgresVNextStore(dsn),
            PostgresStoryStore(dsn, workspace, role="test"),
        )
    store.ensure_schema()
    story.ensure_schema()
    modes = ["setup", "escalation", "reversal", "volume_climax"]
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=1,
        chapter_end=4,
        strategy_label="潮窗递进",
        chapters=[
            ChapterBeatSpec(
                chapter_no=number,
                working_title=f"潮记 {number}",
                chapter_mode=mode,
                core_conflict=f"第 {number} 次校印撞上盐价",
                payoff_tier="micro_win",
                key_turn="铜符反扣",
                target_entities=["CHAR-01"],
                active_regions=["北港"] if number == 4 else [],
            )
            for number, mode in enumerate(modes, 1)
        ],
    )
    wrong = make_event(
        "TRANSFER_PROP",
        {
            "prop_id": "PROP-SEAL",
            "from_holder_id": "CHAR-03",
            "to_holder_id": "CHAR-01",
        },
    )
    witness = make_event(
        "MOVE_ACTOR", {"location": "北港", "region": "北港"}, actor_id="CHAR-OLD"
    )
    clue = make_event(
        "PLANT_LATENT_CLUE",
        {
            "clue_id": "longline:dormant-clue",
            "surface_desc": "没点燃的旧灯芯",
            "holder_id": "CHAR-OLD",
        },
        seq=1,
    )
    interrupt = make_event(
        "CHANGE_RELATION",
        {"source_id": "CHAR-01", "target_id": "盐帮", "stance": "敌对"},
        chapter=2,
        entity_refs=["PROP-SEAL"],
    )
    chapters = [
        ChapterIR(
            chapter_no=number,
            title=f"潮线 {number}",
            goal="找到盐账缺页",
            chapter_mode=modes[number - 1],
            payoff_ids_resolved=["scrawl"] if number == 4 else [],
            scenes=[
                _scene(1, {1: [witness, clue], 2: [interrupt]}.get(number, [])),
                _scene(2, []),
                _scene(3, []),
            ],
        )
        for number in range(1, 5)
    ]
    from novel_forge.vnext.models import CollisionOutcome

    omitted_collision = chapters[2].model_copy(deep=True)
    chapters[2].resolved_collisions = [
        CollisionOutcome(
            collision_id="collision:dm:salt-rival:ch2_to_3:a1",
            status="EXECUTED",
            scene_nos=[1],
        )
    ]
    broken = chapters[0].model_copy(deep=True)
    broken.scenes[0].events = [wrong]
    seed = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "scrawl", "surface_desc": "柜角一粒朱砂"},
        event_id="scrawl-plant",
    )
    final_lines = [
        "独腿灯架压过潮线，陈潮只把它扶正。",
        "阿三沿着盐轨摸到铜秤，在账页边描了一个小圈。",
        "舱板朝里倾了半寸，摇晃的灯影掠过木梯。",
        "码头背风处落着青绳，绳头绑住半截印泥匣。",
        "短桨轻磕石沿，水里浮出一张干净的苇票。",
        "盐袋摩擦过窗框，留下一道清楚的白痕。",
    ]
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass0_branch": [
                _json(roadmap.model_copy(update={"strategy_label": label}))
                for label in ("代价", "反转", "层差")
            ],
            "vnext_pass0_select": ['{"selected_index":1,"reason":"兑现清晰"}'],
            "vnext_pass1_chapter_ir": list(
                map(_json, [broken, *chapters[:2], omitted_collision, *chapters[2:]])
            ),
            "vnext_daemon": [
                json.dumps(
                    {
                        "execute_at_chapter": 3,
                        "visibility": "DIRECT_COLLISION",
                        "rationale": "当着主角扣下盐驳",
                        "planned_events": [
                            make_event(
                                "CHANGE_RELATION",
                                {
                                    "source_id": "CHAR-03",
                                    "target_id": "CHAR-01",
                                    "stance": "敌对",
                                },
                                chapter=3,
                            ).model_dump(mode="json"),
                        ],
                    },
                    ensure_ascii=False,
                )
            ],
            "vnext_back_patch": [
                json.dumps(
                    {
                        "directives": [
                            {
                                "patch_id": "sow-scrawl",
                                "origin_chapter": 4,
                                "target_chapter": 1,
                                "target_scene_no": 1,
                                "tier": "T1_LATENT_ENTITY",
                                "insertion_instruction": "让柜角沾一粒朱砂",
                                "must_not_reveal": "朱砂的真正用途",
                                "emitted_events": [seed.model_dump(mode="json")],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            ],
            "scene_writing": final_lines,
            "continuity_audit": ['{"issues":[]}', '{"issues":[]}'],
            "prose_polishing": [line + "风顺着港口向外走。" for line in final_lines],
        }
    )
    compiler = VolumeCompiler(
        store,
        story,
        fake,
        tide_blueprint,
        workspace,
        daemons=[
            DaemonProfile(
                daemon_id="salt-rival",
                actor_id="CHAR-03",
                watched_entities=["PROP-SEAL"],
                trigger_interval_chapters=50,
            )
        ],
        dormant_threshold=2,
    )
    compiled = compiler.compile_volume(1, review_dir=tmp_path / "review")
    assert (
        compiled.roadmap.strategy_label == "反转"
        and compiled.roadmap.selection_rationale
    )
    assert (
        compiled.volume_ast.status == "AWAITING_DIRECTOR"
        and compiled.replay_report.is_clean
    )
    assert compiled.pass2.batch_reports[0].applied_count == 1
    assert (
        compiled.review_path.is_file()
        and "伏笔连线" in compiled.review_path.read_text(encoding="utf-8")
    )
    assert store.get_volume_ast(book, 1).status == "AWAITING_DIRECTOR"
    assert any(
        event.op == "PLANT_LATENT_CLUE" and event.origin == "BACK_PATCH"
        for event in compiled.volume_ast.chapters[0].ordered_events()
    )
    calls = [call[1] for call in fake.calls if call[-1] == "vnext_pass1_chapter_ir"]
    assert len(calls) == 6 and "PROP_OWNERSHIP_CONFLICT" in calls[1]
    assert "当着主角扣下盐驳" in calls[3]
    assert "UNRESOLVED_DAEMON_COLLISION" in calls[4]
    ch4_payload = json.JSONDecoder().raw_decode(calls[5][calls[5].index("{") :])[0]
    wakeups = {row["entity_id"]: row for row in ch4_payload["wakeup_candidates"]}
    assert wakeups["longline:dormant-clue"]["path"] == [
        "北港",
        "CHAR-OLD",
        "longline:dormant-clue",
    ]
    (turn,) = store.list_daemon_turns(book, 1, 1)
    assert (
        turn.decision.status == "ACCEPTED_COLLISION"
        and turn.trigger_reason == "EVENT_INTERRUPT"
    )
    gate = lock_chapters(
        compiled.volume_ast,
        compiler.base_state_for(compiled.volume_ast),
        store,
        sliding_lock_count=2,
        blueprint=tide_blueprint,
    )
    assert gate.locked_chapters == [1, 2]
    with pytest.raises(ChapterNotLockedError):
        compiler.run_pass4_render(1, chapter_nos=[3])
    rendered = compiler.run_pass4_render(1)
    assert rendered.rendered_chapters == [1, 2] and rendered.training_pairs_written == 6
    assert [chapter.lifecycle for chapter in rendered.volume_ast.chapters][:2] == [
        "RENDERED_PROSE",
        "RENDERED_PROSE",
    ]
    assert len([call for call in fake.calls if call[-1] == "scene_writing"]) == 6
    assert len([call for call in fake.calls if call[-1] == "prose_polishing"]) == 6
    assert (
        "严禁角色在此处联想"
        in story.get_latest_skeleton(book, 1).scenes[0].physical_blocking
    )
    pairs = [
        SkeletonProsePair.model_validate_json(path.read_bytes())
        for path in sorted(
            (workspace / book / "training_shards" / "vol01").glob("*.json")
        )
    ]
    assert [(pair.chapter_no, pair.scene_no) for pair in pairs] == [
        (ch, sc) for ch in (1, 2) for sc in (1, 2, 3)
    ]
    manuscript = compiler.export_volume_manuscript(1, tmp_path / "exports")
    finals = [story.get_chapter_artifact(book, ch).polished_prose for ch in (1, 2)]
    assert manuscript.name == "vol01_manuscript.md"
    assert manuscript.read_text(encoding="utf-8") == "\n\n".join(finals) + "\n"
    assert [
        path.read_text(encoding="utf-8").rstrip() for path in rendered.output_paths
    ] == finals
    if backend == "postgres":
        with psycopg.connect(dsn) as db:
            for table in (
                "volume_compilations",
                "volume_ir_chapters",
                "world_events",
                "back_patches",
                "daemon_turns",
            ):
                row = db.execute(
                    psycopg.sql.SQL(
                        "SELECT count(*) FROM novel_forge_vnext.{} WHERE book_id = %s"
                    ).format(psycopg.sql.Identifier(table)),
                    (book,),
                ).fetchone()
                assert row[0] > 0
            assert (
                db.execute(
                    "SELECT count(*) FROM novel_forge_v2.chapter_artifacts WHERE book_id = %s",
                    (book,),
                ).fetchone()[0]
                == 2
            )


@pytest.mark.parametrize(
    "command,extra",
    [
        ("compile-volume", ["--branches", "1", "--skip-pass2"]),
        ("import-edit", ["--chapter", "2", "--file", "ch2.json"]),
        ("lock", ["--sliding", "2"]),
        (
            "render",
            ["--chapters", "1,2", "--style-anchor", "style.md", "--no-archive-pairs"],
        ),
        ("freeze-published", ["--chapters", "1,2"]),
        ("export", ["--output", "out"]),
    ],
)
def test_six_cli_subcommands_parse(command, extra):
    parsed = make_parser().parse_args(
        ["--workspace", "books", command, "harbor", "--volume", "1", *extra]
    )
    assert parsed.command == command and parsed.book == "harbor" and parsed.volume == 1


def test_covert_turn_executes_once_as_unscoped_event_and_reaches_the_writer(
    tmp_path,
    tide_blueprint,
    slice2_volume,
    make_event,
):
    _, world = slice2_volume(3)
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=1,
        chapter_end=3,
        strategy_label="越夜",
        chapters=[
            ChapterBeatSpec(
                chapter_no=number,
                working_title=f"潮候 {number}",
                chapter_mode=mode,
                core_conflict="渡船错过班次",
                payoff_tier="micro_win",
                key_turn="验牌声提前",
            )
            for number, mode in enumerate(("setup", "reversal", "finale"), 1)
        ],
    )
    signal = make_event(
        "CHANGE_RELATION",
        {
            "source_id": "CHAR-01",
            "target_id": "盐帮",
            "stance": "敌对",
        },
        entity_refs=["signal"],
    )
    clock = make_event(
        "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, chapter=2, event_id="daemon-clock"
    )
    chapters = [
        ChapterIR(
            chapter_no=number,
            scenes=[
                _scene(1, [signal] if number == 1 else []),
                _scene(2, []),
                _scene(3, []),
            ],
        )
        for number in range(1, 4)
    ]
    chapters[1].events.append(
        clock.model_copy(
            update={
                "event_id": "copied-daemon-clock",
                "origin": "OFF_SCREEN_DAEMON",
                "observable_tell": "拴船桩下留着新麻屑",
            }
        )
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass1_chapter_ir": list(map(_json, chapters)),
            "vnext_daemon": [
                json.dumps(
                    {
                        "execute_at_chapter": 2,
                        "visibility": "COVERT_OFFSCREEN",
                        "observable_tell": "拴船桩下留着新麻屑",
                        "rationale": "拖过涨潮的时点",
                        "planned_events": [clock.model_dump(mode="json")],
                    },
                    ensure_ascii=False,
                )
            ],
        }
    )
    store = InMemoryVNextStore()
    compiler = VolumeCompiler(
        store,
        InMemoryStoryStore(),
        fake,
        tide_blueprint,
        tmp_path,
        daemons=[
            DaemonProfile(
                daemon_id="d",
                actor_id="CHAR-03",
                watched_entities=["signal"],
                trigger_interval_chapters=10,
            )
        ],
    )
    ast, final, director = compiler.run_pass1_forward_ir(1, roadmap, world)
    (event,) = ast.chapters[1].offscreen_events
    assert (event.event_id, event.origin, event.scene_no) == (
        "dm:d:ch1_to_2:a1:1",
        "OFF_SCREEN_DAEMON",
        None,
    )
    assert final.clock.elapsed_days == world.clock.elapsed_days + 1
    assert ast.chapters[1].events == []
    assert (
        len([call for call in fake.calls if call[-1] == "vnext_pass1_chapter_ir"]) == 3
    )
    assert director.pending_daemon_moves == []
    assert len([call for call in fake.calls if call[-1] == "vnext_daemon"]) == 1
    assert (
        "拴船桩下留着新麻屑"
        in [call[1] for call in fake.calls if call[-1] == "vnext_pass1_chapter_ir"][1]
    )
    assert (
        "拴船桩下留着新麻屑"
        in chapter_ir_to_v2_plan_and_skeleton(ast.chapters[1])[1]
        .scenes[0]
        .physical_blocking
    )


def test_resume_rebuild_and_training_cli_flags(tmp_path, monkeypatch):
    from novel_forge.vnext import cli

    parser = cli.make_parser()
    assert parser.parse_args(
        ["compile-volume", "book", "--volume", "2", "--resume"]
    ).resume
    assert parser.parse_args(
        ["render", "book", "--volume", "2", "--rebuild-exports"]
    ).rebuild_exports
    monkeypatch.delenv("NOVEL_FORGE_DATABASE_URL", raising=False)
    output = tmp_path / "pairs.jsonl"
    assert (
        cli.main(
            [
                "--workspace",
                str(tmp_path),
                "export-training",
                "book",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_bytes() == b""
