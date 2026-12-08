import json

from novel_forge.v2 import (
    BlueprintBuilder,
    BlueprintValidator,
    ChapterPipeline,
    ChapterPlan,
    CharacterState,
    ContextAssembler,
    ContinuityAuditor,
    DynamicTicGuard,
    FakeLLMClient,
    GenreFacets,
    GenreFacetsPatch,
    InformationGap,
    InMemoryStoryStore,
    LedgerPatch,
    PacingObserver,
    PreFlightValidator,
    ProsePolisher,
    SceneCard,
    SceneRelayWriter,
    SkeletonBuilder,
    StateDeltaExtractor,
    StateLedger,
    WorldClock,
    apply_ledger_patch,
    prepare_blueprint_freeze,
)
from novel_forge.v2.prompts import DEFAULT_CONFIG, DEFAULT_PROMPTS
from novel_forge.v2.skeleton_builder import skeleton_alignment_errors

BOOK = "phase6-harbor"


def make_plan(chapter, cast, *, goal="转交旧账", pov=None):
    return ChapterPlan(
        chapter_no=chapter,
        title_candidate="察证",
        inherited_consequence="先前漏登的物证已经移交给巡河班，今日复验",
        core_conflict="复验前决定如何移交证据",
        conflict_tags=[f"chapter-{chapter}"],
        scenes=[
            SceneCard(
                scene_no=number,
                location="北码头",
                cast_ids=cast,
                goal=goal if number == 1 else f"落实第 {number} 项手续",
                obstacle="缺少验印",
                turn="找到旧签",
                concrete_details=["断绳"],
                exit_state="封存签条",
                pov_char_id=pov if number == 1 else None,
            )
            for number in range(1, 4)
        ],
        planned_deltas=[
            {
                "dimension": "location",
                "target_id": cast[0],
                "before": "外廊",
                "after": "门房",
                "irreversible_reason": "码头封闭",
            },
            {
                "dimension": "resource",
                "target_id": cast[0],
                "before": "待验",
                "after": "获签",
                "irreversible_reason": "留存两份副本",
            },
        ],
        ending_hook_type="question",
        ending_hook_final_beat="铃声从门房后响起。",
    )


def initial_ledger(**fields):
    return StateLedger(
        book_id=BOOK,
        current_chapter=0,
        volume_arc_goal="查清渡口证据",
        world_rules_summary="逆潮誓印｜不得越闸",
        characters={
            key: CharacterState(
                char_id=key,
                name=name,
                status="alive",
                location="北码头",
                current_goal="保住泊位",
                last_seen_chapter=0,
            )
            for key, name in [("CHAR-01", "闻澄"), ("CHAR-02", "裴槐")]
        },
        **fields,
    )


def test_20_chapter_entity_cold_memory_and_rollback(tmp_path, blueprint_factory):
    blueprint = blueprint_factory(BOOK)
    blueprint.volumes[0].chapter_end = 19
    blueprint.volumes[1].chapter_start = 20
    blueprint.volumes[1].chapter_end = 23
    blueprint.arcs[0].chapter_end = 19
    blueprint.arcs[1].chapter_start = 20
    blueprint.arcs[1].chapter_end = 23
    blueprint.arcs[1].goal = "重请方沉携废弃潮尺入北井，与回潮会对质"
    freeze, _ = prepare_blueprint_freeze(blueprint, tmp_path, "first")
    store = InMemoryStoryStore(tmp_path)
    ChapterPipeline(store).init_book_from_blueprint(
        BOOK, freeze, DEFAULT_CONFIG / "style_anchor.md"
    )
    prose = (
        "外港起风。"
        + "水" * 280
        + "方沉把废弃潮尺藏进北井。"
        + "回潮会撤到山口。裴槐去了私库。"
    )
    patch = LedgerPatch(
        character_updates={"fang": {"status": "injured", "location": "北井"}},
        prop_updates=[
            {
                "prop_id": "tide-ruler",
                "name": "废弃潮尺",
                "location": "北井",
                "condition": "缺口",
            }
        ],
        genre_patch={
            "faction_updates": [
                {"faction_id": "tide-guild", "name": "回潮会", "region": "山口"}
            ]
        },
    )
    fake = FakeLLMClient([patch.model_dump_json(), *["{}"] * 19])
    extractor = StateDeltaExtractor(store, fake)
    extractor.extract_and_commit(BOOK, make_plan(1, ["fang", "pei"]), prose)
    for chapter in range(2, 20):
        extractor.extract_and_commit(
            BOOK, make_plan(chapter, ["lin"]), f"林荷在渡口办理第 {chapter} 份回执。"
        )

    assembler = ContextAssembler(store)
    assert assembler.build_planning_context(BOOK, 19).continuity_slice == {}
    context = assembler.build_planning_context(BOOK, 20)
    records = context.continuity_slice["【沉睡实体冷记忆调档】"]
    assert [item["entity_type"] for item in records] == ["character", "faction", "prop"]
    assert records[0]["最后退场状态"]["status"] == "injured"
    assert records[0]["最后退场状态"]["location"] == "北井"
    assert all(item["关键变更"][0]["chapter_no"] == 1 for item in records)
    assert all(0 < len(item["关键变更"][0]["原文"]) <= 300 for item in records)
    assert "裴槐" not in json.dumps(records, ensure_ascii=False)

    plan = make_plan(20, ["fang"], goal="取回废弃潮尺")
    scene = assembler.build_scene_context(BOOK, 20, plan, 1, "", "")
    assert scene.continuity_slice["【沉睡实体冷记忆调档】"] == [records[0], records[2]]
    arc = blueprint.arcs[1].model_copy(
        update={
            "chapter_mode": "volume_climax",
            "mandatory_payoffs": ["取得线索"],
        }
    )
    rolling = FakeLLMClient([json.dumps({"arcs": [arc.model_dump(mode="json")]})])
    BlueprintBuilder(
        rolling, BlueprintValidator(), DEFAULT_PROMPTS, tmp_path, store=store
    ).roll_volume_arcs(BOOK, 2, "second")
    assert "【沉睡实体冷记忆调档】" in rolling.calls[0][1]

    extractor.extract_and_commit(BOOK, plan, "方沉在井口找到回执。")
    assert [
        event.chapter_no
        for event in store.query_entity_history(BOOK, "character", "fang")
    ] == [20, 1]
    assert len(fake.calls) == 20
    store.rollback_to_chapter(BOOK, 19)
    assert [
        event.chapter_no
        for event in store.query_entity_history(BOOK, "character", "fang")
    ] == [1]
    assert store.get_chapter_artifact(BOOK, 20) is None
    store.rollback_to_chapter(BOOK, 0)
    assert store.query_entity_history(BOOK, "prop", "tide-ruler") == []


def test_genre_resources_payoff_drought_and_cold_archive(
    caplog, tmp_path, blueprint_factory
):
    blueprint = blueprint_factory(BOOK)
    blueprint.initial_genre_facets = GenreFacets(
        world_clock=WorldClock(calendar_label="潮历")
    )
    freeze, _ = prepare_blueprint_freeze(blueprint, tmp_path, "genre")
    ledger = ChapterPipeline(InMemoryStoryStore(tmp_path)).init_book_from_blueprint(
        BOOK, freeze, DEFAULT_CONFIG / "style_anchor.md"
    )
    ledger = apply_ledger_patch(
        ledger,
        LedgerPatch(
            genre_patch=GenreFacetsPatch(
                elapsed_days_delta=2,
                new_current_date="潮历初三",
                progression_updates=[
                    {
                        "entity_id": "lin",
                        "realm_or_rank": "二阶",
                        "abilities_add": ["寻迹"],
                        "numeric_resource_deltas": {"印": 2, "灰": 0.1},
                    }
                ],
                payoff_updates=[
                    {
                        "debt_id": "witness",
                        "setup_description": "等证人交付盐签",
                        "tier": "mid_climax",
                    }
                ],
            )
        ),
    )
    debit = LedgerPatch(
        genre_patch={
            "elapsed_days_delta": 3,
            "new_current_date": "潮历初六",
            "progression_updates": [
                {
                    "entity_id": "lin",
                    "abilities_remove": ["寻迹"],
                    "abilities_add": ["寻潮"],
                    "numeric_resource_deltas": {"印": -3, "灰": 0.2},
                }
            ],
        }
    )
    second = apply_ledger_patch(ledger, debit)
    assert "钳位到 0" in caplog.text
    assert ledger.genre_facets.progression["lin"].numeric_resources == {
        "印": 2,
        "灰": 0.1,
    }
    assert second.genre_facets.world_clock.elapsed_days == 5
    assert second.genre_facets.world_clock.current_date == "潮历初六"
    assert second.genre_facets.progression["lin"].numeric_resources == {
        "印": 0,
        "灰": 0.3,
    }
    assert second.genre_facets.progression["lin"].abilities_or_cards == ["寻潮"]
    ledger = apply_ledger_patch(second, LedgerPatch())
    observation = PacingObserver().observe_chapter(3, make_plan(3, ["lin"]), ledger)
    assert observation.payoff_drought_streak == 3
    assert any("micro_win" in item for item in observation.pacing_guidance)
    assert ledger.genre_facets.payoff_bank["witness"].buildup_chapters == 2

    ledger = apply_ledger_patch(
        ledger,
        LedgerPatch(
            genre_patch={
                "payoff_updates": [{"debt_id": "witness", "status": "paid_off"}],
            }
        ),
    )
    assert ledger.genre_facets.payoff_bank["witness"].paid_chapter == 4
    assert (
        PacingObserver()
        .observe_chapter(4, make_plan(4, ["lin"]), ledger)
        .payoff_drought_streak
        == 0
    )
    for _ in range(3):
        ledger = apply_ledger_patch(ledger, LedgerPatch())
    assert ledger.genre_facets.payoff_bank == {}
    assert ledger.archived_chronicle[-1].archived_payoffs["witness"].paid_chapter == 4
    ledger = ledger.model_copy(update={"current_chapter": 18})
    guidance = (
        PacingObserver()
        .observe_chapter(18, make_plan(18, ["lin"]), ledger)
        .pacing_guidance
    )
    assert not any("近 15 章未兑现" in item for item in guidance)
    ledger = apply_ledger_patch(ledger, LedgerPatch())
    guidance = (
        PacingObserver()
        .observe_chapter(19, make_plan(19, ["lin"]), ledger)
        .pacing_guidance
    )
    assert any("近 15 章未兑现" in item for item in guidance)


def test_pov_gate_and_separate_knowledge_in_writer_skeleton_and_audit(skeleton_factory):
    ledger = initial_ledger(
        info_gaps={
            "secret": InformationGap(
                gap_id="secret",
                fact_truth="签条掺入了银丝",
                holders=["CHAR-01"],
                misled_targets={"CHAR-02": "以为是棉线"},
                stakes="验印会翻案",
                status="active",
                introduced_chapter=0,
            ),
            "known": InformationGap(
                gap_id="known",
                fact_truth="印章在门房",
                holders=["CHAR-02"],
                stakes="便于复验",
                status="active",
                introduced_chapter=0,
            ),
        }
    )
    store = InMemoryStoryStore()
    store.save_ledger_snapshot(ledger)
    invalid = make_plan(1, ["CHAR-01"], pov="CHAR-02")
    assert any(
        "pov_char_id" in error
        for error in PreFlightValidator.validate_plan(invalid, ledger).errors
    )
    plan = make_plan(1, ["CHAR-01", "CHAR-02"], pov="CHAR-02")
    assert PreFlightValidator.validate_plan(plan, ledger).passed
    store.save_plan(BOOK, plan)
    assembler = ContextAssembler(store)
    scene = assembler.build_scene_context(BOOK, 1, plan, 1, "", "")
    lock = scene.continuity_slice["【本场视角锁：裴槐(CHAR-02)】"]
    assert scene.active_info_gaps == []
    assert lock["POV 已知事实"] == {"known": "印章在门房"}
    assert lock["POV 未知/被蒙蔽真相（严禁在视角内心理描写或叙述中泄露）"] == {
        "secret": {"真相": "签条掺入了银丝", "POV 误信": "以为是棉线"},
    }
    candidate = skeleton_factory(plan=plan)
    candidate.scenes[0].pov_char_id = "CHAR-01"
    assert any(
        "pov_char_id" in error for error in skeleton_alignment_errors(plan, candidate)
    )
    candidate.scenes[0].pov_char_id = None
    fake = FakeLLMClient(
        [candidate.model_dump_json(), '{"issues":[]}', "裴槐摸了一下棉线。"]
    )
    auditor = ContinuityAuditor(store, fake)
    builder = SkeletonBuilder(store, fake, assembler, auditor)
    assert builder.build_skeleton(BOOK, 1).scenes[0].pov_char_id == "CHAR-02"
    auditor.audit(BOOK, plan, ledger, "裴槐摸了一下棉线。")
    store.save_scene_draft(BOOK, 1, 1, "裴槐看到旧签。")
    SceneRelayWriter(store, fake, assembler).patch_scene(BOOK, 1, 1, "复验棉线")
    for system, user, *_ in fake.calls:
        assert "视角锁：裴槐(CHAR-02)" in user
        assert "严禁在视角内心理描写或叙述中泄露" in user
        assert "pov_char_id" in system


def test_dynamic_tic_guard_injects_writer_and_polisher_and_warns_on_eight_chapter_tactics():
    store = InMemoryStoryStore()
    ledger = initial_ledger()
    store.save_ledger_snapshot(ledger)
    chapter_prose = (
        "闻澄捡起废弃潮尺。喉结动了一下，指节泛白。他折起湿漉漉的衣袖。逆潮誓印。"
    )
    patch = LedgerPatch(
        prop_updates=[{"prop_id": "ruler", "name": "废弃潮尺", "location": "北码头"}]
    )
    for chapter in range(1, 9):
        if chapter > 1:
            patch = LedgerPatch()
        patch.chapter_tactics = (
            ["借潮反推"] if chapter in {1, 8} else [f"换招{chapter}"]
        )
        ledger = apply_ledger_patch(ledger, patch, chapter_cast={"CHAR-01"})
        store.save_ledger_snapshot(ledger)
        if chapter >= 4:
            store.save_chapter_artifact(
                BOOK, chapter, status="committed", polished_prose=chapter_prose
            )
    plan = make_plan(9, ["CHAR-01"])
    store.save_plan(BOOK, plan)
    banlist = DynamicTicGuard.build_banlist(
        store.list_recent_final_prose(BOOK, 9), ledger
    )
    assert {"喉结", "指节泛白"} <= set(banlist.banned_phrases)
    assert banlist.phrase_counts["喉结"] == 5
    assert any("湿漉漉" in phrase for phrase in banlist.banned_phrases)
    assert len(banlist.banned_phrases) <= 12
    assert not any(
        term in phrase
        for phrase in banlist.banned_phrases
        for term in ["闻澄", "废弃潮尺", "逆潮誓印"]
    )
    assert not DynamicTicGuard.build_banlist(
        [(1, chapter_prose)], ledger
    ).banned_phrases
    observation = PacingObserver().observe_chapter(8, make_plan(8, ["CHAR-01"]), ledger)
    assert observation.repeated_tactics == ["借潮反推"]
    assert any(
        "近 8 章" in line and "换招" in line for line in observation.pacing_guidance
    )
    fake = FakeLLMClient(["验印结束。", "木刻上留了一层湿灰。"])
    assembler = ContextAssembler(store)
    store.save_scene_draft(BOOK, 9, 1, "闻澄查看了票据。")
    SceneRelayWriter(store, fake, assembler).patch_scene(BOOK, 9, 1, "记录验印")
    ProsePolisher(store, fake).polish(BOOK, plan, "闻澄查看了票据。")
    for _, user, *_ in fake.calls:
        section = user.split("【本章动态避讳清单", 1)[1].splitlines()[1]
        assert "喉结" in section and "指节泛白" in section
        assert "废弃潮尺" not in section


def test_pov_findings_reach_existing_polish_without_more_model_calls():
    store = InMemoryStoryStore()
    store.save_ledger_snapshot(initial_ledger())
    plan = make_plan(1, ["CHAR-01"], pov="CHAR-01")
    store.save_plan(BOOK, plan)
    for scene_no, prose in enumerate(
        ["闻澄走进门房。", "旧印浸了水。", "窗外传来铃声。"], 1
    ):
        store.save_scene_draft(BOOK, 1, scene_no, prose)
    finding = {
        "severity": "critical_continuity",
        "category": "pov_boundary",
        "scene_no": 1,
        "excerpt": "闻澄走进门房。",
        "suggestion": "保持闻澄可察觉的站位和见闻。",
    }
    fake = FakeLLMClient(
        [
            json.dumps({"issues": [finding]}),
            "闻澄站在门房外听铃。",
            "{}",
        ]
    )
    ChapterPipeline(store, fake).finalize(
        BOOK, 1, use_skeleton=False, enable_prose_repair=True
    )
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "prose_polishing",
        "delta_extraction",
    ]
    assert "pov_boundary" in fake.calls[1][1]
    assert (
        store.get_chapter_artifact(BOOK, 1).audit_issues[0].severity
        == "critical_continuity"
    )


def test_legacy_snapshot_without_genre_facets_still_drives_planning():
    store = InMemoryStoryStore()
    old = initial_ledger().model_dump(mode="json", exclude={"genre_facets"})
    ledger = StateLedger.model_validate_json(json.dumps(old))
    assert ledger.genre_facets == GenreFacets()
    store.save_ledger_snapshot(ledger)
    planned = make_plan(1, ["CHAR-01"])
    raw = planned.model_dump(mode="json")
    assert all("pov_char_id" not in scene for scene in raw["scenes"])
    fake = FakeLLMClient([json.dumps(raw)])
    assert ChapterPipeline(store, fake).plan(BOOK, 1) == planned
    assert len(fake.calls) == 1
