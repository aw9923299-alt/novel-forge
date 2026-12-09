import hashlib
import json
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from pydantic import ValidationError

from novel_forge.lab.models import DomainMechanismGraph, NovelDistillationBundle
from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.models import ProgressionEntry
from novel_forge.v2.storage import InMemoryStoryStore, PostgresStoryStore
from novel_forge.vnext import (
    BackPatchEngine,
    ChapterBeatSpec,
    ChapterIR,
    InMemoryVNextStore,
    PostgresVNextStore,
    SceneIR,
    VolumeCompiler,
    VolumeRoadmap,
    WorldReplayEngine,
    lock_chapters,
)
from novel_forge.vnext.blueprint_bridge import bootstrap_world_from_blueprint
from novel_forge.vnext.cli import make_parser
from novel_forge.vnext.lab_bridge import (
    load_lab_advisory,
    render_pass0_advisory,
    render_pass1_advisory,
)
from novel_forge.vnext.volume_diagnostics import (
    ForeshadowingCompiler,
    VolumeDiagnosticScanner,
)

_BOTTLENECK = "待检品拥堵，唯一量具被前班占用"
_LEVERAGE = "BYPASS_ASSET_SAMPLE 先交换标准件，再重排检验次序"
_DIRTY = "DIRTY-LAB-ASSET"
_ROOT = Path("D:/projects/_novel_forge_next_runs/2026-12-09-plane-a-native01/assets")


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json(), encoding="utf-8")


@pytest.fixture
def lab_assets(tmp_path):
    root = tmp_path / "lab"
    clean = {"passed": True, "ngram_size": 10, "max_ngram_overlap": 0}
    dirty = {"passed": False, "ngram_size": 10, "max_ngram_overlap": 11}
    node = {
        "node_id": "node-0",
        "domain": "计量",
        "title": "校准限额",
        "invariant": "量具读数会受温差影响",
        "bottleneck": _BOTTLENECK,
        "naive_failure": "抢先读数扩大误差",
        "expert_leverage": _LEVERAGE,
        "jargon_terms": ["回零"],
        "anti_infodump_note": "让检验员在候测时交换样件",
        "tags": ["质检"],
    }
    common = {
        "domain": "计量",
        "source_title": "PRIVATE-LAB-PROVENANCE",
        "source_sha256": "a" * 64,
        "created_at": "2026-12-09",
    }
    graph = DomainMechanismGraph.model_validate(
        {
            **common,
            "graph_id": "clean-graph",
            "cleanliness_report": clean,
            "nodes": [{**node, "node_id": f"node-{number}"} for number in range(4)],
        }
    )
    graph_dirty = DomainMechanismGraph.model_validate(
        {
            **common,
            "graph_id": "dirty-graph",
            "cleanliness_report": dirty,
            "nodes": [{**node, "node_id": "dirty-node", "title": _DIRTY}],
        }
    )
    _put(root / "domains" / "计量" / "0-dirty.json", graph_dirty)
    _put(root / "domains" / "计量" / "1-clean.json", graph)
    beat = {
        "chapter_index": 1,
        "chapter_mode": "setup",
        "suppression_level": 2,
        "antagonist_pressure": 3,
        "payoff_tier": "micro_win",
        "hook_type": "待验",
        "summary_abstract": "PRIVATE-BEAT-SUMMARY",
    }
    bundle = {
        "genre_tags": ["经营"],
        "source_sha256": "b" * 64,
        "created_at": "2026-12-09",
        "chapters": [
            {
                "chapter_index": 1,
                "pacing_beat": beat,
                "scenes": [
                    {
                        "scene_no": 1,
                        "abstract_goal": "清点",
                        "abstract_obstacle": "封条错位",
                        "abstract_turn": "换取签字",
                        "blocking_pattern": "PRIVATE-ORIGINAL-SKELETON",
                        "emotion_shift": "转稳",
                    }
                ],
            }
        ],
        "style_profile": {
            "chapter_count": 1,
            "total_han_chars": 50,
            "avg_sentence_len": 10.0,
            "short_sentence_ratio": 0.4,
            "dialogue_ratio": 0.2,
            "paragraph_avg_chars": 25.0,
        },
        "craft_frequency": {},
    }
    template = {
        "genre_tags": ["经营"],
        "chapter_window": 1,
        "beats": [beat],
        "golden_three_conflict_density": 0.75,
        "suppression_to_payoff_ratio": 2.0,
        "climax_settlement_pattern": "当场清账",
    }
    for index in range(4):
        finished = NovelDistillationBundle.model_validate(
            {
                **bundle,
                "bundle_id": f"bundle-{index}",
                "pacing_template": {
                    **template,
                    "template_id": f"pacing-{index}",
                    "climax_settlement_pattern": _DIRTY if index == 0 else "当场清账",
                },
                "cleanliness_report": dirty if index == 0 else clean,
            }
        )
        _put(root / "novels" / f"{index}.json", finished)
    return root


def test_advisory_only_projects_clean_assets_with_stable_hash_and_caps(lab_assets):
    ctx = load_lab_advisory(lab_assets, "计量", "经营", ["质检"], 10, 10)
    repeat = load_lab_advisory(lab_assets, "计量", "经营", ["质检"])
    assert ctx.advisory_sha256 == repeat.advisory_sha256
    assert ctx.audit_summary()["mechanism_ids"] == ["node-0", "node-1", "node-2"]
    assert ctx.audit_summary()["template_ids"] == ["pacing-1", "pacing-2"]
    assert _DIRTY not in ctx.model_dump_json()
    with pytest.raises(ValidationError, match="frozen"):
        ctx.domain = "不同领域"
    assert load_lab_advisory(lab_assets / "missing") is None
    assert load_lab_advisory(None) is None
    assert load_lab_advisory(lab_assets, max_mechanisms=0, max_templates=0) is None


def test_retained_assets_render_offline(lab_assets):
    root = _ROOT if _ROOT.is_dir() else lab_assets
    before = {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.json")
    }
    ctx = load_lab_advisory(root)
    assert ctx is not None and ctx.domain_mechanisms and ctx.pacing_templates
    assert "golden_three_conflict_density" in render_pass0_advisory(ctx)
    assert "expert_leverage" in render_pass1_advisory(ctx)
    assert before == {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.json")
    }


def test_compile_cli_accepts_optional_advisory_arguments():
    command = ["compile-volume", "tide-ledger", "--volume", "1"]
    default = make_parser().parse_args(command)
    assert (
        default.lab_dir is default.domain is default.genre is None
        and default.lab_tags is None
    )
    selected = make_parser().parse_args(
        [
            *command,
            "--lab-dir",
            "assets",
            "--domain",
            "计量",
            "--genre",
            "经营",
            "--lab-tags",
            "质检,时限",
        ]
    )
    assert (selected.lab_dir, selected.domain, selected.genre, selected.lab_tags) == (
        Path("assets"),
        "计量",
        "经营",
        ["质检", "时限"],
    )


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_pass0_pass1_advisory_audit_and_pass4_isolation(
    tmp_path,
    tide_blueprint,
    lab_assets,
    backend,
    request,
):
    ctx = load_lab_advisory(lab_assets, "计量", "经营", ["质检"])
    tide_blueprint.book_id = f"lab-bridge-{uuid4().hex}"
    workspace = tmp_path / "workspace"
    if backend == "postgres":
        dsn = request.getfixturevalue("postgres_dsn")
        store, story = (
            PostgresVNextStore(dsn),
            PostgresStoryStore(dsn, workspace, role="test"),
        )
    else:
        store, story = InMemoryVNextStore(), InMemoryStoryStore(workspace)
    store.ensure_schema()
    story.ensure_schema()
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=1,
        chapter_end=1,
        strategy_label="查验",
        chapters=[
            ChapterBeatSpec(
                chapter_no=1,
                working_title="潮检",
                chapter_mode="setup",
                core_conflict="重新排队",
                payoff_tier="micro_win",
                key_turn="交回盐封",
            )
        ],
    )
    chapter = ChapterIR(
        chapter_no=1,
        title="潮检",
        chapter_mode="setup",
        scenes=[
            SceneIR(
                scene_no=index,
                pov_char_id="CHAR-01",
                cast_ids=["CHAR-01"],
                location="洗盐码头",
                goal="查点",
                physical_blocking="陈潮俯身翻核盐封。",
                exit_physical_state="盐封搁回桌面。",
                key_dialogue_beats=["开封。", "点完了。"],
            )
            for index in range(1, 4)
        ],
    )
    prose = ["陈潮打开了窗口。", "海风刮过盐车。", "日光落在桌面上。"]
    llm = FakeLLMClient(
        responses_by_stage={
            "vnext_pass0_branch": [roadmap.model_dump_json()] * 2,
            "vnext_pass0_select": [
                json.dumps({"selected_index": 0, "reason": "开场有对抗"})
            ],
            "vnext_pass1_chapter_ir": [chapter.model_dump_json()],
            "scene_writing": prose,
            "prose_polishing": prose,
            "continuity_audit": ['{"issues":[]}'],
        }
    )
    compiler = VolumeCompiler(
        store,
        story,
        llm,
        tide_blueprint,
        workspace,
        daemons=[],
        lab_advisory=ctx if backend == "memory" else None,
    )
    compiled = compiler.compile_volume(
        1,
        chapter_end=1,
        branches=2,
        run_pass2=False,
        lab_advisory=ctx if backend == "postgres" else None,
    )
    assert compiled.replay_report.is_clean
    summary = ctx.audit_summary()
    assert compiled.volume_ast.roadmap["lab_advisory"] == summary
    assert (
        store.get_volume_ast(tide_blueprint.book_id, 1).roadmap["lab_advisory"]
        == summary
    )
    if backend == "postgres":
        with psycopg.connect(dsn) as db:
            row = db.execute(
                "SELECT roadmap_json->'lab_advisory' FROM novel_forge_vnext.volume_compilations "
                "WHERE book_id = %s AND volume_no = 1 AND ast_revision = %s",
                (tide_blueprint.book_id, compiled.volume_ast.ast_revision),
            ).fetchone()
            assert row[0] == summary
    review_header = compiled.review_path.read_text(encoding="utf-8").split("## 2.")[0]
    assert (
        "平面 A 参考" in review_header and summary["advisory_sha256"] in review_header
    )
    assert "node-0" in review_header and "pacing-1" in review_header
    branch_prompts = [
        call[1]
        for call in llm.calls
        if call[-1] in {"vnext_pass0_branch", "vnext_pass0_select"}
    ]
    assert len(branch_prompts) == 3
    for prompt in branch_prompts:
        assert (
            '"golden_three_conflict_density":0.75' in prompt and "节奏契合度" in prompt
        )
        assert (
            "当场清账" in prompt and _BOTTLENECK in prompt and _LEVERAGE not in prompt
        )
    (pass1,) = [call[1] for call in llm.calls if call[-1] == "vnext_pass1_chapter_ir"]
    assert _BOTTLENECK in pass1 and _LEVERAGE in pass1 and "严禁抄写" in pass1
    assert not any(
        item in pass1
        for item in (
            "PRIVATE-LAB-PROVENANCE",
            "PRIVATE-BEAT-SUMMARY",
            "PRIVATE-ORIGINAL-SKELETON",
            "node_id",
        )
    )

    base = compiler.base_state_for(compiled.volume_ast)
    lock_chapters(compiled.volume_ast, base, store, blueprint=tide_blueprint)
    rendered = compiler.run_pass4_render(1, archive_training_pairs=False)
    assert (
        rendered.rendered_chapters == [1]
        and rendered.volume_ast.roadmap["lab_advisory"] == summary
    )
    writer_pass = [
        call[1]
        for call in llm.calls
        if call[-1] in {"scene_writing", "prose_polishing", "continuity_audit"}
    ]
    assert len(writer_pass) == 7
    assert all(
        banned not in prompt
        for prompt in writer_pass
        for banned in (
            _LEVERAGE,
            _BOTTLENECK,
            summary["advisory_sha256"],
            "node_id",
            "lab_advisory",
        )
    )


def test_blueprint_structured_resources_win_with_absent_field_fallback(tide_blueprint):
    actor = tide_blueprint.characters[0]
    actor.initial_resources = ["下品灵石 40", "残缺铜火尺（PROP-01）"]
    world = bootstrap_world_from_blueprint(tide_blueprint)
    assert world.resources[actor.char_id] == {"salt": 4.5}
    entry = tide_blueprint.initial_genre_facets.progression
    entry[actor.char_id] = ProgressionEntry(
        entity_id=actor.char_id, numeric_resources={}
    )
    assert actor.char_id not in bootstrap_world_from_blueprint(tide_blueprint).resources
    entry[actor.char_id] = ProgressionEntry(entity_id=actor.char_id)
    assert bootstrap_world_from_blueprint(tide_blueprint).resources[actor.char_id] == {
        "下品灵石 40": 1,
        "残缺铜火尺（PROP-01）": 1,
    }


def test_forward_bindings_change_only_the_editable_payoff_chapter(
    slice2_volume, make_event
):
    plant = make_event(
        "PLANT_LATENT_CLUE", {"clue_id": "missing-payoff", "surface_desc": "浅痕"}
    )
    ast, base = slice2_volume(4, events={1: [plant]})
    ast.chapters[1].lifecycle = "LOCKED_IR"
    assert any(
        item.code == "ORPHAN_SETUP"
        for item in VolumeDiagnosticScanner.scan(ast, base).items
    )
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    bindings = [
        {"clue_id": "missing-payoff", "resolve_chapter": number}
        for number in (1, 2, 8, 3, 3)
    ]
    bindings.append({"clue_id": "not-planted", "resolve_chapter": 3})
    llm = FakeLLMClient([json.dumps({"directives": [], "payoff_bindings": bindings})])
    result = ForeshadowingCompiler(
        llm, BackPatchEngine(WorldReplayEngine(), store)
    ).compile_pass2(ast, base)
    updated = result.volume_ast
    assert (
        updated.ast_revision == ast.ast_revision + 1
        and updated.chapters[:2] == ast.chapters[:2]
    )
    assert updated.chapters[2].payoff_ids_resolved == ["missing-payoff"]
    assert updated.chapters[2].ir_revision == ast.chapters[2].ir_revision + 1
    (edge,) = updated.foreshadowing_edges
    assert (edge.source_chapter, edge.target_chapter, edge.clue_id) == (
        1,
        3,
        "missing-payoff",
    )
    assert "ORPHAN_SETUP" not in {item.code for item in result.diagnostics.items}
    assert len(result.payoff_bindings_applied) == 1 and len(result.warnings) == 4
    assert any("不可变" in warning for warning in result.warnings)
    assert store.get_volume_ast(ast.book_id, ast.volume_no) == updated
    assert store.get_volume_replay_report(
        ast.book_id, ast.volume_no, updated.ast_revision
    ).is_clean
    assert "payoff_bindings" in llm.calls[0][0]


def test_back_patch_rejects_copying_later_payoff_scene(slice2_volume, make_patch):
    ast, base = slice2_volume(3)
    staged_payoff = (
        "执事将拓样与暗记并排举起对光，两处回纹在光下走向一致，堂上一时无人开口。"
    )
    ast.chapters[-1].scenes[0].turn = staged_payoff
    copied = make_patch("wrong-direction", target=1, origin=3).model_copy(
        update={"insertion_instruction": staged_payoff}
    )
    local = make_patch("local-texture", target=1, origin=3).model_copy(
        update={"insertion_instruction": "让柜角露出一条纤细缺口。"}
    )
    updated, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [copied, local]
    )
    assert [attempt.status for attempt in report.results] == [
        "REJECTED_INVALID_TARGET",
        "APPLIED",
    ]
    assert (
        updated.chapters[0].scenes[0].back_patch_directives[0].patch_id
        == "local-texture"
    )
    assert updated.chapters[-1] == ast.chapters[-1]
