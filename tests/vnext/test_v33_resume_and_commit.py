from collections import Counter
from hashlib import sha256
import json

import pytest

from novel_forge.v2.llm_port import LLMResponse
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import DirectorState, InMemoryVNextStore, WorldReplayEngine
from novel_forge.vnext.models import canonical_sha256
from novel_forge.vnext.rendering import VolumeRenderer


class Crash(BaseException):
    """Model a process interruption without triggering a provider retry."""


class OfflineWriter:
    provider = "fixture"
    model = "offline-1"

    def __init__(self):
        self.calls = []
        self.interrupt = None

    def complete(self, system, user, *, stage, **options):
        if self.interrupt and self.interrupt(stage):
            self.interrupt = None
            raise Crash()
        self.calls.append((stage, system, user))
        if stage == "continuity_audit":
            text = '{"issues":[]}'
        elif stage == "prose_polishing":
            text = "精修-" + sha256(user.encode()).hexdigest()[:12]
        else:
            text = "初稿-" + sha256(user.encode()).hexdigest()[:12]
        return LLMResponse(text, self.model, 8, 2, 1)

    def counts(self):
        return Counter(row[0] for row in self.calls)


@pytest.fixture
def render_book(tmp_path, slice2_volume, tide_blueprint, make_event):
    ast, base = slice2_volume(1)
    ch = ast.chapters[0]
    ch.lifecycle = "LOCKED_IR"
    ch.scenes = [
        ch.scenes[0].model_copy(deep=True, update={"scene_no": n, "goal": f"验票{n}"})
        for n in (1, 2, 3)
    ]
    ch.scenes[0].events = [
        make_event(
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_holder_id": "CHAR-03",
            },
            scene_no=1,
        ),
    ]
    vn, v2, llm = InMemoryVNextStore(), InMemoryStoryStore(tmp_path), OfflineWriter()
    vn.save_volume_compilation(
        ast, WorldReplayEngine.replay_volume(base, ast, tide_blueprint)
    )
    renderer = VolumeRenderer(vn, v2, llm, tide_blueprint, tmp_path)
    director = DirectorState(book_id=ast.book_id, volume_no=1)

    def run(**options):
        return renderer.render(
            vn.get_volume_ast(ast.book_id, 1),
            base,
            director,
            None,
            None,
            True,
            **options,
        )

    return run, renderer, ast, llm, tmp_path / ast.book_id


@pytest.mark.parametrize(
    "stage,occurrence", [("prose_polishing", 1), ("scene_writing", 3)]
)
def test_render_resumes_individual_scene_without_reissuing_completed_calls(
    render_book, stage, occurrence
):
    run, renderer, ast, llm, _ = render_book
    llm.interrupt = lambda called: (
        called == stage and llm.counts()[stage] + 1 == occurrence
    )
    with pytest.raises(Crash):
        run()
    assert renderer.v2.get_chapter_artifact(ast.book_id, 1) is None
    run()
    assert llm.counts() == {
        "scene_writing": 3,
        "prose_polishing": 3,
        "continuity_audit": 1,
    }


def test_render_recovers_after_audit_before_commit_without_generating(
    render_book, monkeypatch
):
    from novel_forge.vnext import rendering

    run, renderer, ast, llm, root = render_book
    with monkeypatch.context() as patch:
        patch.setattr(
            rendering,
            "commit_rendered_chapter",
            lambda *a, **k: (_ for _ in ()).throw(Crash()),
        )
        with pytest.raises(Crash):
            run()
    assert renderer.v2.get_chapter_artifact(ast.book_id, 1) is None
    assert not list(root.rglob("ch01_receipt.json"))
    costs = llm.counts()
    assert costs["continuity_audit"] == 1
    run()
    assert llm.counts() == costs


@pytest.mark.parametrize("failed_export", ["_atomic_text", "write_training_shard"])
def test_materialization_after_commit_recovers_from_database_without_any_model(
    render_book, monkeypatch, failed_export
):
    from novel_forge.vnext import rendering

    run, renderer, ast, llm, root = render_book
    with monkeypatch.context() as patch:
        patch.setattr(
            rendering, failed_export, lambda *a, **k: (_ for _ in ()).throw(Crash())
        )
        with pytest.raises(Crash):
            run()
    assert (
        renderer.vnext.get_volume_ast(ast.book_id, 1).chapters[0].lifecycle
        == "RENDERED_PROSE"
    )
    committed = renderer.v2.get_chapter_artifact(ast.book_id, 1).polished_prose
    counts = llm.counts()
    run()
    assert llm.counts() == counts
    folder = root / "vnext_renders" / "vol01"
    assert (folder / "ch01_final.md").read_text(
        encoding="utf-8"
    ).rstrip() == committed.rstrip()
    paths = sorted((root / "training_shards").rglob("*.json"))
    assert len(paths) == 3
    pairs = [json.loads(path.read_bytes()) for path in paths]
    from novel_forge.vnext import bootstrap_world_from_blueprint

    initial = bootstrap_world_from_blueprint(renderer.blueprint)
    assert pairs[0]["entry_state_hash"] == canonical_sha256(
        initial.model_dump(mode="json")
    )
    for actor in initial.actors.values():
        actor.last_active_chapter = 1
    seal = initial.props["PROP-SEAL"]
    seal.holder_id, seal.last_changed_chapter = "CHAR-03", 1
    initial.executed_operations[("event-1-0", "event-1-0")] = canonical_sha256(
        {
            "op": "TRANSFER_PROP",
            "payload": {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_holder_id": "CHAR-03",
                "region": "",
            },
        }
    )
    assert pairs[1]["entry_state_hash"] == canonical_sha256(
        initial.model_dump(mode="json")
    )
    assert "PROP-SEAL 由 CHAR-01 持有" in pairs[0]["world_slice_summary"]
    assert "PROP-SEAL 由 CHAR-03 持有" in pairs[1]["world_slice_summary"]
    requests = [
        (system, user) for stage, system, user in llm.calls if stage == "scene_writing"
    ]
    for pair, (system, user) in zip(pairs, requests):
        assert pair["schema_version"] == 2
        assert pair["writer_input"] == {"system": system, "user": user}
        assert pair["writer_input_hash"] == canonical_sha256(pair["writer_input"])
        assert "盐帮旧册藏在淤塞潮井" not in json.dumps(
            pair["writer_input"], ensure_ascii=False
        )
        assert pair["commit_manifest_hash"]
    files = [folder / "ch01_receipt.json", folder / "ch01_final.md", *paths]
    original = {f: f.read_bytes() for f in files}
    for f in files:
        f.unlink()
    run(rebuild_exports=True)
    assert {f: f.read_bytes() for f in files} == original
    assert llm.counts() == counts


def test_published_freeze_is_idempotent_and_revalidates_evidence(
    render_book, monkeypatch
):
    from novel_forge.vnext import (
        freeze_published_chapters,
        ChapterNotPublishedReadyError,
    )

    run, renderer, _, _, _ = render_book
    committed = run().volume_ast
    store, story = renderer.vnext, renderer.v2
    frozen = freeze_published_chapters(committed, store, [1], story_store=story)
    assert frozen.chapters[0].lifecycle == "PUBLISHED_FROZEN"
    assert freeze_published_chapters(frozen, store, [1], story_store=story) == frozen
    assert store.get_volume_ast(frozen.book_id, 1).ast_revision == frozen.ast_revision
    artifact = story.get_chapter_artifact(frozen.book_id, 1)
    monkeypatch.setattr(
        story,
        "get_chapter_artifact",
        lambda *_: artifact.model_copy(update={"polished_prose": "另一版终稿"}),
    )
    with pytest.raises(ChapterNotPublishedReadyError, match="hash"):
        freeze_published_chapters(frozen, store, [1], story_store=story)
    assert store.get_volume_ast(frozen.book_id, 1) == frozen


def test_changed_second_scene_depends_on_its_new_input_and_reuses_first_scene(
    render_book,
):
    run, renderer, ast, llm, _ = render_book
    llm.interrupt = lambda stage: stage == "continuity_audit"
    with pytest.raises(Crash):
        run()
    first_scene = renderer.v2.get_scene_draft(ast.book_id, 1, 1)
    changed = ast.model_copy(deep=True)
    changed.ast_revision += 1
    changed.chapters[0].scenes[1].goal = "追问失主并退还锚链"
    renderer.vnext.save_volume_compilation(changed)
    run()
    assert renderer.v2.get_scene_draft(ast.book_id, 1, 1).prose == first_scene.prose
    assert llm.counts() == {
        "scene_writing": 5,
        "prose_polishing": 5,
        "continuity_audit": 1,
    }


def test_persisted_raw_survives_process_exit_before_checkpoint_completion(
    render_book, monkeypatch
):
    run, renderer, ast, llm, _ = render_book
    original = renderer.vnext.save_checkpoint

    def interrupt(cp):
        if cp.phase == "pass4_scene" and cp.status == "COMPLETED":
            raise Crash()
        original(cp)

    with monkeypatch.context() as patch:
        patch.setattr(renderer.vnext, "save_checkpoint", interrupt)
        with pytest.raises(Crash):
            run()
    assert renderer.v2.get_scene_draft(ast.book_id, 1, 1).version == 1
    run()
    assert llm.counts()["scene_writing"] == 3


def test_old_render_with_committed_v2_and_matching_receipt_advances_without_model(
    render_book,
):
    from novel_forge.v2.models import ChapterArtifact
    from novel_forge.vnext import bootstrap_world_from_blueprint
    from novel_forge.vnext.lowering import (
        WriterTruthMask,
        chapter_ir_to_v2_plan_and_skeleton,
    )

    run, renderer, ast, llm, root = render_book
    bp = renderer.blueprint
    ch = ast.chapters[0]
    before = bootstrap_world_from_blueprint(bp)
    after = WorldReplayEngine.replay_volume(before, ast, bp).final_state
    director = DirectorState(book_id=bp.book_id, volume_no=1)
    previous = renderer._ledger(before, director)
    ledger = renderer._ledger(after, director)
    renderer.v2.save_ledger_snapshot(previous)
    mask = WriterTruthMask(bp, ch)
    plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(ch)
    old_hash = canonical_sha256(
        {
            "chapter": ch.model_dump(mode="json"),
            "before": previous.model_dump(mode="json", exclude={"volume_arc_goal"}),
            "after": ledger.model_dump(mode="json"),
            "writer_plan": mask.model(plan).model_dump(mode="json"),
            "writer_skeleton": mask.model(skeleton).model_dump(mode="json"),
            "style_sha256": None,
        }
    )
    scenes = {s.scene_no: f"既有第{s.scene_no}场" for s in ch.scenes}
    drafts = [
        renderer.v2.save_scene_draft(bp.book_id, 1, n, text)
        for n, text in scenes.items()
    ]
    text = "\n\n".join(scenes.values())
    artifact = ChapterArtifact(
        status="committed", raw_prose=text, polished_prose="# 第 1 章 潮线 1\n\n" + text
    )
    renderer.v2.commit_chapter(previous, ledger, artifact, expected_drafts=drafts)
    directory = root / "vnext_renders" / "vol01"
    directory.mkdir(parents=True)
    receipt = {
        "input_sha256": old_hash,
        "artifact": artifact.model_dump(mode="json"),
        "draft_versions": {d.scene_no: d.version for d in drafts},
        "scene_prose": scenes,
    }
    (directory / "ch01_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False), encoding="utf-8"
    )
    result = run()
    assert result.volume_ast.chapters[0].lifecycle == "RENDERED_PROSE"
    assert llm.calls == []
    assert renderer.v2.get_chapter_artifact(bp.book_id, 1) == artifact
    assert not (root / "training_shards").exists()


def test_rebuild_validates_stored_commit_without_replaying_current_blueprint(
    render_book, monkeypatch
):
    run, renderer, ast, llm, root = render_book
    run()
    initial_calls = llm.counts()
    path = root / "vnext_renders" / "vol01" / "ch01_final.md"
    final = path.read_bytes()
    path.unlink()

    def no_replay(*args, **kwargs):
        pytest.fail("an export rebuild cannot depend on a mutable blueprint replay")

    monkeypatch.setattr(WorldReplayEngine, "replay_volume", no_replay)
    run(rebuild_exports=True)
    assert path.read_bytes() == final
    assert llm.counts() == initial_calls


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_resume_after_pass1_promotion_reuses_daemon_and_verified_chapters(
    backend,
    request,
    tmp_path,
    tide_blueprint,
    make_event,
    monkeypatch,
):
    from uuid import uuid4
    from test_v33_volume_context_and_frontier import chapter, road, stores
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.vnext import DaemonProfile, VolumeCompiler
    from novel_forge.vnext import volume_compiler

    store, story = stores(backend, request, tmp_path)
    book = tide_blueprint.book_id = f"v33-promote-{uuid4().hex}"
    tide_blueprint.volumes[0].chapter_end = 2
    daemons = [
        DaemonProfile(
            daemon_id="observer", actor_id="CHAR-03", trigger_interval_chapters=1
        )
    ]
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass0_branch": [road(1, 1, 2).model_dump_json()],
            "vnext_pass1_chapter_ir": [chapter(i).model_dump_json() for i in (1, 2)],
            "vnext_daemon": [
                json.dumps(
                    {
                        "execute_at_chapter": 2,
                        "visibility": "COVERT_OFFSCREEN",
                        "rationale": "标记",
                        "observable_tell": "多了一道划痕",
                        "planned_events": [
                            make_event(
                                "PLANT_LATENT_CLUE",
                                {"clue_id": "longline:mark", "surface_desc": "划痕"},
                                chapter=2,
                            ).model_dump(mode="json")
                        ],
                    }
                )
            ],
        }
    )

    def interrupted(*args, **kwargs):
        raise OSError("review interrupted")

    compiler = VolumeCompiler(
        store, story, fake, tide_blueprint, tmp_path, daemons=daemons
    )
    with monkeypatch.context() as change:
        change.setattr(volume_compiler, "export_director_review", interrupted)
        with pytest.raises(OSError, match="review interrupted"):
            compiler.compile_volume(1, branches=1, run_pass2=False)
    assert store.get_volume_ast(book, 1).ast_revision == 1
    turns = store.list_daemon_turns(book, 1, 1)
    assert len(turns) == 1
    silent = FakeLLMClient()
    result = VolumeCompiler(
        store, story, silent, tide_blueprint, tmp_path, daemons=daemons
    ).compile_volume(1, branches=1, run_pass2=False, resume=True)
    assert not silent.calls
    assert result.volume_ast.ast_revision == 2
    assert result.world_state.latent_clues["longline:mark"].planted_chapter == 2
    assert store.list_daemon_turns(book, 1, 1) == turns


def test_external_v2_second_scene_is_polished_audited_and_restored_by_version(
    render_book, monkeypatch
):
    from novel_forge.vnext import rendering

    run, renderer, ast, llm, root = render_book
    with monkeypatch.context() as block_commit:
        block_commit.setattr(
            rendering,
            "commit_rendered_chapter",
            lambda *a, **k: (_ for _ in ()).throw(Crash()),
        )
        with pytest.raises(Crash):
            run()
        first_version = renderer.v2.get_scene_draft(ast.book_id, 1, 1)
        external_text = "柜角的独角珠交给了驿站票吏。"
        edit = renderer.v2.save_scene_draft(ast.book_id, 1, 2, external_text)
        before = len(llm.calls)
        with pytest.raises(Crash):
            run()
    delta = llm.calls[before:]
    assert [stage for stage, _, _ in delta] == [
        "prose_polishing",
        "scene_writing",
        "prose_polishing",
        "continuity_audit",
    ]
    assert external_text in delta[0][2]
    assert "验票2" in delta[0][2]
    second = renderer.v2.get_scene_draft(ast.book_id, 1, 2)
    assert second.prose in delta[1][2] and second.prose in delta[-1][2]
    assert renderer.v2.get_scene_draft(ast.book_id, 1, 1) == first_version
    spent = len(llm.calls)
    run()
    assert len(llm.calls) == spent
    manifest = renderer.vnext.get_volume_ast(ast.book_id, 1).roadmap["commit_manifest"][
        "1"
    ]["scenes"][1]
    assert manifest["draft_version"] == edit.version
    assert manifest["external_v2_source"] == {
        "version": edit.version,
        "prose_hash": sha256(external_text.encode()).hexdigest(),
    }
    pair = json.loads((root / "training_shards/vol01/ch01_s02.json").read_bytes())
    assert set(pair["quality_tags"]) >= {"external_v2_edit", "prose_polishing"}
    assert pair["writer_input"] == {"system": delta[0][1], "user": delta[0][2]}
    assert pair["generated_prose"] == second.prose
