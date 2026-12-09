from unittest.mock import Mock
from uuid import uuid4

import pytest

from novel_forge.vnext import (
    BackPatchEngine,
    BackPatchForeshadowingEdge,
    InMemoryVNextStore,
    PostgresVNextStore,
    VolumeAST,
    WorldReplayEngine,
)


def _engine(store=None):
    return BackPatchEngine(WorldReplayEngine(), store)


def test_t0_updates_ir_and_foreshadowing_but_rejects_emitted_events(
    slice2_volume, make_patch, make_event
):
    ast, base = slice2_volume()
    original = ast.model_dump_json()
    bad = make_patch(
        "noisy", events=[make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1})]
    )
    good = make_patch("inert")
    updated, report = _engine().apply_directives(ast, base, [good, bad])
    assert [item.status for item in report.results] == ["APPLIED", "REJECTED_CONFLICT"]
    assert (report.initial_ast_revision, report.final_ast_revision) == (1, 2)
    assert (report.applied_count, report.rejected_count) == (1, 1)
    chapter = updated.chapters[3]
    assert (chapter.lifecycle, chapter.ir_revision) == ("PATCHED_IR", 2)
    assert [item.patch_id for item in chapter.scenes[0].back_patch_directives] == [
        "inert"
    ]
    assert updated.foreshadowing_edges == [
        BackPatchForeshadowingEdge(
            patch_id="inert",
            target_chapter=4,
            origin_chapter=18,
        )
    ]
    assert report.final_replay_report.is_clean
    assert ast.model_dump_json() == original


def test_t1_plants_new_clue_and_prop_and_never_overwrites_base_or_earlier_patches(
    slice2_volume, make_patch, make_event
):
    ast, base = slice2_volume()
    seed = make_patch(
        "seed",
        target=6,
        origin=19,
        tier="T1_LATENT_ENTITY",
        events=[
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": "chalk", "surface_desc": "旧钥匙留下一圈粉痕"},
            ),
            make_event(
                "PLANT_LATENT_PROP",
                {"prop_id": "old-key", "name": "旧钥匙", "location": "洗盐码头"},
                seq=1,
            ),
        ],
    )
    initial_state = base.model_dump_json()
    updated, report = _engine().apply_directives(ast, base, [seed])
    assert report.applied_count == 1 and report.final_replay_report.is_clean
    assert updated.chapters[5].setup_ids_planted == ["chalk", "old-key"]
    scene = updated.chapters[5].scenes[0]
    assert [
        (event.chapter_no, event.scene_no, event.origin) for event in scene.events
    ] == [
        (6, 1, "BACK_PATCH"),
        (6, 1, "BACK_PATCH"),
    ]
    final = report.final_replay_report.final_state
    assert final.latent_clues["chalk"].planted_chapter == 6
    assert (
        final.props["old-key"].is_latent
        and final.props["old-key"].location == "洗盐码头"
    )
    before = updated.model_dump_json()
    bad = [
        make_patch(
            identity,
            target=7,
            origin=19,
            tier="T1_LATENT_ENTITY",
            events=[
                make_event(
                    "PLANT_LATENT_PROP",
                    {"prop_id": identity, "name": "替身", "location": "洗盐码头"},
                )
            ],
        )
        for identity in ("old-key", "PROP-SEAL", "chalk")
    ]
    rejected, audit = _engine().apply_directives(updated, base, bad)
    assert [item.status for item in audit.results] == ["REJECTED_CONFLICT"] * 3
    assert rejected.model_dump_json() == before == updated.model_dump_json()
    assert base.model_dump_json() == initial_state


def _causal_setup(slice2_volume, make_patch, make_event, downstream):
    moved = make_event(
        "TRANSFER_PROP",
        {
            "prop_id": "PROP-SEAL",
            "from_holder_id": "CHAR-01",
            "to_holder_id": "CHAR-03",
        },
        chapter=3,
        event_id="transfer",
    )
    events = {3: [moved]}
    for chapter in downstream:
        events[chapter] = [
            make_event(
                "MUTATE_RESOURCE",
                {"owner_id": "CHAR-01", "resource_key": "salt", "delta": 1},
                chapter=chapter,
                preconditions=["prop:PROP-SEAL.holder==CHAR-03"],
            )
        ]
    ast, base = slice2_volume(events=events)
    patch = make_patch(
        "rewire",
        target=3,
        origin=18,
        tier="T2_CAUSAL_REWIRE",
        events=[
            make_event(
                "TRANSFER_PROP",
                {
                    "prop_id": "PROP-SEAL",
                    "from_holder_id": "CHAR-01",
                    "to_holder_id": "CHAR-01",
                },
                event_id="transfer",
            ),
        ],
    )
    return ast, base, patch


def test_t2_zero_radius_replaces_the_target_event_in_place(
    slice2_volume, make_patch, make_event
):
    ast, base, patch = _causal_setup(slice2_volume, make_patch, make_event, [])
    reconciler = Mock()
    updated, batch = _engine().apply_directives(
        ast, base, [patch], reconciler=reconciler
    )
    reconciler.reconcile_chapters.assert_not_called()
    assert batch.results[0].status == "APPLIED"
    assert batch.results[0].affected_chapters == []
    (event,) = updated.chapters[2].scenes[0].events
    assert (event.event_id, event.origin) == ("transfer", "BACK_PATCH")
    assert (
        batch.final_replay_report.final_state.props["PROP-SEAL"].holder_id == "CHAR-01"
    )


def test_t2_reconciles_only_two_affected_chapters(
    slice2_volume, make_patch, make_event
):
    ast, base, patch = _causal_setup(slice2_volume, make_patch, make_event, [5, 8])
    reconciler = Mock()

    def rewrite(trial, affected, violations, world, blueprint):
        assert (affected, [v.chapter_no for v in violations]) == ([5, 8], [5, 8])
        assert world == base and blueprint is None
        edits = {
            chapter.chapter_no: chapter
            for chapter in trial.chapters
            if chapter.chapter_no in affected
        }
        for chapter in edits.values():
            chapter.scenes[0].events[0].preconditions = [
                "prop:PROP-SEAL.holder==CHAR-01"
            ]
        trial.chapters[0].title = "outside the repair scope"
        world.actors.clear()
        return edits

    reconciler.reconcile_chapters.side_effect = rewrite
    updated, batch = _engine().apply_directives(
        ast, base, [patch], reconciler=reconciler
    )
    reconciler.reconcile_chapters.assert_called_once()
    assert batch.results[0].status == "APPLIED" and batch.results[
        0
    ].affected_chapters == [5, 8]
    assert batch.final_replay_report.is_clean
    assert [c.chapter_no for c in updated.chapters if c.lifecycle == "PATCHED_IR"] == [
        3,
        5,
        8,
    ]
    assert updated.chapters[0] == ast.chapters[0] and base.actors


def test_t2_over_radius_is_rejected_without_reconcile(
    slice2_volume, make_patch, make_event
):
    ast, base, patch = _causal_setup(slice2_volume, make_patch, make_event, [5, 8, 11])
    before = ast.model_dump_json()
    reconciler = Mock()
    updated, report = _engine().apply_directives(
        ast, base, [patch], reconciler=reconciler
    )
    (attempt,) = report.results
    assert attempt.status == "REJECTED_BLAST_RADIUS"
    assert attempt.affected_chapters == [5, 8, 11]
    assert (
        "波及 3 章" in attempt.downgrade_suggestion
        and "第 17 章" in attempt.downgrade_suggestion
    )
    assert before == updated.model_dump_json() == ast.model_dump_json()
    assert updated.ast_revision == 1 and report.final_replay_report.is_clean
    reconciler.reconcile_chapters.assert_not_called()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("absent", "DOWNGRADED"),
        ("scope", "REJECTED_RECONCILE_FAILED"),
        ("no-fix", "REJECTED_RECONCILE_FAILED"),
        ("locked", "REJECTED_IMMUTABLE"),
    ],
)
def test_t2_does_not_apply_without_a_valid_local_repair(
    slice2_volume, make_patch, make_event, case, expected
):
    ast, base, patch = _causal_setup(slice2_volume, make_patch, make_event, [5])
    reconciler = None if case == "absent" else Mock()
    if case == "scope":
        reconciler.reconcile_chapters.return_value = {1: ast.chapters[0]}
    if case == "no-fix":
        reconciler.reconcile_chapters.return_value = {5: ast.chapters[4]}
    if case == "locked":
        ast.chapters[4].lifecycle = "LOCKED_IR"
    before = ast.model_dump_json()
    updated, report = _engine().apply_directives(
        ast, base, [patch], reconciler=reconciler
    )
    assert report.results[0].status == expected and updated.model_dump_json() == before
    if case == "locked":
        reconciler.reconcile_chapters.assert_not_called()


def test_patch_preflight_rejects_quota_immunity_direction_scene_and_duplicate(
    slice2_volume, make_patch
):
    ast, base = slice2_volume()
    ast.chapters[1].lifecycle = "LOCKED_IR"
    ast.chapters[2].lifecycle = "RENDERED_PROSE"
    ast.chapters[4].lifecycle = "PUBLISHED_FROZEN"
    patches = [
        make_patch("one"),
        make_patch("one"),
        make_patch("two"),
        make_patch("three"),
        make_patch("locked", target=2),
        make_patch("rendered", target=3),
        make_patch("frozen", target=5),
        make_patch("forward", origin=4),
        make_patch("unknown-scene", scene=2),
        make_patch("outside-volume", origin=21),
    ]
    updated, report = _engine().apply_directives(ast, base, patches)
    assert [item.status for item in report.results] == [
        "APPLIED",
        "REJECTED_CONFLICT",
        "APPLIED",
        "REJECTED_QUOTA",
        *["REJECTED_IMMUTABLE"] * 3,
        *["REJECTED_INVALID_TARGET"] * 3,
    ]
    assert updated.ast_revision == 2 and updated.chapters[3].ir_revision == 3


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_attempts_and_successor_rollback_together(
    slice2_volume, make_patch, request, backend, monkeypatch
):
    ast, base = slice2_volume(book_id=f"slice2-rollback-{uuid4().hex}")
    store = (
        InMemoryVNextStore()
        if backend == "memory"
        else PostgresVNextStore(request.getfixturevalue("postgres_dsn"))
    )
    store.ensure_schema()
    store.save_volume_compilation(ast)
    save = store.save_back_patch

    def after_write(*args):
        save(*args)
        raise RuntimeError("audit interruption")

    monkeypatch.setattr(store, "save_back_patch", after_write)
    with pytest.raises(RuntimeError, match="audit interruption"):
        _engine(store).apply_directives(ast, base, [make_patch("interrupted")])
    assert store.get_volume_ast(ast.book_id, ast.volume_no) == ast
    assert store.list_back_patches(ast.book_id, ast.volume_no, 2) == []
    assert VolumeAST.model_validate(ast.model_dump()) == ast
