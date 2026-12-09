import os

import psycopg
import pytest

from novel_forge.v2.models import BookBlueprint
from novel_forge.vnext import (
    BackPatchDirective,
    ChapterIR,
    SceneIR,
    VolumeAST,
    WorldEvent,
    bootstrap_world_from_blueprint,
)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "postgres: requires a disposable PostgreSQL database"
    )


@pytest.fixture(scope="module")
def postgres_dsn():
    dsn = os.environ.get("NOVEL_FORGE_DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("NOVEL_FORGE_DATABASE_URL is not configured for PostgreSQL tests")
    with psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=5,
        options="-c default_transaction_read_only=on",
    ) as db:
        name, readonly = db.execute(
            "SELECT current_database(), current_setting('transaction_read_only')"
        ).fetchone()
    if not name.endswith("_test") or readonly != "on":
        pytest.fail(
            "V-Next database tests require a verified database with an _test suffix"
        )
    return dsn


@pytest.fixture
def tide_blueprint():
    return BookBlueprint.model_validate(
        {
            "book_id": "tide-ledger",
            "title": "沉潮账簿",
            "theme": {
                "thematic_question": "守约与救人孰轻孰重？",
                "opposing_answers": ["守账", "开闸"],
                "value_conflicts": [],
            },
            "world_rules": [
                {
                    "rule_id": "R1",
                    "rule": "逆潮不能开闸",
                    "cost": "铜扣销蚀",
                    "exception": "红缆可过闸",
                }
            ],
            "characters": [
                {
                    "char_id": identity,
                    "name": name,
                    "role": role,
                    "voice_anchors": ["先说潮位"],
                    "desire": "追回潮册",
                    "need": "放下身份执念",
                    "false_belief": "盖印便能保住灯塔",
                    "arc_direction": "交出旧册",
                    "initial_location": "洗盐码头",
                    "initial_resources": ["红缆"] if identity == "CHAR-01" else [],
                    "initial_relationships": {"盐帮": "欠债"}
                    if identity == "CHAR-01"
                    else {},
                }
                for identity, name, role in (
                    ("CHAR-01", "陈潮", "校潮员"),
                    ("CHAR-03", "魏岬", "盐帮掌事"),
                )
            ],
            "key_props": [
                {
                    "prop_id": "PROP-SEAL",
                    "name": "残缺铜印",
                    "holder_id": "CHAR-01",
                    "condition": "缺东北角",
                }
            ],
            "ground_truths": [
                {
                    "truth_id": "GT-01",
                    "truth": "盐帮旧册藏在淤塞潮井",
                    "reveal_window_start": 5,
                    "reveal_window_end": 20,
                },
                {
                    "truth_id": "GT-03",
                    "truth": "陈潮持有断闸账底的第三联",
                    "reveal_window_start": 20,
                    "reveal_window_end": 25,
                },
            ],
            "initial_genre_facets": {
                "world_clock": {
                    "calendar_label": "潮历",
                    "current_date": "盐月初三",
                    "elapsed_days": 3,
                    "protagonist_age": 23,
                },
                "progression": {
                    "CHAR-01": {
                        "entity_id": "CHAR-01",
                        "realm_or_rank": "小校",
                        "abilities_or_cards": ["听潮"],
                        "numeric_resources": {"salt": 4.5},
                    }
                },
                "factions": {
                    "盐帮": {
                        "faction_id": "盐帮",
                        "name": "盐帮",
                        "region": "北港",
                        "stance_to_protagonist": "敌对",
                        "power_summary": "三艘盐舢板",
                    }
                },
                "payoff_bank": {
                    "payoff-1": {"debt_id": "payoff-1", "setup_description": "铜印缺口"}
                },
            },
            "volumes": [
                {
                    "volume_no": 1,
                    "title": "断闸",
                    "chapter_start": 1,
                    "chapter_end": 25,
                    "volume_goal": "找回潮册",
                    "turning_points": ["铜扣断裂"],
                }
            ],
            "arcs": [],
        }
    )


@pytest.fixture
def make_event():
    def make(op, payload, *, chapter=1, seq=0, **fields):
        return WorldEvent(
            event_id=fields.pop("event_id", f"event-{chapter}-{seq}"),
            chapter_no=chapter,
            seq_in_chapter=seq,
            origin=fields.pop("origin", "ON_SCREEN"),
            op=op,
            payload=payload,
            **fields,
        )

    return make


@pytest.fixture
def make_patch():
    def make(
        identity,
        *,
        target=4,
        origin=18,
        scene=1,
        tier="T0_INERT",
        events=(),
        setup_ids=(),
    ):
        return BackPatchDirective(
            patch_id=identity,
            target_chapter=target,
            origin_chapter=origin,
            target_scene_no=scene,
            tier=tier,
            emitted_events=list(events),
            rationale="陈潮发现柜沿一道旧划痕。",
            setup_ids=list(setup_ids),
        )

    return make


@pytest.fixture
def slice2_volume(tide_blueprint):
    def make(count=20, *, events=None, book_id=None):
        base = bootstrap_world_from_blueprint(tide_blueprint)
        if book_id is not None:
            base.book_id = book_id
        chapters = [
            ChapterIR(
                chapter_no=number,
                title=f"潮线 {number}",
                scenes=[
                    SceneIR(
                        scene_no=1,
                        pov_char_id="CHAR-01",
                        cast_ids=["CHAR-01", "CHAR-03"],
                        location="洗盐码头",
                        exit_state="潮尺压住绳头",
                        key_dialogue=["潮窗快关了。"],
                        events=(events or {}).get(number, []),
                    )
                ],
            )
            for number in range(1, count + 1)
        ]
        return VolumeAST(book_id=base.book_id, volume_no=1, chapters=chapters), base

    return make
