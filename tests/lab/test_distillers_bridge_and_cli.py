import json

import pytest

from novel_forge.lab import (
    CleanlinessViolationError,
    CraftCatalog,
    DomainDistiller,
    NovelDistiller,
    export_dpo_dataset,
    export_sft_dataset,
    parse_corpus,
    query_domain_mechanisms,
    query_pacing_templates,
)
from novel_forge.lab import cli
from novel_forge.v2.llm_port import FakeLLMClient, _model_override, provider_for_stage

_NAME = "林寒舟"
_SOURCE_LINE = "高塔顶端悬垂的风铃映着暗红天幕"


def _source(tmp_path, count=1):
    source = tmp_path / "corpus.txt"
    source.write_text(
        "\n".join(
            f"第{n}章 资料\n{_NAME}在公署摊开纸张。{_SOURCE_LINE}。"
            for n in range(1, count + 1)
        ),
        encoding="utf-8",
    )
    return source


def _domain_reply(**updates):
    node = {
        "node_id": "draft-1",
        "domain": "仓运",
        "title": "按湿度分仓",
        "invariant": "高湿批次持续释放水汽",
        "bottleneck": "干燥位不足且出货时点固定",
        "naive_failure": "封住所有气孔会使凝水反落袋口",
        "expert_leverage": "分出湿货先行通风，再用干货腾出复检位置",
        "jargon_terms": ["验湿", "翻袋"],
        "anti_infodump_note": "让值守者先割开外包，展示代价。",
        "tags": ["调度", "时限"],
        **updates,
    }
    return json.dumps({"nodes": [node]}, ensure_ascii=False)


def _novel_reply(chapter=1, **updates):
    beat = {
        "chapter_index": chapter,
        "chapter_mode": "setup" if chapter == 1 else "volume_climax",
        "suppression_level": 2,
        "antagonist_pressure": 3,
        "payoff_tier": "none" if chapter == 1 else "grand_payoff",
        "hook_type": "转场" if chapter == 2 else "局势升级",
        "summary_abstract": "限额被收紧，引发资源调配冲突。",
    }
    scene = {
        "scene_no": 1,
        "abstract_goal": "取回核查资格",
        "abstract_obstacle": "主管扣住许可",
        "abstract_turn": "追回独立证据，迫使对手改口",
        "blocking_pattern": "主角横移到交接点",
        "emotion_shift": "紧张转为主动",
        "craft_ids": ["attention-relay", "unlisted-method"],
        "candidate_new_crafts": ["candidate-mechanism"],
        **updates,
    }
    return json.dumps({"pacing_beat": beat, "scenes": [scene]}, ensure_ascii=False)


def _training_archive(tmp_path):
    path = tmp_path / "training_pairs.jsonl"
    pair = {
        "book_id": "book-001",
        "volume_no": 1,
        "chapter_no": 1,
        "scene_no": 1,
        "scene_ir_json": {"goal": "核复账目"},
        "world_slice_summary": "库房晚间封闭",
        "generated_prose": "他关上门。",
        "human_edited_prose": "他合紧门闩。",
        "quality_tags": ["continuity-clean"],
    }
    path.write_text(
        json.dumps(pair, ensure_ascii=False)
        + "\n"
        + json.dumps(
            {**pair, "scene_no": 2, "human_edited_prose": "  "}, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_catalog_uses_native_ids_and_protects_entries():
    catalog = CraftCatalog()
    assert len(catalog.list_families()) == 16 and len(catalog.all_ids()) == 43
    assert catalog.get("attention-relay")["family"] == "ATTENTION"
    catalog.get("attention-relay")["name"] = "mutated"
    assert catalog.get("attention-relay")["name"] == "注意力因由接力"
    assert catalog.filter_by_family("attention")
    assert "attention-relay: 注意力因由接力/" in catalog.render_compact_index()


def test_domain_rewrites_collision_deduplicates_nodes_and_is_searchable(tmp_path):
    chapters = parse_corpus(_source(tmp_path, 2))
    fake = FakeLLMClient(
        responses_by_stage={
            "lab_distill_domain": [
                _domain_reply(invariant=_SOURCE_LINE),
                _domain_reply(),
                _domain_reply(title="按湿度 分仓"),
            ]
        }
    )
    graph = DomainDistiller(fake).distill(
        chapters, "仓运", "教程", tmp_path, forbidden_names=[_NAME]
    )
    assert len(graph.nodes) == 1 and graph.cleanliness_report.passed
    assert all(call[2:] == (0.25, True, "lab_distill_domain") for call in fake.calls)
    assert '"leaked_spans":["高塔顶端悬垂的风铃映"' in fake.calls[1][1]
    path = tmp_path / "domains" / "仓运" / f"{graph.graph_id}.json"
    assert _SOURCE_LINE not in path.read_text(encoding="utf-8")
    assert (
        query_domain_mechanisms(tmp_path, "仓运", tags=["时限"], keyword="凝水")
        == graph.nodes
    )
    assert query_domain_mechanisms(tmp_path, "仓运", tags=["无"]) == []
    dirty = graph.model_dump(mode="json")
    dirty["cleanliness_report"]["passed"] = False
    (path.parent / "another.json").write_text(
        json.dumps(dirty, ensure_ascii=False), encoding="utf-8"
    )
    (path.parent / "invalid.json").write_text("{}", encoding="utf-8")
    assert query_domain_mechanisms(tmp_path, "仓运", limit=8) == graph.nodes


def test_domain_rejects_six_jargon_terms_without_storing(tmp_path):
    fake = FakeLLMClient(
        [_domain_reply(jargon_terms=["甲", "乙", "丙", "丁", "戊", "己"])]
    )
    with pytest.raises(ValueError, match="jargon_terms"):
        DomainDistiller(fake).distill(
            parse_corpus(_source(tmp_path)), "仓运", "教程", tmp_path
        )
    assert not (tmp_path / "domains").exists()


def test_novel_retries_names_and_preserves_unlisted_crafts(tmp_path):
    chapters = parse_corpus(_source(tmp_path, 2))
    fake = FakeLLMClient(
        responses_by_stage={
            "lab_distill_novel": [
                _novel_reply(abstract_turn=f"{_NAME}取回许可"),
                _novel_reply(),
                _novel_reply(2),
            ]
        }
    )
    bundle = NovelDistiller(fake).distill(
        chapters, ["经营", "经营"], tmp_path, forbidden_names=[_NAME]
    )
    assert f'"leaked_proper_nouns":["{_NAME}"]' in fake.calls[1][1]
    assert "attention-relay: 注意力因由接力" in fake.calls[0][1]
    scene = bundle.chapters[0].scenes[0]
    assert scene.craft_ids == ["attention-relay"]
    assert scene.candidate_new_crafts == ["unlisted-method", "candidate-mechanism"]
    assert bundle.craft_frequency == {"attention-relay": 2}
    assert bundle.pacing_template.golden_three_conflict_density == 1.0
    assert bundle.pacing_template.suppression_to_payoff_ratio == 2
    assert bundle.pacing_template.map_switch_signals == ["转场"]
    assert bundle.pacing_template.climax_settlement_pattern.startswith("第 2 章")
    path = tmp_path / "novels" / f"{bundle.bundle_id}.json"
    assert _NAME not in path.read_text(encoding="utf-8")
    dirty = bundle.model_dump(mode="json")
    dirty["cleanliness_report"]["passed"] = False
    (path.parent / "dirty.json").write_text(
        json.dumps(dirty, ensure_ascii=False), encoding="utf-8"
    )
    assert query_pacing_templates(tmp_path, "经营") == [bundle.pacing_template]
    assert query_pacing_templates(tmp_path, "探案") == []


@pytest.mark.parametrize("distiller", ["domain", "novel"])
def test_second_leak_aborts_entire_export(tmp_path, distiller):
    chapters = parse_corpus(_source(tmp_path, 2))
    if distiller == "domain":
        fake = FakeLLMClient(
            [_domain_reply(), *[_domain_reply(expert_leverage=_NAME)] * 2]
        )
        pipeline = DomainDistiller(fake)
        arguments = (chapters, "仓运", "教程", tmp_path)
    else:
        fake = FakeLLMClient(
            [_novel_reply(), *[_novel_reply(2, candidate_new_crafts=[_NAME])] * 2]
        )
        pipeline = NovelDistiller(fake)
        arguments = (chapters, ["经营"], tmp_path)
    with pytest.raises(CleanlinessViolationError) as raised:
        pipeline.distill(*arguments, forbidden_names=[_NAME], max_rewrites=8)
    assert raised.value.report.leaked_proper_nouns == [_NAME]
    assert len(fake.calls) == 3
    assert not list(tmp_path.rglob("*.json"))


def test_sft_dpo_export_uses_vnext_wire_format_and_is_atomic(tmp_path):
    source = _training_archive(tmp_path)
    sft = tmp_path / "sft.jsonl"
    dpo = tmp_path / "dpo.jsonl"
    assert export_sft_dataset(source, sft) == 2
    assert _rows(sft)[0]["messages"][-1] == {
        "role": "assistant",
        "content": "他合紧门闩。",
    }
    assert _rows(sft)[1]["messages"][-1]["content"] == "他关上门。"
    assert export_sft_dataset(source, sft, only_human_edited=True) == 1
    assert export_dpo_dataset(source, dpo) == 1
    assert _rows(dpo)[0]["chosen"] == "他合紧门闩。"
    assert _rows(dpo)[0]["rejected"] == "他关上门。"
    assert "核复账目" in _rows(dpo)[0]["prompt"]
    prior = sft.read_bytes()
    with source.open("a", encoding="utf-8") as stream:
        stream.write("{invalid}")
    with pytest.raises(ValueError, match="line 3"):
        export_sft_dataset(source, sft)
    assert sft.read_bytes() == prior
    with pytest.raises(ValueError, match="must differ"):
        export_sft_dataset(source, source)


def test_all_six_cli_commands(tmp_path, capsys, monkeypatch):
    source = _source(tmp_path)
    target = tmp_path / "lab"
    fake = FakeLLMClient(
        responses_by_stage={
            "lab_distill_domain": [_domain_reply()],
            "lab_distill_novel": [_novel_reply()],
        }
    )
    monkeypatch.setattr(cli, "_provider", lambda: fake)
    assert (
        cli.main(
            [
                "parse",
                str(source),
                "--output",
                str(tmp_path / "raw"),
                "--start-chapter",
                "1",
                "--max-chapters",
                "1",
            ]
        )
        == 0
    )
    assert len(_rows(tmp_path / "raw" / "chapters.jsonl")) == 1
    assert cli.main(["inspect-catalog"]) == 0
    assert "16 个家族，43 项技法" in capsys.readouterr().out
    assert cli.main(["inspect-catalog", "--family", "ATTENTION"]) == 0
    assert "attention-relay" in capsys.readouterr().out
    assert (
        cli.main(
            [
                "distill-domain",
                str(source),
                "--domain",
                "仓运",
                "--lab-dir",
                str(target),
                "--title",
                "教程",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "distill-novel",
                str(source),
                "--genre",
                "经营",
                "--lab-dir",
                str(target),
                "--forbidden-names",
                _NAME,
            ]
        )
        == 0
    )
    asset = next((target / "novels").glob("*.json"))
    assert (
        cli.main(
            [
                "verify-cleanliness",
                str(asset),
                "--source",
                str(source),
                "--forbidden-names",
                _NAME,
            ]
        )
        == 0
    )
    raw_asset = tmp_path / "dirty.json"
    raw_asset.write_text(
        json.dumps({"summary": _SOURCE_LINE}, ensure_ascii=False), encoding="utf-8"
    )
    assert (
        cli.main(["verify-cleanliness", str(raw_asset), "--source", str(source)]) == 1
    )
    assert (
        cli.main(
            [
                "export-sft",
                str(_training_archive(tmp_path)),
                "--output",
                str(tmp_path / "sft.jsonl"),
                "--only-human-edited",
            ]
        )
        == 0
    )
    assert len(_rows(tmp_path / "sft.jsonl")) == 1
    assert len(fake.calls) == 2


@pytest.mark.parametrize("stage", ["lab_distill_domain", "lab_distill_novel"])
def test_lab_stage_model_fallback(monkeypatch, stage):
    chain = [
        "NOVEL_FORGE_LAB_MODEL",
        "NOVEL_FORGE_VNEXT_DIRECTOR_MODEL",
        "NOVEL_FORGE_V2_PLANNER_MODEL",
        "NOVEL_FORGE_V2_DEFAULT_MODEL",
    ]
    for index, key in enumerate(chain):
        monkeypatch.setenv(key, f"model-{index}")
    monkeypatch.setenv("NOVEL_FORGE_PLANNING_PROVIDER", "deepseek")
    monkeypatch.setenv("NOVEL_FORGE_MODEL_PROVIDER", "openai")
    assert provider_for_stage(stage) == "deepseek"
    for index, key in enumerate(chain):
        assert _model_override(stage) == f"model-{index}"
        monkeypatch.delenv(key)
