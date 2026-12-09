import io
import json
import re
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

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
from novel_forge.v2._providers import local as local_provider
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
    monkeypatch.setattr(cli, "_provider", lambda _lab_dir, _max_requests: fake)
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


@pytest.fixture
def mock_native_lab_http(monkeypatch):
    for key, value in {
        "NOVEL_FORGE_ENVIRONMENT": "development",
        "NOVEL_FORGE_MODEL_PROVIDER": "deepseek",
        "NOVEL_FORGE_PLANNING_PROVIDER": "deepseek",
        "NOVEL_FORGE_LAB_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "lab-test-credential-that-must-not-be-written",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("NOVEL_FORGE_NO_MODEL_DISPATCH", "NOVEL_FORGE_V2_REQUEST_BINDER"):
        monkeypatch.delenv(key, raising=False)

    def install(replies):
        requests = []

        def open_request(request, *, timeout):
            assert request.full_url == "https://api.deepseek.com/chat/completions"
            assert (
                request.get_header("Authorization")
                == "Bearer lab-test-credential-that-must-not-be-written"
            )
            payload = json.loads(request.data)
            requests.append(payload)
            assert payload["response_format"] == {"type": "json_object"}
            assert any(
                re.search(r"\bjson\b", item["content"], re.I)
                for item in payload["messages"]
            )
            answer = replies[len(requests) - 1]
            if isinstance(answer, Exception):
                raise answer
            response = {
                "id": f"lab-test-response-{len(requests)}",
                "model": "deepseek-flash",
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 76,
                    "completion_tokens": 24,
                    "total_tokens": 100,
                },
            }
            return io.BytesIO(json.dumps(response, ensure_ascii=False).encode("utf-8"))

        monkeypatch.setattr(
            local_provider,
            "build_opener",
            lambda *_handlers: SimpleNamespace(open=open_request),
        )
        return requests

    return install


@pytest.mark.parametrize("mode", ["domain", "novel"])
def test_native_cli_uses_metadata_only_trace_for_each_completion(
    tmp_path,
    capsys,
    mock_native_lab_http,
    mode,
):
    source = _source(tmp_path)
    lab_dir = tmp_path / "lab"
    if mode == "domain":
        answers = [_domain_reply()]
        flags = ["--domain", "仓运", "--title", "教程"]
    else:
        answers = [_novel_reply(abstract_turn=f"{_NAME}辨认物证"), _novel_reply()]
        flags = ["--genre", "经营"]
    requests = mock_native_lab_http(answers)
    assert (
        cli.main(
            [
                f"distill-{mode}",
                str(source),
                "--lab-dir",
                str(lab_dir),
                "--forbidden-names",
                _NAME,
                *flags,
            ]
        )
        == 0
    )
    asset = Path(capsys.readouterr().out.strip())
    assert asset.is_file()
    assert len(requests) == len(answers)
    (trace,) = (lab_dir / "traces").glob("*.jsonl")
    rows = _rows(trace)
    assert [row["span_id"] for row in rows] == ["intent", "call"] * len(answers)
    assert [row["call_no"] for row in rows] == [
        n for n in range(1, len(answers) + 1) for _ in range(2)
    ]
    completions = rows[1::2]
    assert len({row["trace_id"] for row in completions}) == len(answers)
    for row, request, answer in zip(completions, requests, answers, strict=True):
        assert row["stage"] == f"lab_distill_{mode}"
        assert row["provider"] == "deepseek" and row["model"] == "deepseek-flash"
        assert (row["prompt_tokens"], row["completion_tokens"]) == (76, 24)
        assert row["request_sent"] is True and row["outcome"] == "success"
        assert (
            row["user_sha256"]
            == "sha256:"
            + sha256(request["messages"][1]["content"].encode()).hexdigest()
        )
        assert row["output_sha256"] == "sha256:" + sha256(answer.encode()).hexdigest()
    if mode == "novel":
        assert _NAME in requests[1]["messages"][1]["content"]
    retained = trace.read_text(encoding="utf-8")
    assert all(
        secret not in retained
        for secret in (
            _NAME,
            _SOURCE_LINE,
            "lab-test-credential-that-must-not-be-written",
            "追回独立证据",
            "高湿批次持续释放水汽",
        )
    )
    assert not any(
        {"prompt", "response", "messages", "evidence"} & row.keys() for row in rows
    )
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
    assert _rows(trace) == rows


def test_failed_native_cli_call_records_error_type_without_raw_response(
    tmp_path,
    capsys,
    mock_native_lab_http,
):
    source = _source(tmp_path)
    lab_dir = tmp_path / "lab"
    raw = f"provider rejected source: {_NAME} {_SOURCE_LINE}"
    requests = mock_native_lab_http([OSError(raw)])
    assert (
        cli.main(
            [
                "distill-novel",
                str(source),
                "--genre",
                "经营",
                "--lab-dir",
                str(lab_dir),
            ]
        )
        == 1
    )
    assert len(requests) == 1 and not (lab_dir / "novels").exists()
    assert raw not in capsys.readouterr().err
    (trace,) = (lab_dir / "traces").glob("*.jsonl")
    intent, failed = _rows(trace)
    assert intent["trace_id"] == failed["trace_id"]
    assert failed["outcome"] == "error" and failed["error_type"] == "OSError"
    assert failed["request_sent"] is None and failed["reconciliation_required"] is True
    assert "output_sha256" not in failed
    assert _NAME not in trace.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["cleanliness", "temperature"])
def test_native_max_requests_blocks_both_provider_retry_paths(
    tmp_path,
    mock_native_lab_http,
    failure,
):
    source = _source(tmp_path)
    target = tmp_path / "lab"
    reply = (
        _novel_reply(abstract_turn=f"{_NAME}辨认物证")
        if failure == "cleanliness"
        else HTTPError(
            "https://api.deepseek.com/chat/completions",
            400,
            "bad request",
            None,
            io.BytesIO(b'{"error":{"param":"temperature","code":"unsupported_value"}}'),
        )
    )
    requests = mock_native_lab_http([reply])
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
                "--max-requests",
                "1",
            ]
        )
        == 1
    )
    assert len(requests) == 1 and not (target / "novels").exists()
    (trace,) = (target / "traces").glob("*.jsonl")
    spans = [row["span_id"] for row in _rows(trace)]
    assert spans == (
        ["intent", "call"]
        if failure == "cleanliness"
        else ["intent", "temperature_rejected", "call"]
    )


def test_native_max_requests_help_and_rejects_nonpositive_values(capsys):
    for command, flags in (
        ("distill-domain", ["--domain", "仓运"]),
        ("distill-novel", ["--genre", "经营"]),
    ):
        with pytest.raises(SystemExit) as help_exit:
            cli.main([command, "--help"])
        assert help_exit.value.code == 0
        assert "--max-requests" in capsys.readouterr().out
        for bad in ("0", "-1"):
            with pytest.raises(SystemExit) as invalid_exit:
                cli.main(
                    [
                        command,
                        "unused.txt",
                        "--lab-dir",
                        "unused",
                        "--max-requests",
                        bad,
                        *flags,
                    ]
                )
            assert invalid_exit.value.code == 2
            assert "必须是正整数" in capsys.readouterr().err


def test_native_max_requests_allows_one_clean_completion(
    tmp_path, mock_native_lab_http
):
    source = _source(tmp_path)
    target = tmp_path / "lab"
    requests = mock_native_lab_http([_domain_reply()])
    assert (
        cli.main(
            [
                "distill-domain",
                str(source),
                "--lab-dir",
                str(target),
                "--domain",
                "仓运",
                "--max-requests",
                "1",
            ]
        )
        == 0
    )
    assert len(requests) == 1
    (trace,) = (target / "traces").glob("*.jsonl")
    assert [row["span_id"] for row in _rows(trace)] == ["intent", "call"]
    assert len(query_domain_mechanisms(target, domain="仓运")) == 1


def test_sft_from_v2_shard_uses_only_writer_visible_input(tmp_path):
    source = _training_archive(tmp_path)
    record = _rows(source)[0]
    from novel_forge.vnext.models import canonical_sha256

    visible = {"system": "写手", "user": "码头"}
    scene_ir = {"private": "审计密文"}
    record.update(
        schema_version=2,
        entry_state_hash="1" * 64,
        writer_input_hash=canonical_sha256(visible),
        scene_contract_hash=canonical_sha256(scene_ir),
        commit_manifest_hash="4" * 64,
        writer_input=visible,
        scene_ir_json=scene_ir,
    )
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    target = tmp_path / "dataset.jsonl"
    assert export_sft_dataset(source, target) == 1
    assert [item["content"] for item in _rows(target)[0]["messages"][:2]] == [
        "写手",
        "码头",
    ]
    assert "审计密文" not in target.read_text(encoding="utf-8")
    assert export_dpo_dataset(source, target) == 1
    assert _rows(target)[0]["prompt"] == "写手\n\n码头"
    assert "审计密文" not in target.read_text(encoding="utf-8")
    record["writer_input"]["user"] = "被替换的输入"
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid training pair"):
        export_sft_dataset(source, target)
