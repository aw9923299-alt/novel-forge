import json
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

from novel_forge.v2 import InMemoryStoryStore
from novel_forge.v2._providers.local import build_local_provider
from novel_forge.v2.llm_port import ExistingProviderLLMAdapter, provider_for_stage


def test_director_stages_use_standalone_chat_and_model_fallback(monkeypatch):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.setenv("NOVEL_FORGE_NO_MODEL_DISPATCH", "0")
    monkeypatch.setenv("NOVEL_FORGE_PLANNING_PROVIDER", "openai")
    monkeypatch.setenv("NOVEL_FORGE_MODEL_PROVIDER", "deepseek")
    monkeypatch.setenv("NOVEL_FORGE_VNEXT_DIRECTOR_MODEL", "director-model")
    monkeypatch.setenv("NOVEL_FORGE_V2_PLANNER_MODEL", "planner-model")
    monkeypatch.setenv("NOVEL_FORGE_V2_DEFAULT_MODEL", "default-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    for key in ("NOVEL_FORGE_V2_MAX_TOKENS", "NOVEL_FORGE_V2_REQUEST_BINDER"):
        monkeypatch.delenv(key, raising=False)

    def receipt(model):
        return {
            "id": "fixture",
            "model": model,
            "usage": {"prompt_tokens": 8, "completion_tokens": 3},
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"directives":[]}'}}
            ],
        }

    def deepseek_http(request, *, timeout):
        assert request.full_url == "https://api.deepseek.com/chat/completions"
        assert request.get_method() == "POST" and timeout == 30
        payload = json.loads(request.data)
        assert payload["model"] == "director-model"
        assert payload["response_format"] == {"type": "json_object"}
        return BytesIO(json.dumps(receipt(payload["model"])).encode())

    def openai_http(**payload):
        assert payload["model"] in {"planner-model", "default-model"}
        assert payload["messages"][-1] == {"role": "user", "content": "user"}
        assert payload["response_format"] == {"type": "json_object"}
        return SimpleNamespace(model_dump=lambda: receipt(payload["model"]))

    sdk_create = Mock(side_effect=openai_http)
    sdk = Mock(
        return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=sdk_create))
        )
    )
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=sdk))
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(Timeout=Mock()))
    deepseek = build_local_provider("deepseek")
    monkeypatch.setattr(deepseek, "_transport", deepseek_http)
    openai = build_local_provider("openai")
    sdk.assert_called_once_with(api_key="fixture", max_retries=0)
    store = InMemoryStoryStore()
    assert provider_for_stage("vnext_back_patch") == "openai"

    for provider, key, stage, model in (
        (deepseek, None, "vnext_back_patch", "director-model"),
        (
            openai,
            "NOVEL_FORGE_VNEXT_DIRECTOR_MODEL",
            "vnext_reconcile",
            "planner-model",
        ),
        (openai, "NOVEL_FORGE_V2_PLANNER_MODEL", "vnext_back_patch", "default-model"),
    ):
        if key:
            monkeypatch.delenv(key)
        client = ExistingProviderLLMAdapter(
            provider, store=store, book_id="patch-test", chapter_no=1
        )
        response = client.complete(
            "system", "user", temperature=0.3, json_mode=True, stage=stage
        )
        assert response.text == '{"directives":[]}'
        assert (response.model, response.prompt_tokens, response.completion_tokens) == (
            model,
            8,
            3,
        )
    assert sdk_create.call_count == 2
