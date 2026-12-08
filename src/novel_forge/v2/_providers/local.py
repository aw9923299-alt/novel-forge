"""SECURITY: Standalone transports submit without retries or DeepSeek redirects."""

import http.client
import os
from dataclasses import dataclass
from enum import StrEnum
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener


class RuntimeEnvironment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    VALIDATION = "validation"
    PRODUCTION = "production"

    @classmethod
    def current(cls) -> "RuntimeEnvironment":
        value = os.environ.get("NOVEL_FORGE_ENVIRONMENT", "development").strip().lower()
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(
                f"environment {value!r} must be development, test, validation, or production"
            ) from exc

    @property
    def controlled(self) -> bool:
        return self in {self.VALIDATION, self.PRODUCTION}


def process_dispatch_suspended() -> bool:
    value = os.environ.get("NOVEL_FORGE_NO_MODEL_DISPATCH", "").strip().lower()
    return value not in {"", "0", "false", "no", "off"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _GenerationHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        self.sock.settimeout(None)


class _GenerationHTTPSHandler(HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_GenerationHTTPSConnection, request, context=self._context)


class LocalDeepSeek:
    provider = "deepseek"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._transport = build_opener(_NoRedirect(), _GenerationHTTPSHandler()).open


@dataclass(frozen=True, slots=True)
class _OpenAITransport:
    client: object

    @staticmethod
    def _generation_timeout():
        import httpx

        return httpx.Timeout(None, connect=30.0, pool=30.0)


class LocalOpenAI:
    provider = "openai"

    def __init__(self, api_key: str) -> None:
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Install the provider-openai extra to use OpenAI"
            ) from exc
        self.transport = _OpenAITransport(OpenAI(api_key=api_key, max_retries=0))


def build_local_provider(provider: str) -> LocalDeepSeek | LocalOpenAI:
    if provider not in {"openai", "deepseek"}:
        raise ValueError("Expected an OpenAI or DeepSeek provider")
    key_name = f"{provider.upper()}_API_KEY"
    api_key = os.environ.get(key_name, "").strip()
    if not api_key:
        raise RuntimeError(f"{key_name} is required for the {provider} provider")
    return LocalOpenAI(api_key) if provider == "openai" else LocalDeepSeek(api_key)
