"""Тесты диагностики ошибок OpenAICompatibleProvider."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from chllm.exceptions import (
    AuthenticationError,
    CHLLMError,
    ContentBlockedError,
    EmptyResponseError,
    ProxyConnectionError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
)
from chllm.providers import OpenAICompatibleProvider


def _make_provider(side_effect: object = None, response: object = None) -> OpenAICompatibleProvider:
    """Создаёт провайдер с моком chat.completions.create."""
    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.chat.completions.create = AsyncMock(side_effect=side_effect)
    else:
        mock_client.chat.completions.create = AsyncMock(return_value=response)
    return OpenAICompatibleProvider(client=mock_client, model="gpt-4o-mini")


def _http_error(status: int, text: str) -> httpx.HTTPStatusError:
    """Создаёт httpx.HTTPStatusError с заданным статусом и текстом ответа."""
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx.Response(status, text=text, request=req)
    return httpx.HTTPStatusError("HTTP error", request=req, response=resp)


@pytest.mark.asyncio
async def test_empty_choices_raises_empty_response_error():
    """Отсутствие choices даёт EmptyResponseError с провайдером openai."""
    response = SimpleNamespace(choices=[])
    provider = _make_provider(response=response)

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    error = exc_info.value
    assert error.provider == "openai"
    assert error.content_length == 0
    assert "choices" in str(error)


@pytest.mark.asyncio
async def test_empty_content_reports_finish_reason_and_raw_fragment():
    """Пустой content даёт EmptyResponseError с finish_reason и фрагментом reasoning/refusal."""
    choice = SimpleNamespace(
        finish_reason="length",
        message=SimpleNamespace(content="", reasoning_content="скрытые размышления", refusal=None, tool_calls=None),
    )
    provider = _make_provider(response=SimpleNamespace(choices=[choice]))

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    error = exc_info.value
    assert error.finish_reason == "length"
    assert error.content_length == 0
    assert error.raw_fragment is not None and "reasoning_content" in error.raw_fragment
    assert error.provider == "openai"
    assert "length" in str(error)


@pytest.mark.asyncio
async def test_whitespace_only_content_is_empty_response_error():
    """Пробельный ответ считается пустым и сохраняет длину контента."""
    choice = SimpleNamespace(
        finish_reason="stop",
        message=SimpleNamespace(content="   ", reasoning_content=None, refusal=None, tool_calls=None),
    )
    provider = _make_provider(response=SimpleNamespace(choices=[choice]))

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    assert exc_info.value.finish_reason == "stop"
    assert exc_info.value.content_length == 3


@pytest.mark.asyncio
async def test_content_filter_finish_reason_raises_content_blocked():
    """finish_reason=content_filter поднимает ContentBlockedError без ретраев."""
    choice = SimpleNamespace(
        finish_reason="content_filter",
        message=SimpleNamespace(content="", reasoning_content=None, refusal=None, tool_calls=None),
    )
    provider = _make_provider(response=SimpleNamespace(choices=[choice]))

    with pytest.raises(ContentBlockedError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_non_empty_content_returns_text():
    """Непустой ответ возвращается как строка."""
    choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Ответ модели"))
    provider = _make_provider(response=SimpleNamespace(choices=[choice]))

    assert await provider.execute("Привет") == "Ответ модели"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "text", "expected_exc"),
    [
        (401, "Unauthorized: invalid api key", AuthenticationError),
        (403, "Forbidden", AuthenticationError),
        (503, "Service Unavailable. retryDelay: 20s", ServiceUnavailableError),
        (504, "Gateway Timeout", ServiceUnavailableError),
        (400, "Request failed: content_filter triggered", ContentBlockedError),
        (400, "User location is not supported in this region", CHLLMError),
        (418, "I am a teapot", CHLLMError),
    ],
)
async def test_http_status_error_classification(status: int, text: str, expected_exc: type[Exception]):
    """HTTP-ошибки клиента классифицируются в типизированные исключения chllm."""
    provider = _make_provider(side_effect=_http_error(status, text))

    with pytest.raises(expected_exc):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_rate_limit_with_retry_delay():
    """429 с retryDelay даёт RateLimitError с задержкой."""
    provider = _make_provider(side_effect=_http_error(429, '{"error": "Too Many Requests", "retryDelay": "17s"}'))

    with pytest.raises(RateLimitError) as exc_info:
        await provider.execute("Привет")

    assert exc_info.value.retry_delay == 17.0


@pytest.mark.asyncio
async def test_daily_quota_error():
    """Суточная квота распознаётся как QuotaExceededError."""
    provider = _make_provider(side_effect=_http_error(429, "Error: Daily quota exceeded per day."))

    with pytest.raises(QuotaExceededError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_network_and_timeout_errors():
    """Сетевые ошибки и таймауты дают ProxyConnectionError."""
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    connect_error = httpx.ConnectError("Failed to establish a connection", request=req)

    provider = _make_provider(side_effect=connect_error)
    with pytest.raises(ProxyConnectionError):
        await provider.execute("Привет")

    provider = _make_provider(side_effect=TimeoutError("Request timed out"))
    with pytest.raises(ProxyConnectionError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_typed_chllm_error_passes_through():
    """Уже типизированные ошибки chllm пробрасываются без подмены."""
    original = EmptyResponseError("пусто", finish_reason="length", content_length=0, provider="custom")
    provider = _make_provider(side_effect=original)

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    assert exc_info.value is original
    assert exc_info.value.finish_reason == "length"


@pytest.mark.asyncio
async def test_openai_sdk_style_status_code_error():
    """Ошибка клиента со своим status_code (openai.APIStatusError/LiteLLM) классифицируется."""

    class _FakeAPIStatusError(Exception):
        status_code = 429
        response = SimpleNamespace(status_code=429, text='{"error": {"message": "rate limit reached"}}')

    provider = _make_provider(side_effect=_FakeAPIStatusError("Rate limit reached"))
    with pytest.raises(RateLimitError):
        await provider.execute("Привет")


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ConnectionError, BrokenPipeError, ConnectionAbortedError])
async def test_builtin_connection_error_maps_to_proxy_connection_error(error_type: type[ConnectionError]):
    """Встроенный ConnectionError и его подклассы остаются повторяемой сетевой ошибкой."""
    provider = _make_provider(side_effect=error_type("connection lost"))
    with pytest.raises(ProxyConnectionError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_per_minute_quota_is_rate_limit_not_daily_quota():
    """«Quota exceeded per minute» — минутный лимит (RateLimitError), а не суточная квота."""
    provider = _make_provider(side_effect=_http_error(429, "Error: Quota exceeded per minute"))
    with pytest.raises(RateLimitError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_daily_quota_still_detected_without_rate_signals():
    """Суточная квота без признаков RPM/TPM по-прежнему даёт QuotaExceededError."""
    provider = _make_provider(side_effect=_http_error(429, "Error: quota exceeded"))
    with pytest.raises(QuotaExceededError):
        await provider.execute("Привет")
