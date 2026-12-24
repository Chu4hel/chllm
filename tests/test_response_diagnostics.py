"""Тесты диагностики пустых ответов и сохранения ошибок провайдеров."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from chllm.exceptions import EmptyResponseError, ParsingError
from chllm.orchestrator import Orchestrator
from chllm.providers.google_genai import GoogleGenAIProvider
from chllm.providers.router import OpenAIRouterProvider


class Verdict(BaseModel):
    """Простая модель для execute_structured."""

    reason: str


@pytest.mark.asyncio
async def test_router_empty_content_reports_finish_reason():
    """Пустой ответ роутера должен содержать диагностику (finish_reason), а не маскироваться."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = OpenAIRouterProvider(client=mock_client, is_blg=False)

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.generate("Привет")

    error = exc_info.value
    assert error.finish_reason == "length"
    assert error.content_length == 0
    message = str(error)
    assert "finish_reason" in message and "length" in message, f"В ошибке пустого ответа нет finish_reason: {message!r}"


@pytest.mark.asyncio
async def test_google_empty_response_reports_finish_reason():
    """Пустой ответ Gemini должен включать finish_reason в диагностику."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = ""
    mock_response.prompt_feedback = None
    mock_response.candidates = [SimpleNamespace(finish_reason="MAX_TOKENS")]
    mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    provider = GoogleGenAIProvider(client=mock_client)

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.generate("Привет")

    error = exc_info.value
    assert error.finish_reason == "MAX_TOKENS"
    assert error.content_length == 0
    message = str(error)
    assert "MAX_TOKENS" in message, f"В ошибке пустого ответа нет finish_reason: {message!r}"


@pytest.mark.asyncio
async def test_structured_empty_response_error_includes_diagnostics():
    """ParsingError при пустом ответе должен объяснять, что ответ был пустым."""
    mock_provider = MagicMock()
    mock_provider.pack_single_prompt = lambda p: p
    mock_provider.execute = AsyncMock(return_value="")

    orchestrator = Orchestrator(mock_provider)

    with pytest.raises(ParsingError) as exc_info:
        await orchestrator.execute_structured("Верни вердикт", Verdict, max_correction_retries=1)

    message = str(exc_info.value)
    assert any(token in message.lower() for token in ("пуст", "finish_reason", "диагност")), (
        f"Ошибка не сообщает о пустом ответе: {message!r}"
    )


@pytest.mark.asyncio
async def test_structured_preserves_provider_error_diagnostics():
    """Причина ошибки провайдера (блокировка, пустой ответ) не должна теряться в execute_single."""
    from chllm.exceptions import ContentBlockedError

    mock_provider = MagicMock()
    mock_provider.pack_single_prompt = lambda p: p
    mock_provider.execute = AsyncMock(side_effect=ContentBlockedError("finish_reason=SAFETY"))

    orchestrator = Orchestrator(mock_provider)

    with pytest.raises((ContentBlockedError, ParsingError)) as exc_info:
        await orchestrator.execute_structured("Верни вердикт", Verdict, max_correction_retries=1)

    message = str(exc_info.value)
    assert "SAFETY" in message or "ContentBlockedError" in message, (
        f"Диагностика ошибки провайдера потеряна: {message!r}"
    )


@pytest.mark.asyncio
async def test_structured_empty_response_error_from_provider_preserves_diagnostics():
    """EmptyResponseError провайдера преобразуется в ParsingError с сохранением диагностики и __cause__."""
    original = EmptyResponseError(
        "Ответ пуст",
        finish_reason="length",
        content_length=7,
        raw_fragment="reasoning_content=...",
        provider="openai",
    )
    mock_provider = MagicMock()
    mock_provider.pack_single_prompt = lambda p: p
    mock_provider.execute = AsyncMock(side_effect=original)
    orchestrator = Orchestrator(mock_provider)

    with pytest.raises(ParsingError) as exc_info:
        await orchestrator.execute_structured("Верни вердикт", Verdict, max_correction_retries=2)

    error = exc_info.value
    message = str(error)
    assert "length" in message
    assert "7" in message
    assert error.__cause__ is original
    mock_provider.execute.assert_awaited_once()
