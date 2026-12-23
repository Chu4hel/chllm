"""Автотесты-воспроизведения для issue #4 (мультимодальный ввод и диагностика пустых ответов).

Тесты описывают ожидаемое поведение из issue и должны падать на текущей версии chllm 0.3.0,
пока соответствующие пункты не реализованы.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from chllm.exceptions import CHLLMError, ParsingError
from chllm.orchestrator import Orchestrator
from chllm.providers.google_genai import GoogleGenAIProvider
from chllm.providers.router import OpenAIRouterProvider

IMAGE_DATA_URL = "data:image/png;base64,AAAA"
MULTIMODAL_CONTENT = [
    {"type": "text", "text": "Что изображено на картинке?"},
    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
]


class Verdict(BaseModel):
    """Простая модель для execute_structured."""

    reason: str


# --- Пункт 1: Orchestrator не принимает изображения ---------------------------------


@pytest.mark.asyncio
async def test_execute_single_has_images_parameter():
    """execute_single должен принимать типизированный параметр images."""
    params = inspect.signature(Orchestrator.execute_single).parameters
    assert "images" in params, "execute_single не поддерживает параметр images"


@pytest.mark.asyncio
async def test_execute_structured_has_images_parameter():
    """execute_structured должен принимать типизированный параметр images."""
    params = inspect.signature(Orchestrator.execute_structured).parameters
    assert "images" in params, "execute_structured не поддерживает параметр images"


@pytest.mark.asyncio
async def test_execute_single_with_images_raises_explicit_error_for_text_only_provider():
    """Для провайдера без vision вызывающий код получает явную ошибку, а не TypeError."""
    mock_provider = MagicMock()
    mock_provider.pack_single_prompt = lambda p: p
    mock_provider.execute = AsyncMock(return_value="ok")
    orchestrator = Orchestrator(mock_provider)

    with pytest.raises(Exception) as exc_info:
        await orchestrator.execute_single("Опиши картинку", images=[IMAGE_DATA_URL])

    assert not isinstance(exc_info.value, TypeError), (
        "Ожидалась явная ошибка о неподдержке vision/изображений, получен TypeError"
    )
    message = str(exc_info.value).lower()
    assert any(token in message for token in ("vision", "изображен", "images", "мультимодал"))


# --- Пункт 2: OpenAIRouterProvider и GoogleGenAIProvider теряют структуру ------------


@pytest.mark.asyncio
async def test_router_execute_preserves_multimodal_messages_dict():
    """OpenAIRouterProvider.execute(dict с messages) не должен превращать content в строку."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "На фото кот"}}]}
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = OpenAIRouterProvider(client=mock_client, is_blg=False)
    payload = {"messages": [{"role": "user", "content": MULTIMODAL_CONTENT}]}

    result = await provider.execute(payload)
    assert result == "На фото кот"

    sent = mock_client.post.call_args.kwargs["json"]
    assert sent["messages"] == payload["messages"], f"Структура messages искажена: {sent['messages']!r}"


@pytest.mark.asyncio
async def test_router_execute_preserves_multimodal_messages_list():
    """OpenAIRouterProvider.execute(list сообщений) не должен склеивать их через str()."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "На фото кот"}}]}
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = OpenAIRouterProvider(client=mock_client, is_blg=False)
    messages = [{"role": "user", "content": MULTIMODAL_CONTENT}]

    result = await provider.execute(messages)
    assert result == "На фото кот"

    sent = mock_client.post.call_args.kwargs["json"]
    assert sent["messages"] == messages, f"Структура messages искажена: {sent['messages']!r}"


@pytest.mark.asyncio
async def test_google_execute_preserves_multimodal_payload():
    """GoogleGenAIProvider.execute не должен передавать str(dict) вместо structured contents."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "На фото кот"
    mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    provider = GoogleGenAIProvider(client=mock_client)
    payload = {"messages": [{"role": "user", "content": MULTIMODAL_CONTENT}]}

    result = await provider.execute(payload)
    assert result == "На фото кот"

    contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
    assert not isinstance(contents, str), "contents передан строкой (str(...)), мультимодальная структура потеряна"


# --- Пункт 3: диагностика пустых ответов ---------------------------------------------


@pytest.mark.asyncio
async def test_router_empty_content_reports_finish_reason():
    """Пустой ответ роутера должен содержать диагностику (finish_reason), а не маскироваться."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = OpenAIRouterProvider(client=mock_client, is_blg=False)

    with pytest.raises(CHLLMError) as exc_info:
        await provider.generate("Привет")

    message = str(exc_info.value)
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

    with pytest.raises(CHLLMError) as exc_info:
        await provider.generate("Привет")

    message = str(exc_info.value)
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
