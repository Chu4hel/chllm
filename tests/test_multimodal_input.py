"""Тесты мультимодального ввода (изображений) в Orchestrator и провайдерах."""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest

from chllm.orchestrator import Orchestrator
from chllm.providers.google_genai import GoogleGenAIProvider
from chllm.providers.router import OpenAIRouterProvider

IMAGE_DATA_URL = "data:image/png;base64,AAAA"
MULTIMODAL_CONTENT = [
    {"type": "text", "text": "Что изображено на картинке?"},
    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
]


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

    class _TextOnlyProvider:
        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

        async def execute(self, data: object) -> str:
            return "ok"

    orchestrator = Orchestrator(_TextOnlyProvider())

    with pytest.raises(Exception) as exc_info:
        await orchestrator.execute_single("Опиши картинку", images=[IMAGE_DATA_URL])  # type: ignore[call-arg]

    assert not isinstance(exc_info.value, TypeError), (
        "Ожидалась явная ошибка о неподдержке vision/изображений, получен TypeError"
    )
    message = str(exc_info.value).lower()
    assert any(token in message for token in ("vision", "изображен", "images", "мультимодал"))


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
