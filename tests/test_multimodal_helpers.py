"""Тесты нормализации изображений и сборки мультимодального контента."""

from __future__ import annotations

import pytest

from chllm.exceptions import InvalidRequestError
from chllm.multimodal import (
    build_gemini_content,
    build_openai_multimodal_messages,
    normalize_image,
    normalize_images,
)

PNG_DATA = b"\x89PNG\r\n\x1a\nfake"


def test_normalize_data_url():
    """Data URL декодируется в байты с MIME image/png."""
    image = normalize_image("data:image/png;base64,AAAA")
    assert image.mime_type == "image/png"
    assert image.data == b"\x00\x00\x00"


def test_normalize_png_bytes():
    """MIME для bytes определяется по сигнатуре PNG."""
    image = normalize_image(PNG_DATA)
    assert image.mime_type == "image/png"
    assert image.data == PNG_DATA


def test_normalize_unknown_bytes_raises():
    """Неизвестная сигнатура изображения приводит к InvalidRequestError."""
    with pytest.raises(InvalidRequestError):
        normalize_image(b"not an image")


def test_normalize_images_returns_list():
    """normalize_images обрабатывает несколько источников."""
    images = normalize_images([PNG_DATA, "data:image/png;base64,AAAA"])
    assert len(images) == 2


def test_build_openai_multimodal_messages():
    """OpenAI-сообщения содержат text и image_url."""
    messages = build_openai_multimodal_messages("Опиши", [PNG_DATA])
    content = messages[0]["content"]
    assert messages[0]["role"] == "user"
    assert content[0] == {"type": "text", "text": "Опиши"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_build_gemini_content_parts():
    """Gemini Content содержит текстовую часть и inline_data."""
    content = build_gemini_content("Опиши", [PNG_DATA])
    assert content.role == "user"
    parts = content.parts
    assert parts is not None
    assert parts[0].text == "Опиши"
    assert parts[1].inline_data is not None
    assert parts[1].inline_data.mime_type == "image/png"
