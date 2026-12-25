"""Нормализация изображений и построение мультимодального контента."""

from __future__ import annotations

import base64
import binascii
import mimetypes
import os
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .exceptions import InvalidRequestError


@dataclass(frozen=True)
class NormalizedImage:
    """Нормализованное изображение с байтами и MIME-типом.

    Attributes:
        data: Байты изображения.
        mime_type: MIME-тип изображения.
    """

    data: bytes
    mime_type: str


ImageInput = bytes | str | os.PathLike[str] | NormalizedImage


@dataclass(frozen=True)
class MultimodalRequest:
    """Отложенный мультимодальный запрос для провайдера-пула.

    Пул ключей выбирает конкретного провайдера во время выполнения, поэтому
    упаковка текста и изображений откладывается до выбора провайдера.

    Attributes:
        prompt: Текст промпта.
        images: Изображения для прикрепления.
    """

    prompt: str
    images: tuple[ImageInput, ...]


def _detect_mime_from_bytes(data: bytes) -> str | None:
    """Определяет MIME-тип изображения по сигнатуре байтов.

    Args:
        data: Байты изображения.

    Returns:
        MIME-тип или None, если сигнатура не распознана.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return None


def _parse_data_url(value: str) -> NormalizedImage:
    """Разбирает data URL изображения.

    Args:
        value: Строка data URL.

    Returns:
        Нормализованное изображение.

    Raises:
        InvalidRequestError: Если data URL некорректен или не является изображением.
    """
    header, sep, payload = value.partition(",")
    if not sep or not header.startswith("data:"):
        raise InvalidRequestError("Некорректный data URL изображения.")
    meta_parts = [part.strip().lower() for part in header[5:].split(";") if part.strip()]
    mime_type = meta_parts[0] if meta_parts else ""
    if not mime_type.startswith("image/"):
        raise InvalidRequestError(f"Ожидался MIME-тип image/*, получен '{mime_type}'.")
    if "base64" in meta_parts[1:]:
        try:
            decoded_payload = urllib.parse.unquote_to_bytes(payload)
            data = base64.b64decode(decoded_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidRequestError("Не удалось декодировать base64 в data URL изображения.") from exc
    else:
        data = urllib.parse.unquote_to_bytes(payload)
    if not data:
        raise InvalidRequestError("Пустое изображение в data URL.")
    return NormalizedImage(data=data, mime_type=mime_type)


def _load_image_path(path: Path) -> NormalizedImage:
    """Загружает изображение из файла.

    Args:
        path: Путь к файлу изображения.

    Returns:
        Нормализованное изображение.

    Raises:
        InvalidRequestError: Если файл не найден, пуст или MIME не определён.
    """
    try:
        exists = path.is_file()
    except OSError:
        exists = False
    if not exists:
        raise InvalidRequestError(f"Файл изображения не найден: {path}")
    data = path.read_bytes()
    if not data:
        raise InvalidRequestError(f"Пустой файл изображения: {path}")
    guessed_mime, _ = mimetypes.guess_type(str(path))
    if guessed_mime and guessed_mime.startswith("image/"):
        return NormalizedImage(data=data, mime_type=guessed_mime)
    mime_type = _detect_mime_from_bytes(data)
    if mime_type is None:
        raise InvalidRequestError(f"Не удалось определить MIME-тип изображения: {path}")
    return NormalizedImage(data=data, mime_type=mime_type)


def normalize_image(image: ImageInput) -> NormalizedImage:
    """Приводит одно изображение к байтам и MIME-типу.

    Args:
        image: Байты, путь к файлу, data URL, base64-строка или уже
            нормализованное изображение (возвращается как есть).

    Returns:
        Нормализованное изображение.

    Raises:
        InvalidRequestError: Если изображение пустое или его MIME не определён.
    """
    if isinstance(image, NormalizedImage):
        return image
    if isinstance(image, os.PathLike):
        return _load_image_path(Path(image))
    if isinstance(image, bytes):
        if not image:
            raise InvalidRequestError("Пустое изображение: передан пустой bytes.")
        mime_type = _detect_mime_from_bytes(image)
        if mime_type is None:
            raise InvalidRequestError("Не удалось определить MIME-тип изображения по содержимому.")
        return NormalizedImage(data=image, mime_type=mime_type)
    if isinstance(image, str):
        if image.startswith("data:"):
            return _parse_data_url(image)
        path = Path(image)
        try:
            is_file = path.is_file()
        except OSError:
            # Длинная строка base64 может превысить лимит длины имени файла (ENAMETOOLONG).
            is_file = False
        if is_file:
            return _load_image_path(path)
        try:
            decoded = base64.b64decode(image, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidRequestError(f"Файл изображения не найден: {image}") from exc
        mime_type = _detect_mime_from_bytes(decoded)
        if mime_type is None:
            raise InvalidRequestError("Не удалось определить MIME-тип изображения из строки.")
        return NormalizedImage(data=decoded, mime_type=mime_type)
    raise InvalidRequestError("Неподдерживаемый тип изображения.")


def normalize_images(images: Sequence[ImageInput]) -> list[NormalizedImage]:
    """Нормализует последовательность изображений.

    Args:
        images: Изображения (bytes, пути, data URL или base64).

    Returns:
        Список нормализованных изображений.
    """
    return [normalize_image(image) for image in images]


def messages_contain_images(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Проверяет, содержат ли сообщения Chat API блоки изображений.

    Args:
        messages: Сообщения с ролями и контентом.

    Returns:
        True, если в content-блоках есть image_url.
    """
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, Mapping) and block.get("type") == "image_url" for block in content
        ):
            return True
    return False


def image_to_data_url(image: NormalizedImage) -> str:
    """Преобразует нормализованное изображение в data URL.

    Args:
        image: Нормализованное изображение.

    Returns:
        Строка data URL вида data:<mime>;base64,...
    """
    encoded = base64.b64encode(image.data).decode("ascii")
    return f"data:{image.mime_type};base64,{encoded}"


def build_openai_multimodal_messages(prompt: str, images: Sequence[ImageInput]) -> list[dict[str, Any]]:
    """Собирает OpenAI-совместимые сообщения с текстом и изображениями.

    Args:
        prompt: Текстовый промпт.
        images: Изображения для прикрепления.

    Returns:
        Список сообщений в формате OpenAI Chat Completions.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(
        {"type": "image_url", "image_url": {"url": image_to_data_url(image)}} for image in normalize_images(images)
    )
    return [{"role": "user", "content": content}]


def build_gemini_content(prompt: str, images: Sequence[ImageInput]) -> Any:
    """Собирает Content Gemini из текста и изображений.

    Args:
        prompt: Текстовый промпт.
        images: Изображения для прикрепления.

    Returns:
        Объект types.Content с ролью user и частями Part.
    """
    from google.genai import types

    normalized = normalize_images(images)
    parts = [types.Part(text=prompt)]
    parts.extend(types.Part.from_bytes(data=image.data, mime_type=image.mime_type) for image in normalized)
    return types.Content(role="user", parts=parts)


def split_gemini_system_instruction(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[Mapping[str, Any]]]:
    """Отделяет системные сообщения от диалоговых для Gemini.

    Сообщения с ролью ``system`` не превращаются в пользовательские: их текст
    объединяется в системную инструкцию для параметра ``system_instruction``.

    Args:
        messages: Сообщения с ролями и контентом.

    Returns:
        Кортеж (системная инструкция или None, сообщения диалога).
    """
    system_parts: list[str] = []
    dialog: list[Mapping[str, Any]] = []
    for message in messages:
        if str(message.get("role", "user")).strip().lower() != "system":
            dialog.append(message)
            continue
        content = message.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, Mapping) and block.get("type") == "text"
            )
        else:
            text = "" if content is None else str(content)
        if text:
            system_parts.append(text)
    return ("\n\n".join(system_parts) if system_parts else None), dialog


def build_gemini_contents_from_messages(messages: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Преобразует OpenAI-совместимые сообщения в contents Gemini.

    Args:
        messages: Сообщения с ролями и текстом или content-блоками.

    Returns:
        Список объектов types.Content.

    Raises:
        InvalidRequestError: Если встретилось сообщение с ролью ``system`` —
            его следует передавать через :func:`split_gemini_system_instruction`
            и параметр ``system_instruction``.
    """
    from google.genai import types

    contents: list[Any] = []
    for message in messages:
        raw_role = str(message.get("role", "user")).strip().lower()
        if raw_role == "system":
            raise InvalidRequestError(
                "Сообщения с ролью system следует передавать через split_gemini_system_instruction "
                "и параметр system_instruction."
            )
        role = "model" if raw_role == "assistant" else "user"
        raw_content = message.get("content")
        parts: list[Any] = []
        if isinstance(raw_content, str):
            parts.append(types.Part(text=raw_content))
        elif isinstance(raw_content, list):
            for block in raw_content:
                if not isinstance(block, Mapping):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(types.Part(text=str(block.get("text", ""))))
                elif block_type == "image_url":
                    image_url = block.get("image_url")
                    url = image_url.get("url") if isinstance(image_url, Mapping) else image_url
                    if isinstance(url, str):
                        if url.startswith(("http://", "https://")):
                            raise InvalidRequestError(
                                "Gemini-провайдер не загружает изображения по URL. "
                                "Передайте data URL, base64 или bytes."
                            )
                        if not url.startswith("data:"):
                            raise InvalidRequestError("Поле image_url должно содержать data URL.")
                        image = normalize_image(url)
                        parts.append(types.Part.from_bytes(data=image.data, mime_type=image.mime_type))
        if not parts:
            parts.append(types.Part(text=""))
        contents.append(types.Content(role=role, parts=parts))
    return contents


def coerce_gemini_contents(value: Any) -> Any | None:
    """Возвращает значение как Gemini contents, если это Content/Part или их список.

    Args:
        value: Проверяемое значение.

    Returns:
        Исходное значение, если оно подходит для generate_content, иначе None.
    """
    try:
        from google.genai import types
    except ImportError:
        return None
    if isinstance(value, (types.Content, types.Part)):
        return value
    if isinstance(value, list) and value and all(isinstance(item, (types.Content, types.Part)) for item in value):
        return value
    return None
