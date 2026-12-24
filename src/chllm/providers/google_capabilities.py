"""Предикаты возможностей моделей Google Gemini."""

from __future__ import annotations


def _normalize_model_name(model_name: str) -> str:
    """Приводит имя модели к нижнему регистру и убирает ресурсный префикс ``models/``.

    Args:
        model_name: Имя модели Gemini (например, 'models/gemini-2.5-flash').

    Returns:
        Нормализованное имя модели.
    """
    name = model_name.strip().lower()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


def model_supports_thinking(model_name: str) -> bool:
    """Проверяет, поддерживает ли модель управление параметрами thinking.

    Args:
        model_name: Имя модели Gemini.

    Returns:
        True, если модель поддерживает thinking, иначе False.
    """
    if not model_name:
        return False
    name = _normalize_model_name(model_name)
    return "thinking" in name or "2.5" in name or "3." in name or "gemini-3" in name


def model_supports_vision(model_name: str) -> bool:
    """Проверяет, относится ли модель Gemini к семействам с поддержкой изображений.

    Args:
        model_name: Имя модели Gemini.

    Returns:
        True для известных мультимодальных семейств Gemini, иначе False.
    """
    if not model_name:
        return False
    name = _normalize_model_name(model_name)
    # TTS-варианты (например, gemini-2.5-flash-preview-tts) принимают только
    # текст, хотя используют общий префикс мультимодальных семейств.
    excluded = ("embedding", "aqa", "imagen", "veo", "lyria", "tts")
    if any(token in name for token in excluded):
        return False
    return name.startswith(("gemini-1.5", "gemini-2", "gemini-3", "gemini-exp"))
