"""Предикаты возможностей моделей Google Gemini."""

from __future__ import annotations


def model_supports_thinking(model_name: str) -> bool:
    """Проверяет, поддерживает ли модель управление параметрами thinking.

    Args:
        model_name: Имя модели Gemini.

    Returns:
        True, если модель поддерживает thinking, иначе False.
    """
    if not model_name:
        return False
    name = model_name.lower()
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
    name = model_name.lower()
    excluded = ("embedding", "aqa", "imagen", "veo", "lyria")
    if any(token in name for token in excluded):
        return False
    return name.startswith(("gemini-1.5", "gemini-2", "gemini-3", "gemini-exp"))
