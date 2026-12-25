"""Исключения неподдерживаемых возможностей провайдеров."""

from .base import CHLLMError


class UnsupportedCapabilityError(CHLLMError):
    """Провайдер или модель не поддерживает запрошенную возможность (например, vision)."""
