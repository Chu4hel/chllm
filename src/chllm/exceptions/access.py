"""Исключения доступа, блокировок и сетевой доступности LLM-провайдеров."""

from .base import CHLLMError


class AuthenticationError(CHLLMError):
    """Ошибка аутентификации (неверный API ключ)."""


class ContentBlockedError(CHLLMError):
    """Запрос или ответ заблокирован фильтрами безопасности провайдера."""


class LocationUnsupportedError(CHLLMError):
    """Блокировка доступа по географическому региону (User location is not supported)."""


class ProxyConnectionError(CHLLMError):
    """Сбой подключения к прокси-серверу или ошибка сетевого протокола LLM."""
