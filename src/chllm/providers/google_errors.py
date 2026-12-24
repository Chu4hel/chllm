"""Классификация ошибок Google GenAI SDK."""

from __future__ import annotations

import asyncio
import re
from typing import NoReturn

from ..exceptions import (
    AuthenticationError,
    CHLLMError,
    ContentBlockedError,
    EmptyResponseError,
    LocationUnsupportedError,
    ProxyConnectionError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
)


def handle_gemini_api_error(e: BaseException) -> NoReturn:
    """Универсальный разбор ошибок от Gemini SDK в типизированные исключения chllm.

    Args:
        e: Исходное исключение.

    Raises:
        ProxyConnectionError: При сетевых сбоях, обрывах прокси или таймаутах.
        QuotaExceededError: При исчерпании суточной квоты.
        RateLimitError: При превышении минутного лимита запросов (RPM/TPM).
        ServiceUnavailableError: При перегрузке или недоступности серверов Gemini (503).
        LocationUnsupportedError: При блокировке по геолокации.
        AuthenticationError: При недействительном API-ключе.
        ContentBlockedError: При срабатывании фильтров безопасности.
        CHLLMError: При прочих ошибках API.

    Returns:
        Ничего не возвращает (всегда возбуждает типизированное исключение NoReturn).
    """
    # 1. Если это таймаут или прерывание запроса
    if isinstance(e, (asyncio.TimeoutError, TimeoutError, asyncio.CancelledError)):
        raise ProxyConnectionError(f"Таймаут или прерывание запроса ИИ: {type(e).__name__}") from e

    # 2. Если исключение уже типизировано как ошибка библиотеки, пробрасываем
    if isinstance(
        e,
        (
            RateLimitError,
            QuotaExceededError,
            ServiceUnavailableError,
            LocationUnsupportedError,
            ProxyConnectionError,
            ContentBlockedError,
            EmptyResponseError,
            AuthenticationError,
        ),
    ):
        raise e

    # 3. Рекурсивный поиск корневой причины ошибки
    root_error: BaseException = e
    visited: set[int] = {id(root_error)}
    while True:
        candidate = root_error.__cause__ or root_error.__context__
        if candidate is None or id(candidate) in visited:
            break
        visited.add(id(candidate))
        root_error = candidate

    error_type_name = type(e).__name__.lower()
    root_type_name = type(root_error).__name__.lower()
    error_str = str(e).lower()
    root_str = str(root_error).lower()
    combined_text = f"{error_str} {root_str}"

    # 4. Проверка сетевых сбоев и ошибок прокси
    net_signatures = (
        "remoteprotocolerror",
        "connecterror",
        "connecttimeout",
        "readtimeout",
        "networkerror",
        "proxyerror",
        "readerror",
        "timeoutexception",
        "connectionreseterror",
        "connectionrefusederror",
    )
    is_net_error = (
        any(sig in error_type_name for sig in net_signatures)
        or any(sig in root_type_name for sig in net_signatures)
        or "server disconnected without sending a response" in combined_text
        or "connection reset" in combined_text
        or "connection refused" in combined_text
    )
    if is_net_error:
        msg = f"Прокси/сетевая ошибка: {type(root_error).__name__} - {root_error!s}"
        raise ProxyConnectionError(msg) from e

    # 5. Ошибки аутентификации
    auth_signatures = ("api_key_invalid", "unauthenticated", "permission_denied", "invalid api key")
    if any(sig in combined_text for sig in auth_signatures):
        raise AuthenticationError(f"Ошибка аутентификации Gemini API: {e}") from e

    # 6. Блокировка по геолокации
    if "user location is not supported" in combined_text:
        raise LocationUnsupportedError(f"Доступ заблокирован по геолокации (User location unsupported): {e}") from e

    # 7. Недоступность сервиса (503 / Unavailable / Overloaded)
    retry_delay_match = re.search(
        r'["\']?retryDelay["\']?:\s*["\']?(\d+(?:\.\d+)?)s?["\']?',
        combined_text,
        re.IGNORECASE,
    )
    has_retry_delay = retry_delay_match is not None

    is_503 = (
        "503" in combined_text
        or "unavailable" in combined_text
        or "overloaded" in combined_text
        or getattr(e, "code", None) == 503
    )
    if is_503:
        retry_delay = 30.0
        if retry_delay_match:
            try:
                retry_delay = float(retry_delay_match.group(1))
            except ValueError:
                retry_delay = 30.0

        raise ServiceUnavailableError(
            f"Сервис Gemini временно перегружен или недоступен (503). Повтор через {retry_delay}с.",
            retry_delay=retry_delay,
        ) from e

    # 8. Суточная квота vs минутный лимит (429)
    # В Google GenAI статус 429 часто содержит "RESOURCE_EXHAUSTED".
    # Наличие retryDelay или упоминаний RPM/TPM/rate limit указывает на временный минутный лимит.
    rate_limit_keywords = ("rate limit", "rpm", "tpm", "per minute", "too many requests")
    is_explicit_rate_limit = any(kw in combined_text for kw in rate_limit_keywords)

    daily_quota_signatures = [
        "per day",
        "daily quota",
        "day quota",
        "quota exceeded",
        "free tier quota exhausted",
    ]
    is_daily_quota = (
        any(sig in combined_text for sig in daily_quota_signatures)
        and not has_retry_delay
        and not is_explicit_rate_limit
    )

    if is_daily_quota:
        raise QuotaExceededError(f"Исчерпана суточная квота Gemini API: {e}") from e

    is_429 = (
        "429" in combined_text
        or getattr(e, "code", None) == 429
        or has_retry_delay
        or is_explicit_rate_limit
        or "resource_exhausted" in combined_text
        or "exhausted" in combined_text
    )

    if is_429:
        retry_delay = 60.0
        if retry_delay_match:
            try:
                retry_delay = float(retry_delay_match.group(1))
            except ValueError:
                retry_delay = 60.0

        raise RateLimitError(
            f"Превышен минутный лимит запросов Gemini API (RPM/TPM). Пауза {retry_delay}с.",
            retry_delay=retry_delay,
        ) from e

    # 9. Блокировка контента фильтрами безопасности
    if "safety" in combined_text or "prompt_feedback" in combined_text or "blocked" in combined_text:
        raise ContentBlockedError(f"Контент заблокирован политиками безопасности Gemini: {e}") from e

    # 10. Общий fallback
    raise CHLLMError(f"Ошибка вызова Google GenAI: {type(e).__name__} - {e}") from e
