"""Общая диагностика ошибок OpenAI-совместимых провайдеров.

Модуль содержит duck-typed классификацию исключений клиентов (httpx, openai,
LiteLLM и др.) и сборку краткого фрагмента ответа для ``EmptyResponseError``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, NoReturn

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

_chutils_utc_now: Callable[[], datetime] | None = None
try:
    from chutils.time import utc_now as _chutils_utc_now_impl
except ImportError:
    pass
else:
    _chutils_utc_now = _chutils_utc_now_impl


def _utc_now() -> datetime:
    """Возвращает текущее время в UTC через chutils или стандартную библиотеку."""
    if _chutils_utc_now is not None:
        return _chutils_utc_now()
    return datetime.fromtimestamp(time.time(), tz=UTC)


def build_openai_raw_fragment(message: Any) -> str | None:
    """Формирует краткий фрагмент сообщения для диагностики пустого ответа.

    Поддерживает как словари (сырой JSON), так и объекты сообщений
    (например, ``ChatCompletionMessage`` из ``openai`` SDK).

    Args:
        message: Поле message из choices[0] ответа OpenAI-совместимого API.

    Returns:
        Краткая строка с нестандартными полями или None.
    """
    if message is None:
        return None

    def _field(name: str) -> Any:
        if isinstance(message, Mapping):
            return message.get(name)
        value = getattr(message, name, None)
        if value is not None:
            return value
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, Mapping):
            return extra.get(name)
        return None

    parts: list[str] = []
    for key in ("reasoning_content", "reasoning", "refusal"):
        value = _field(key)
        if value:
            parts.append(f"{key}={str(value)[:200]}")
    tool_calls = _field("tool_calls")
    if tool_calls:
        tool_info = f"count={len(tool_calls)}" if isinstance(tool_calls, (list, tuple)) else str(tool_calls)[:200]
        parts.append(f"tool_calls({tool_info})")
    if parts:
        return "; ".join(parts)[:500]
    fallback = str(message)
    return fallback[:300] if fallback else None


def build_response_fragment(response: Any) -> str | None:
    """Формирует ограниченный диагностический фрагмент ответа без choices.

    Args:
        response: Ответ SDK (объект с ``model_dump``) или словарь JSON.

    Returns:
        Строка до 500 символов или None для пустого ответа.
    """
    if response is None:
        return None
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        try:
            data = dump()
        except Exception:
            data = None
        if data is not None:
            return json.dumps(data, ensure_ascii=False, default=str)[:500]
    if isinstance(response, Mapping):
        return json.dumps(dict(response), ensure_ascii=False, default=str)[:500]
    text = str(response)
    return text[:500] if text else None


def _extract_retry_after(response: Any) -> float | None:
    """Извлекает задержку повтора из заголовка HTTP ``Retry-After``.

    Поддерживает числовое значение в секундах и HTTP-дату.

    Args:
        response: Объект ответа httpx/openai (или None).

    Returns:
        Задержка в секундах или None, если заголовок отсутствует или некорректен.
    """
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw: Any = None
    try:
        raw = headers.get("retry-after")
    except (AttributeError, TypeError):
        raw = None
    if raw is None and isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                raw = value
                break
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        delay = float(text)
    except ValueError:
        pass
    else:
        return delay if math.isfinite(delay) and delay >= 0 else None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return max(0.0, (parsed - _utc_now()).total_seconds())


def _structured_error_codes(exc: BaseException, response_text: str) -> set[str]:
    """Собирает структурированные коды ошибки из тела и атрибутов исключения.

    Args:
        exc: Исключение клиента (openai, httpx и т.п.).
        response_text: Текст тела HTTP-ответа.

    Returns:
        Множество кодов ``error.type``/``error.code`` в нижнем регистре.
    """
    codes: set[str] = set()

    def _collect(payload: Any) -> None:
        if not isinstance(payload, Mapping):
            return
        error = payload.get("error", payload)
        if isinstance(error, Mapping):
            for key in ("type", "code"):
                value = error.get(key)
                if isinstance(value, str) and value:
                    codes.add(value.lower())

    _collect(getattr(exc, "body", None))
    if response_text:
        with contextlib.suppress(TypeError, ValueError):
            _collect(json.loads(response_text))
    for attr in ("type", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, str) and value:
            codes.add(value.lower())
    return codes


def _is_timeout_error(exc: BaseException) -> bool:
    """Проверяет, является ли исключение таймаутом или прерыванием запроса.

    Учитывает встроенные таймауты и иерархию классов httpx (``ReadTimeout``,
    ``ConnectTimeout``, ``WriteTimeout``, ``PoolTimeout`` и их предков).

    Args:
        exc: Проверяемое исключение.

    Returns:
        True, если исключение относится к таймаутам или прерываниям.
    """
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, asyncio.CancelledError)):
        return True
    timeout_types = {
        "Timeout",
        "TimeoutException",
        "TimeoutError",
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }
    return any(cls.__name__ in timeout_types for cls in type(exc).__mro__)


def handle_openai_api_error(e: BaseException) -> NoReturn:
    """Классифицирует ошибки OpenAI-совместимого клиента в типизированные исключения chllm.

    Args:
        e: Исходное исключение клиента (httpx, openai, LiteLLM и т.п.).

    Raises:
        ProxyConnectionError: При ошибках сети, прокси или таймаутах.
        RateLimitError: При коде 429 (RPM/TPM).
        QuotaExceededError: При исчерпании суточной квоты.
        ServiceUnavailableError: При ошибках 500, 502, 503, 504.
        AuthenticationError: При кодах 401, 403 или требовании авторизации.
        ContentBlockedError: При цензуре контента.
        LocationUnsupportedError: При гео-блокировках.
        CHLLMError: При остальных ошибках.

    Returns:
        Ничего не возвращает (всегда возбуждает типизированное исключение NoReturn).
    """
    # 1. Если это таймаут или прерывание запроса
    if _is_timeout_error(e):
        raise ProxyConnectionError(f"Таймаут или прерывание запроса: {type(e).__name__}") from e

    # 2. Если уже типизированная ошибка библиотеки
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

    # 3. Разворачивание причин (сохраняем всю цепочку, включая промежуточные звенья)
    cause_chain: list[BaseException] = [e]
    visited: set[int] = {id(e)}
    current: BaseException = e
    while True:
        candidate = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
        if candidate is None or id(candidate) in visited:
            break
        visited.add(id(candidate))
        cause_chain.append(candidate)
        current = candidate
    root_error = cause_chain[-1]

    if any(_is_timeout_error(exc) for exc in cause_chain):
        raise ProxyConnectionError(f"Таймаут или прерывание запроса: {type(root_error).__name__}") from e

    chain_type_names = " ".join(type(exc).__name__.lower() for exc in cause_chain)
    chain_text = " ".join(str(exc).lower() for exc in cause_chain)
    error_str = str(e).lower()
    root_str = str(root_error).lower()
    combined_text = f"{error_str} {root_str}"

    # 4. Сетевые ошибки httpx и сокетов (в т.ч. обёрнутые в APIConnectionError)
    net_signatures = (
        "readerror",
        "timeoutexception",
        "connecterror",
        "apiconnectionerror",
        "connectionerror",
        "proxyerror",
        "networkerror",
        "remoteprotocolerror",
        "connectionreseterror",
        "connectionrefusederror",
    )
    if (
        any(isinstance(exc, ConnectionError) for exc in cause_chain)
        or any(sig in chain_type_names for sig in net_signatures)
        or any("networkerror" in cls.__name__.lower() for exc in cause_chain for cls in type(exc).__mro__)
        or "server disconnected without sending a response" in chain_text
    ):
        msg = f"Ошибка связи с сервером: {type(root_error).__name__} - {root_error!s}"
        raise ProxyConnectionError(msg) from e

    # 5. Обработка HTTP-ошибок (httpx.HTTPStatusError, openai.APIStatusError и др.)
    resp_obj = getattr(e, "response", None)
    status_code = getattr(e, "status_code", None)
    if status_code is None:
        status_code = getattr(resp_obj, "status_code", None)
    response_text = ""
    if resp_obj is not None and hasattr(resp_obj, "text"):
        response_text = str(resp_obj.text)
    resp_lower = response_text.lower()
    body_text = resp_lower
    full_text = f"{combined_text} {resp_lower}"
    # URL в тексте исключения (например, хост llm-rpm.example.com) не должен
    # срабатывать как маркер лимита; для текстовых эвристик убираем URL.
    search_text = re.sub(r"https?://[^\s\"'<>]+", " ", full_text)
    body_search = re.sub(r"https?://[^\s\"'<>]+", " ", body_text)
    structured_codes = _structured_error_codes(e, response_text)

    # 5.1 Геолокация
    if "user location is not supported" in search_text:
        raise LocationUnsupportedError(f"Заблокировано по геолокации: {response_text}") from e

    # 5.2 Ошибки авторизации (401; 403 без признаков модерации; текстовые маркеры без статуса)
    key_block_markers = ("api_key_blocked", "api key blocked", "key blocked", "api_key_expired")
    is_key_block = bool(structured_codes & {"api_key_blocked", "api_key_expired"}) or any(
        marker in search_text for marker in key_block_markers
    )
    moderation_codes = {"content_filter", "safety", "prohibited_content", "blocklist"}
    moderation_markers = ("content_filter", "safety", "prohibited_content")
    is_moderation = bool(structured_codes & moderation_codes) or any(kw in search_text for kw in moderation_markers)
    auth_text_markers = "требуют авторизации" in search_text or "unauthorized" in search_text
    if status_code == 401 or (status_code == 403 and not is_moderation) or (status_code is None and auth_text_markers):
        raise AuthenticationError(f"Ошибка авторизации ({status_code}): {response_text}") from e

    # 5.3 Недоступность сервера / шлюза (500, 502, 503, 504)
    if status_code in (500, 502, 503, 504) or any(
        kw in search_text for kw in ["bad gateway", "gateway timeout", "service unavailable", "overloaded"]
    ):
        header_delay = _extract_retry_after(resp_obj)
        retry_delay = header_delay if header_delay is not None else 30.0
        if header_delay is None:
            match = re.search(r'["\']?retryDelay["\']?:\s*["\']?(\d+(?:\.\d+)?)s?["\']?', search_text, re.IGNORECASE)
            if match:
                try:
                    retry_delay = float(match.group(1))
                except ValueError:
                    retry_delay = 30.0
        raise ServiceUnavailableError(
            f"Сервер/шлюз временно недоступен ({status_code}): {response_text}. Повтор через {retry_delay}с.",
            retry_delay=retry_delay,
        ) from e

    # 5.4 Превышение лимитов (429 / RPM vs Суточная квота)
    retry_delay_match = re.search(
        r'["\']?retryDelay["\']?:\s*["\']?(\d+(?:\.\d+)?)s?["\']?', search_text, re.IGNORECASE
    )
    # Стандартную HTTP reason phrase («429 Too Many Requests») не считаем признаком
    # минутного лимита — учитываем её только в теле ответа сервера.
    rate_limit_keywords = ("rate limit", "rpm", "tpm", "per minute")
    is_explicit_rate_limit = (
        any(kw in search_text for kw in rate_limit_keywords)
        or "too many requests" in body_search
        or (status_code is None and "too many requests" in search_text)
    )
    quota_keywords = (
        "per day",
        "daily quota",
        "day quota",
        "исчерпали квоту",
        "исчерпана квота",
        "исчерпан",
        "quota exceeded",
        "free tier quota exhausted",
    )
    # insufficient_quota (баланс/биллинг) — всегда исчерпанная квота.
    # Общий quota_exceeded не должен перебивать явные признаки минутного лимита.
    structured_quota = "insufficient_quota" in structured_codes or (
        "quota_exceeded" in structured_codes and retry_delay_match is None and not is_explicit_rate_limit
    )
    is_daily_quota = structured_quota or (
        any(kw in search_text for kw in quota_keywords) and retry_delay_match is None and not is_explicit_rate_limit
    )

    if is_daily_quota:
        raise QuotaExceededError(f"Исчерпана суточная квота: {response_text}") from e

    if status_code == 429 or is_explicit_rate_limit:
        header_delay = _extract_retry_after(resp_obj)
        retry_delay = header_delay if header_delay is not None else 60.0
        if header_delay is None and retry_delay_match:
            try:
                retry_delay = float(retry_delay_match.group(1))
            except ValueError:
                retry_delay = 60.0
        raise RateLimitError(
            f"Превышен временный лимит запросов (429). Пауза {retry_delay}с.",
            retry_delay=retry_delay,
        ) from e

    # 5.5 Блокировка контента (блокировку ключа не считаем модерацией)
    if is_moderation or ("blocked" in search_text and not is_key_block):
        raise ContentBlockedError(f"Запрос заблокирован фильтром безопасности: {response_text}") from e

    if status_code:
        raise CHLLMError(f"HTTP ошибка ({status_code}): {response_text}") from e

    raise CHLLMError(f"Неизвестная ошибка провайдера: {type(e).__name__} - {e}") from e
