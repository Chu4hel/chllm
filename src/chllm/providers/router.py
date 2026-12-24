"""Провайдер для работы с OpenAI-совместимыми шлюзами и локальными роутерами.

Поддерживает прямые HTTP-вызовы через httpx.AsyncClient к Browser LLM Gateway (BLG),
vLLM, LiteLLM, Ollama, LocalAI и удаленным OpenAI-совместимым API.
"""

from __future__ import annotations

import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from .._logging import setup_logger
from ..exceptions import ContentBlockedError, EmptyResponseError, InvalidRequestError, UnsupportedCapabilityError
from ..metrics import UsageMetrics
from ..multimodal import ImageInput, build_openai_multimodal_messages, messages_contain_images
from ..utils import mask_proxy_url
from .error_handling import build_openai_raw_fragment, build_response_fragment, handle_openai_api_error


class OpenAIRouterProvider:
    """Провайдер для работы с OpenAI-совместимыми роутерами и локальными шлюзами через httpx.

    Реализует управление сессиями BLG (Browser LLM Gateway), пулы соединений,
    извлечение метрик UsageMetrics и интеллектуальный разбор кодов ошибок HTTP.
    """

    # Список строк трактуется как единый промпт (склейка через "\n"), а не батч задач.
    supports_batch_lists = False

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        proxy_url: str | None = None,
        is_blg: bool | None = None,
        session_id: str | None = None,
        client: Any | None = None,
        timeout: float = 600.0,
        temperature: float | None = None,
        max_tokens: int = 65536,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_payload: dict[str, Any] | None = None,
        logger: Any | None = None,
        supports_vision: bool | None = None,
    ) -> None:
        """Инициализирует OpenAIRouterProvider.

        Args:
            base_url: Базовый URL роутера (например, 'http://127.0.0.1:8000/v1').
            model: Имя модели (например, 'gpt-4o-mini', 'gemini-2.5-flash').
            api_key: API ключ (если не указан для локальных шлюзов, используется 'sk-dummy').
            proxy_url: URL прокси-сервера.
            is_blg: Флаг работы с Browser LLM Gateway (если None, определяется автоматически).
            session_id: Пользовательский фиксированный ID сессии.
            client: Экземпляр httpx.AsyncClient (если уже создан).
            timeout: Таймаут запросов в секундах.
            temperature: Температура генерации.
            max_tokens: Максимальное количество токенов в ответе.
            thinking_level: Уровень размышлений (например, 'low', 'medium', 'high', 'off').
            thinking_budget: Бюджет токенов на размышления.
            extra_headers: Дополнительные HTTP-заголовки.
            extra_payload: Дополнительные поля тела запроса.
            logger: Пользовательский логгер.
            supports_vision: Явный признак поддержки изображений (None — не задан).
        """
        self.base_url = base_url.strip().rstrip("/")
        self.model = model
        self.api_key = api_key or "sk-dummy"
        self.proxy_url = proxy_url
        self.custom_session_id = session_id
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.extra_headers = extra_headers or {}
        self.extra_payload = extra_payload or {}
        self.logger = logger or setup_logger("chllm.providers.router")
        self.last_usage: UsageMetrics | None = None
        self.supports_vision = supports_vision

        if is_blg is not None:
            self.is_blg = is_blg
        else:
            url_lower = self.base_url.lower()
            self.is_blg = bool(
                "blg" in url_lower
                or "bridge" in url_lower
                or "router" in url_lower
                or "127.0.0.1:8000" in url_lower
                or "localhost:8000" in url_lower
            )

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = self._init_client()
            self._owns_client = True

    def _init_client(self) -> Any:
        """Инициализирует клиент httpx.AsyncClient с настройками пула и прокси."""
        try:
            import httpx  # chutils: ignore[ChutilsIntegrationRule]
        except ImportError as err:
            raise ImportError(
                "Для использования OpenAIRouterProvider необходимо установить пакет httpx: "
                "pip install 'chllm[router]' или pip install httpx"
            ) from err

        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout, connect=60.0, read=self.timeout, write=180.0, pool=60.0),
            "limits": httpx.Limits(max_keepalive_connections=20, max_connections=50),
        }
        if self.proxy_url:
            masked = mask_proxy_url(self.proxy_url)
            self.logger.info("Используется прокси для OpenAIRouterProvider: %s", masked)
            client_kwargs["proxy"] = self.proxy_url

        return httpx.AsyncClient(**client_kwargs)

    def _create_request_session_id(self) -> str:
        """Создает уникальный ASCII-безопасный идентификатор сессии.

        Returns:
            Уникальная строка идентификатора сессии.
        """
        if self.custom_session_id:
            return urllib.parse.quote(self.custom_session_id, safe="-_.~")
        raw_id = f"chllm-{uuid.uuid4().hex[:12]}"
        return urllib.parse.quote(raw_id, safe="-_.~")

    def _get_request_headers(self, session_id: str | None = None) -> dict[str, str]:
        """Формирует HTTP-заголовки запроса с учетом сессионных меток BLG.

        Args:
            session_id: Идентификатор сессии для изоляции запроса.

        Returns:
            Словарь заголовков HTTP.
        """
        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        sid = session_id or self._create_request_session_id()

        if self.is_blg:
            headers["X-Input-Mode"] = "paste"
            headers["X-Paste-Threshold"] = "0"
            headers["X-Temporary-Chat"] = "true"
            headers["X-Session-ID"] = sid
            headers["X-API-Key"] = sid
            headers["Authorization"] = f"Bearer {sid}"
        else:
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            if sid:
                headers["X-Session-ID"] = sid

        headers.update(self.extra_headers)
        return headers

    def _get_chat_url(self) -> str:
        """Возвращает полный URL для эндпоинта chat completions.

        Returns:
            Строка полного URL эндпоинта.
        """
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    async def _close_session(self, session_id: str) -> None:
        """Удаляет временную сессию в шлюзе BLG и закрывает связанный контекст браузера.

        Args:
            session_id: Идентификатор сессии.
        """
        if not session_id or not self.is_blg:
            return
        if getattr(self._client, "is_closed", False):
            return

        sessions_url = (
            f"{self.base_url}/sessions/{session_id}"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/sessions/{session_id}"
        )
        try:
            delete_headers = self._get_request_headers(session_id)
            await self._client.delete(sessions_url, headers=delete_headers, timeout=5.0)
        except Exception as e:
            self.logger.debug("Игнорирование ошибки при закрытии сессии BLG %s: %s", session_id, e)

    def handle_api_error(self, e: BaseException) -> NoReturn:
        """Разбирает ошибки сети, прокси и HTTP-статусов роутера.

        Делегирует общую классификацию в ``handle_openai_api_error``.

        Args:
            e: Исходное исключение.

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
        handle_openai_api_error(e)

    async def generate(
        self,
        prompt: str = "",
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
    ) -> str:
        """Выполняет запрос генерации текста через OpenAI-совместимый эндпоинт роутера.

        Args:
            prompt: Текст пользовательского запроса.
            system_instruction: Опциональная системная инструкция.
            thinking_level: Уровень размышлений (например, 'medium', 'low', 'off').
            thinking_budget: Бюджет токенов на размышления.
            messages: Готовый список сообщений Chat API (альтернатива prompt).

        Returns:
            Строковый ответ модели.
        """
        if messages is None:
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})
        elif system_instruction:
            # Не мутируем переданный список и не теряем системную инструкцию.
            messages = [{"role": "system", "content": system_instruction}, *messages]

        if self.supports_vision is False:
            if messages_contain_images(messages):
                raise UnsupportedCapabilityError(f"Модель '{self.model}' не поддерживает vision/изображения")
            extra_messages = self.extra_payload.get("messages")
            if isinstance(extra_messages, (list, tuple)):
                if not all(isinstance(item, Mapping) for item in extra_messages):
                    raise InvalidRequestError("Список messages должен состоять только из словарей сообщений.")
                if messages_contain_images(extra_messages):
                    raise UnsupportedCapabilityError(f"Модель '{self.model}' не поддерживает vision/изображения")

        session_id = self._create_request_session_id()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        # Специфика параметров BLG
        if self.is_blg:
            payload.update(
                {
                    "input_mode": "paste",
                    "paste_threshold": 0,
                    "temporary_chat": True,
                    "session_id": session_id,
                    "user": session_id,
                    "new_chat": True,
                    "generation_timeout": self.timeout,
                }
            )
        else:
            payload["user"] = session_id

        # Настройка Thinking / Reasoning параметров
        eff_level = thinking_level or self.thinking_level
        eff_budget = thinking_budget if thinking_budget is not None else self.thinking_budget

        if eff_level:
            payload["reasoning_effort"] = str(eff_level).lower()
            if self.is_blg:
                payload["thinking_level"] = str(eff_level).lower()
        elif eff_budget is not None and eff_budget > 0:
            payload["thinking_budget"] = eff_budget

        payload.update(self.extra_payload)
        headers = self._get_request_headers(session_id)

        try:
            response = await self._client.post(
                self._get_chat_url(),
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()

            # Извлечение метрик расхода токенов
            usage_data = data.get("usage")
            if usage_data and isinstance(usage_data, dict):
                self.last_usage = UsageMetrics(
                    prompt_tokens=usage_data.get("prompt_tokens", 0) or 0,
                    completion_tokens=usage_data.get("completion_tokens", 0) or 0,
                )

            choices = data.get("choices", [])
            if not choices:
                raise EmptyResponseError(
                    "Ответ от роутера пустой: отсутствует список choices.",
                    finish_reason=None,
                    content_length=0,
                    raw_fragment=build_response_fragment(data),
                    provider="router",
                )

            choice = choices[0] if isinstance(choices, list) and isinstance(choices[0], dict) else {}
            finish_reason_raw = choice.get("finish_reason")
            finish_reason = str(finish_reason_raw) if finish_reason_raw is not None else None
            message = choice.get("message")
            message_data = message if isinstance(message, dict) else {}
            content = message_data.get("content")
            content_length = len(content) if isinstance(content, str) else 0
            if finish_reason and finish_reason.lower() == "content_filter":
                raise ContentBlockedError(
                    f"Ответ от роутера заблокирован фильтром безопасности (finish_reason={finish_reason})."
                )
            if not content or (isinstance(content, str) and not content.strip()):
                raw_fragment = build_openai_raw_fragment(message_data if message_data else message)
                raise EmptyResponseError(
                    "Ответ от роутера не содержит текста "
                    f"(finish_reason={finish_reason}, content_length={content_length}).",
                    finish_reason=finish_reason,
                    content_length=content_length,
                    raw_fragment=raw_fragment,
                    provider="router",
                )

            return str(content)

        except Exception as e:
            self.handle_api_error(e)
        finally:
            if self.is_blg:
                await self._close_session(session_id)

    async def execute(self, data: object) -> str:
        """Выполняет запрос к LLM в рамках протокола LLMProvider.

        Args:
            data: Строка, список сообщений или словарь с параметрами запроса.

        Returns:
            Строковый ответ модели.
        """
        if isinstance(data, str):
            return await self.generate(data)
        if isinstance(data, list):
            if not data:
                return await self.generate("")
            if all(isinstance(item, dict) for item in data):
                return await self.generate(messages=data)
            if all(isinstance(item, str) for item in data):
                return await self.generate("\n".join(data))
            raise InvalidRequestError("Список данных должен состоять только из строк или словарей сообщений.")
        if isinstance(data, dict):
            if isinstance(data.get("messages"), list):
                messages_data = data["messages"]
                if not all(isinstance(item, Mapping) for item in messages_data):
                    raise InvalidRequestError("Список messages должен состоять только из словарей сообщений.")
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                prepared_messages: list[dict[str, Any]] = (
                    [{"role": "system", "content": str(sys_prompt)}] if sys_prompt else []
                )
                prepared_messages.extend(messages_data)
                return await self.generate(messages=prepared_messages)
            if "role" in data and "content" in data:
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                message_data = {
                    key: value for key, value in data.items() if key not in ("system_instruction", "system_prompt")
                }
                if sys_prompt:
                    return await self.generate(messages=[{"role": "system", "content": str(sys_prompt)}, message_data])
                return await self.generate(messages=[message_data])
            prompt = str(data.get("prompt") or data.get("content") or data)
            sys_prompt = data.get("system_instruction") or data.get("system_prompt")
            return await self.generate(prompt, system_instruction=str(sys_prompt) if sys_prompt else None)
        return await self.generate(str(data))

    def pack_single_prompt(self, prompt: str) -> str:
        """Упаковывает строку промпта в формат запроса роутера.

        Args:
            prompt: Текст промпта.

        Returns:
            Строка промпта.
        """
        return prompt

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[ImageInput]) -> object:
        """Упаковывает промпт и изображения в сообщения Chat API.

        Args:
            prompt: Текст промпта.
            images: Последовательность изображений.

        Returns:
            Список сообщений с content-блоками text и image_url.
        """
        return build_openai_multimodal_messages(prompt, images)

    async def check_connection(self) -> tuple[bool, str]:
        """Проверяет доступность эндпоинта роутера или моделей.

        Returns:
            Кортеж (успех, текстовое сообщение).
        """
        models_url = f"{self.base_url}/models" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/models"
        headers = self._get_request_headers()

        # 1. Попытка запросить /models
        try:
            resp = await self._client.get(models_url, headers=headers, timeout=10.0)
            if resp.status_code == 200:
                return True, f"Успешно: Соединение с роутером {self.base_url} установлено (/models OK)."
        except Exception:
            pass

        # 2. Тестовый пинг-запрос
        try:
            result = await self.generate("ping")
            if result:
                return True, f"Успешно: Тестовый запрос к роутеру {self.base_url} выполнен."
            return False, f"Ответ от роутера {self.base_url} пуст."
        except Exception as e:
            try:
                self.handle_api_error(e)
            except Exception as parsed:
                return False, f"Ошибка подключения к роутеру {self.base_url}: {parsed}"

    async def close(self) -> None:
        """Асинхронно освобождает ресурсы HTTP-клиента."""
        if self._owns_client and hasattr(self._client, "aclose") and not self._client.is_closed:
            try:
                await self._client.aclose()
            except Exception as e:
                self.logger.warning("Ошибка при закрытии клиента OpenAIRouterProvider: %s", e)
