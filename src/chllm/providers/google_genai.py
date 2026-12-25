"""Провайдер для работы с Google Gemini через SDK google-genai."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from pydantic import BaseModel, Field

from .._logging import setup_logger
from ..exceptions import ContentBlockedError, EmptyResponseError, InvalidRequestError, UnsupportedCapabilityError
from ..multimodal import (
    ImageInput,
    build_gemini_content,
    build_gemini_contents_from_messages,
    coerce_gemini_contents,
    messages_contain_images,
    split_gemini_system_instruction,
)
from .google_capabilities import model_supports_thinking, model_supports_vision
from .google_errors import handle_gemini_api_error


def _get_gemini_finish_reason(response: Any) -> str | None:
    """Извлекает finish_reason первого кандидата ответа Gemini.

    Args:
        response: Ответ generate_content.

    Returns:
        Строковое значение finish_reason или None.
    """
    if response is None:
        return None
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return None
    finish_reason = getattr(candidates[0], "finish_reason", None)
    if finish_reason is None:
        return None
    value = getattr(finish_reason, "value", finish_reason)
    return str(value)


def _build_gemini_raw_fragment(response: Any) -> str | None:
    """Формирует краткую диагностику пустого ответа Gemini.

    Args:
        response: Ответ generate_content.

    Returns:
        Строка с finish_message, prompt_feedback и составом частей или None.
    """
    if response is None:
        return None
    parts: list[str] = []
    candidates = getattr(response, "candidates", None)
    candidate = candidates[0] if isinstance(candidates, (list, tuple)) and candidates else None
    if candidate is not None:
        finish_message = getattr(candidate, "finish_message", None)
        if isinstance(finish_message, str) and finish_message.strip():
            parts.append(f"finish_message={finish_message[:300]}")
        content = getattr(candidate, "content", None)
        content_parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(content_parts, (list, tuple)) and content_parts:
            flags: list[str] = []
            for part in content_parts:
                for attr, flag in (
                    ("thought", "thought"),
                    ("thought_signature", "thought_signature"),
                    ("function_call", "function_call"),
                    ("inline_data", "inline_data"),
                    ("file_data", "file_data"),
                ):
                    if getattr(part, attr, None):
                        flags.append(flag)
            unique_flags = list(dict.fromkeys(flags))
            parts.append(f"parts={len(content_parts)}" + (f" ({', '.join(unique_flags)})" if unique_flags else ""))
    feedback = getattr(response, "prompt_feedback", None)
    if feedback:
        block_reason = getattr(feedback, "block_reason", None)
        block_reason_message = getattr(feedback, "block_reason_message", None)
        if block_reason is not None:
            parts.append(f"block_reason={getattr(block_reason, 'value', block_reason)}")
        if isinstance(block_reason_message, str) and block_reason_message:
            parts.append(f"block_reason_message={block_reason_message[:200]}")
    return "; ".join(parts)[:500] if parts else None


def _estimate_contents_text_length(contents: Any) -> int:
    """Оценивает длину текста в объекте contents Gemini для расчёта таймаута.

    Учитываются только текстовые части: строки, Content/Part с ``text`` и их
    списки; вложения изображений длину не увеличивают.

    Args:
        contents: Строка, Content/Part или список таковых.

    Returns:
        Суммарная длина текстовых частей в символах.
    """
    if contents is None:
        return 0
    if isinstance(contents, str):
        return len(contents)
    if isinstance(contents, Mapping):
        return sum(_estimate_contents_text_length(contents.get(key)) for key in ("text", "content", "parts"))
    if isinstance(contents, (list, tuple)):
        return sum(_estimate_contents_text_length(item) for item in contents)
    text = getattr(contents, "text", None)
    if isinstance(text, str):
        return len(text)
    parts = getattr(contents, "parts", None)
    if parts:
        return _estimate_contents_text_length(parts)
    content = getattr(contents, "content", None)
    if content is not None and content is not contents:
        return _estimate_contents_text_length(content)
    return 0


class GeminiThinkingConfig(BaseModel):
    """Конфигурация параметров размышлений (thinking) модели Gemini."""

    thinking_level: str | None = Field(
        default=None,
        description="Уровень размышлений (например, 'LOW', 'MEDIUM', 'HIGH', 'XHIGH', 'MINIMAL').",
    )
    thinking_budget: int | None = Field(
        default=None,
        description="Бюджет токенов на размышления (0 для принудительного отключения).",
    )


class GoogleGenAIProvider:
    """Провайдер для работы с Google Gemini через SDK google-genai.

    Обеспечивает интеллектуальный разбор сетевых ошибок и квот (429 RPM vs Quota, гео-блокировки, прокси),
    поддержку динамического плавающего таймаута и автоматический fallback параметров thinking.
    """

    # Список строк трактуется как единый промпт (склейка через "\n"), а не батч задач.
    supports_batch_lists = False

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        client: Any | None = None,
        system_instruction: str | None = None,
        thinking_config: GeminiThinkingConfig | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 65536,
        proxy_url: str | None = None,
        base_timeout: float = 120.0,
        min_timeout: float = 180.0,
        max_timeout: float = 1200.0,
        tokens_per_second: float = 18.0,
        logger: Any | None = None,
        api_version: str | None = "v1beta",
        supports_vision: bool | None = None,
    ) -> None:
        """Инициализирует GoogleGenAIProvider.

        Args:
            model: Имя модели Gemini (например, 'gemini-2.5-flash').
            api_key: API ключ Google Gemini.
            client: Экземпляр genai.Client (если уже создан).
            system_instruction: Системная инструкция по умолчанию.
            thinking_config: Параметры рассуждений (thinking).
            temperature: Температура генерации.
            max_output_tokens: Максимальное количество токенов в ответе.
            proxy_url: URL прокси-сервера.
            base_timeout: Базовый резерв времени на таймаут (сек).
            min_timeout: Минимальный порог таймаута (сек).
            max_timeout: Максимальный потолок таймаута (сек).
            tokens_per_second: Пессимистичная скорость генерации (токенов/сек).
            logger: Пользовательский логгер.
            api_version: Версия Gemini API (по умолчанию 'v1beta' для совместимости
                с google-genai 2.x; None — версия по умолчанию SDK, в 3.x это 'v1').
            supports_vision: Явный признак поддержки изображений; None — определить
                по имени модели через model_supports_vision.
        """
        self.model = model
        self.api_key = api_key
        self.system_instruction = system_instruction
        self.thinking_config = thinking_config
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.proxy_url = proxy_url
        self.base_timeout = base_timeout
        self.min_timeout = min_timeout
        self.max_timeout = max_timeout
        self.tokens_per_second = tokens_per_second
        self.logger = logger or setup_logger("chllm.providers.google_genai")
        self.api_version = api_version
        self.supports_vision = model_supports_vision(model) if supports_vision is None else supports_vision

        if client is not None:
            self._client = client
        else:
            self._client = self._init_client()

    def _init_client(self) -> Any:
        """Инициализирует клиент google-genai с настройками прокси и HTTP."""
        try:
            from google import genai
            from google.genai import types
        except ImportError as err:
            raise ImportError(
                "Для использования GoogleGenAIProvider необходимо установить пакет google-genai: "
                "pip install 'chllm[gemini]' или pip install google-genai"
            ) from err

        http_options: Any = None
        if self.proxy_url or self.api_version is not None:
            options_kwargs: dict[str, Any] = {}
            if self.api_version is not None:
                options_kwargs["api_version"] = self.api_version
            if self.proxy_url:
                httpx_config: dict[str, Any] = {
                    "http2": False,
                    "headers": {"Connection": "close"},
                    "proxy": self.proxy_url,
                }
                options_kwargs["client_args"] = httpx_config
                options_kwargs["async_client_args"] = httpx_config
            http_options = types.HttpOptions(**options_kwargs)

        return genai.Client(api_key=self.api_key, http_options=http_options)

    def calculate_dynamic_timeout(
        self,
        expected_output_tokens: int,
        base_timeout: float | None = None,
        min_timeout: float | None = None,
        max_timeout: float | None = None,
        tokens_per_second: float | None = None,
    ) -> float:
        """Рассчитывает плавающий таймаут ожидания ответа ИИ в зависимости от объема вывода.

        Args:
            expected_output_tokens: Оценочное количество выходных токенов.
            base_timeout: Базовый резерв времени (сек).
            min_timeout: Минимальный порог таймаута (сек).
            max_timeout: Максимальный потолок таймаута (сек).
            tokens_per_second: Пессимистичная скорость генерации (токенов/сек).

        Returns:
            Рассчитанный таймаут в секундах.
        """
        base = self.base_timeout if base_timeout is None else base_timeout
        min_t = self.min_timeout if min_timeout is None else min_timeout
        max_t = self.max_timeout if max_timeout is None else max_timeout
        tps = self.tokens_per_second if tokens_per_second is None else tokens_per_second

        dynamic_val = base + (expected_output_tokens / tps)
        return max(min_t, min(dynamic_val, max_t))

    def _build_config(
        self,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
    ) -> Any:
        """Создает объект конфигурации генерации для Google GenAI SDK.

        Args:
            system_instruction: Системная инструкция.
            thinking_level: Уровень размышлений (LOW, MEDIUM, HIGH, MINIMAL).
            thinking_budget: Бюджет токенов на размышления.

        Returns:
            Объект GenerateContentConfig или аналогичная структура.
        """
        sys_prompt = system_instruction if system_instruction is not None else self.system_instruction

        try:
            from google.genai import types

            thinking_config: types.ThinkingConfig | None = None
            if thinking_level is not None or thinking_budget is not None:
                level: types.ThinkingLevel | None = None
                if thinking_level is not None:
                    if isinstance(thinking_level, types.ThinkingLevel):
                        level = thinking_level
                    elif isinstance(thinking_level, str):
                        try:
                            level = types.ThinkingLevel[thinking_level.upper()]
                        except (KeyError, AttributeError):
                            level = None
                thinking_config = types.ThinkingConfig(thinking_level=level, thinking_budget=thinking_budget)

            return types.GenerateContentConfig(
                system_instruction=sys_prompt if sys_prompt else None,
                max_output_tokens=self.max_output_tokens,
                temperature=self.temperature,
                thinking_config=thinking_config,
                safety_settings=[
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                ],
            )
        except ImportError:
            # Fallback для тестов и сред без google-genai
            cfg: dict[str, Any] = {
                "system_instruction": sys_prompt,
                "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature,
            }
            if thinking_level is not None or thinking_budget is not None:
                cfg["thinking_config"] = {
                    "thinking_level": thinking_level,
                    "thinking_budget": thinking_budget,
                }
            return cfg

    def handle_api_error(self, e: BaseException) -> NoReturn:
        """Универсальный метод интеллектуального разбора ошибок от Gemini SDK.

        Делегирует классификацию в ``handle_gemini_api_error``.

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
        handle_gemini_api_error(e)

    async def generate(
        self,
        prompt: str = "",
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        expected_output_tokens: int | None = None,
        *,
        contents: Any | None = None,
    ) -> str:
        """Выполняет запрос к Gemini API с динамическим таймаутом и fallback для thinking.

        Args:
            prompt: Текст пользовательского запроса.
            system_instruction: Опциональная системная инструкция.
            thinking_level: Уровень размышлений (LOW, MEDIUM, HIGH, MINIMAL).
            thinking_budget: Бюджет токенов на размышления (0 для отключения).
            expected_output_tokens: Ожидаемый объем ответа для расчета таймаута.
            contents: Готовый объект contents (Content или список Part) для мультимодального запроса.

        Returns:
            Сгенерированный текст ответа модели.
        """
        # 0. Проверка изображений в contents до обращения к SDK (включая повтор без thinking)
        if contents is not None:
            self._ensure_native_vision_supported(contents)

        # 1. Определение параметров thinking
        supports_thinking = model_supports_thinking(self.model)
        eff_level = thinking_level
        eff_budget = thinking_budget

        if supports_thinking:
            if eff_level is None and eff_budget is None and self.thinking_config is not None:
                eff_level = self.thinking_config.thinking_level
                eff_budget = self.thinking_config.thinking_budget
        else:
            eff_level = None
            eff_budget = None

        config = self._build_config(
            system_instruction=system_instruction,
            thinking_level=eff_level,
            thinking_budget=eff_budget,
        )

        # 2. Расчет динамического таймаута
        if expected_output_tokens is not None:
            est_tokens = expected_output_tokens
        elif contents is not None:
            est_tokens = max(1500, int(_estimate_contents_text_length(contents) / 4.0))
        else:
            est_tokens = max(1500, int(len(prompt) / 4.0))
        dynamic_timeout = self.calculate_dynamic_timeout(est_tokens)

        # 3. Вызов API с автоматическим повтором при сбое thinking
        try:
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self.model,
                        contents=contents if contents is not None else prompt,
                        config=config,
                    ),
                    timeout=dynamic_timeout,
                )
            except Exception as call_err:
                if (eff_level is not None or eff_budget is not None) and "thinking" in str(call_err).lower():
                    self.logger.warning(
                        "Модель %s отклонила thinking_config: %s. Повтор без параметров thinking.",
                        self.model,
                        call_err,
                    )
                    fallback_config = self._build_config(
                        system_instruction=system_instruction,
                        thinking_level=None,
                        thinking_budget=None,
                    )
                    response = await asyncio.wait_for(
                        self._client.aio.models.generate_content(
                            model=self.model,
                            contents=contents if contents is not None else prompt,
                            config=fallback_config,
                        ),
                        timeout=dynamic_timeout,
                    )
                else:
                    raise call_err

            # 4. Проверка блокировки или пустого ответа
            response_text = getattr(response, "text", None) if response is not None else None
            if not response or response_text is None or (isinstance(response_text, str) and not response_text.strip()):
                feedback = getattr(response, "prompt_feedback", None)
                finish_reason = _get_gemini_finish_reason(response)
                if feedback:
                    raise ContentBlockedError(f"Ответ от Gemini пустой. Фидбек безопасности: {feedback}")
                blocking_reasons = {
                    "SAFETY",
                    "PROHIBITED_CONTENT",
                    "BLOCKLIST",
                    "SPII",
                    "IMAGE_SAFETY",
                    "RECITATION",
                    "MODEL_ARMOR",
                    "IMAGE_PROHIBITED_CONTENT",
                    "IMAGE_RECITATION",
                }
                if finish_reason is not None and finish_reason.upper() in blocking_reasons:
                    raise ContentBlockedError(
                        f"Ответ от Gemini заблокирован фильтром безопасности (finish_reason={finish_reason})."
                    )
                content_length = len(response_text) if isinstance(response_text, str) else 0
                raise EmptyResponseError(
                    f"Ответ от Gemini пустой (finish_reason={finish_reason}, content_length={content_length}).",
                    finish_reason=finish_reason,
                    content_length=content_length,
                    raw_fragment=_build_gemini_raw_fragment(response),
                    provider="google_genai",
                )

            return str(response_text)

        except Exception as e:
            self.handle_api_error(e)

    def _ensure_vision_supported(self, messages: Sequence[Mapping[str, Any]]) -> None:
        """Проверяет, допустимы ли изображения в сообщениях при ``supports_vision=False``.

        Args:
            messages: Сообщения с ролями и контентом.

        Raises:
            UnsupportedCapabilityError: Если в сообщениях есть изображения, а модель их не поддерживает.
        """
        if self.supports_vision is not False:
            return
        if messages_contain_images(messages):
            raise UnsupportedCapabilityError(f"Модель '{self.model}' не поддерживает vision/изображения")

    @staticmethod
    def _field(obj: Any, key: str) -> Any:
        """Читает поле объекта или словаря (Content/Part или их словарная форма)."""
        if isinstance(obj, Mapping):
            return obj.get(key)
        return getattr(obj, key, None)

    def _ensure_native_vision_supported(self, value: Any) -> None:
        """Проверяет Content/Part (и их Mapping-формы) на изображения при ``supports_vision=False``.

        Args:
            value: Content, Part, словарь или список таковых.

        Raises:
            UnsupportedCapabilityError: Если найден image-фрагмент при запрете vision.
        """
        if self.supports_vision is not False:
            return
        items = value if isinstance(value, list) else [value]
        for item in items:
            parts = self._field(item, "parts") or [item]
            for part in parts:
                for blob_attr in ("inline_data", "inlineData", "file_data", "fileData"):
                    blob = self._field(part, blob_attr)
                    if blob is None:
                        continue
                    mime = self._field(blob, "mime_type") or self._field(blob, "mimeType") or ""
                    if isinstance(mime, str) and mime.startswith("image/"):
                        raise UnsupportedCapabilityError(f"Модель '{self.model}' не поддерживает vision/изображения")

    def _merge_system_instruction(self, instruction: str | None) -> str | None:
        """Объединяет инструкцию экземпляра с инструкцией запроса, не теряя первую.

        Args:
            instruction: Системная инструкция, переданная в запросе.

        Returns:
            Объединённая инструкция или None, если обе отсутствуют.
        """
        parts = [part for part in (self.system_instruction, instruction) if part]
        return "\n\n".join(parts) if parts else None

    async def _generate_from_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        system_instruction: str | None = None,
    ) -> str:
        """Преобразует сообщения Chat API в contents Gemini и выполняет запрос.

        Сообщения с ролью ``system`` извлекаются в параметр ``system_instruction``
        и не передаются как пользовательский текст.

        Args:
            messages: Сообщения с ролями и контентом.
            system_instruction: Системная инструкция из параметров запроса.

        Returns:
            Строковый ответ модели.
        """
        self._ensure_vision_supported(messages)
        message_system, dialog = split_gemini_system_instruction(messages)
        parts = [part for part in (str(system_instruction) if system_instruction else None, message_system) if part]
        merged_system = self._merge_system_instruction("\n\n".join(parts) if parts else None)
        contents = build_gemini_contents_from_messages(dialog)
        if not contents:
            return await self.generate("", system_instruction=merged_system)
        return await self.generate(contents=contents, system_instruction=merged_system)

    async def execute(self, data: object) -> str:
        """Выполняет запрос к LLM в рамках протокола LLMProvider.

        Args:
            data: Строка, список сообщений, словарь или structured-контент Gemini.

        Returns:
            Строковый ответ модели.
        """
        if isinstance(data, str):
            return await self.generate(data)
        if isinstance(data, list):
            if not data:
                return await self.generate("")
            if all(isinstance(item, str) for item in data):
                return await self.generate("\n".join(data))
            if all(isinstance(item, dict) for item in data):
                return await self._generate_from_messages(data)
            coerced_list = coerce_gemini_contents(data)
            if coerced_list is not None:
                self._ensure_native_vision_supported(coerced_list)
                return await self.generate(contents=coerced_list)
            raise InvalidRequestError(
                "Список данных должен состоять только из строк, словарей сообщений или Content/Part Gemini."
            )
        if isinstance(data, dict):
            if isinstance(data.get("messages"), list):
                messages_data = data["messages"]
                if not all(isinstance(item, Mapping) for item in messages_data):
                    raise InvalidRequestError("Список messages должен состоять только из словарей сообщений.")
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                return await self._generate_from_messages(messages_data, system_instruction=sys_prompt)
            if "role" in data and "content" in data:
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                message_data = {
                    key: value for key, value in data.items() if key not in ("system_instruction", "system_prompt")
                }
                return await self._generate_from_messages(
                    [message_data], system_instruction=str(sys_prompt) if sys_prompt else None
                )
            prompt = str(data.get("prompt") or data.get("content") or data)
            sys_prompt = data.get("system_instruction") or data.get("system_prompt")
            merged = self._merge_system_instruction(str(sys_prompt) if sys_prompt else None)
            return await self.generate(prompt, system_instruction=merged)
        coerced = coerce_gemini_contents(data)
        if coerced is not None:
            self._ensure_native_vision_supported(coerced)
            return await self.generate(contents=coerced)
        return await self.generate(str(data))

    def pack_single_prompt(self, prompt: str) -> str:
        """Упаковывает строку промпта в формат запроса Gemini.

        Args:
            prompt: Текст промпта.

        Returns:
            Строка промпта.
        """
        return prompt

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[ImageInput]) -> Any:
        """Упаковывает промпт и изображения в Content Gemini.

        Args:
            prompt: Текст промпта.
            images: Последовательность изображений.

        Returns:
            Объект types.Content с ролью user и частями Part.
        """
        return build_gemini_content(prompt, images)

    async def check_connection(self) -> tuple[bool, str]:
        """Проверяет соединение с API и валидность ключа/модели.

        Returns:
            Кортеж (успех, текстовое сообщение).
        """
        try:
            if hasattr(self._client, "aio") and hasattr(self._client.aio, "models"):
                # Запрашиваем первую страницу списка моделей
                model_iter = await self._client.aio.models.list(config={"page_size": 1})
                if hasattr(model_iter, "__aiter__"):
                    async for _ in model_iter:
                        break
            return True, "Успешно: соединение с Gemini API установлено."
        except Exception as e:
            try:
                self.handle_api_error(e)
            except Exception as parsed_err:
                return False, f"Ошибка Gemini API: {parsed_err}"

    async def close(self) -> None:
        """Асинхронно закрывает ресурсы HTTP-клиента Gemini SDK."""
        try:
            if hasattr(self._client, "aio") and hasattr(self._client.aio, "aclose"):
                await self._client.aio.aclose()
        except Exception as e:
            self.logger.warning("Ошибка при закрытии ресурсов GeminiProvider: %s", e)
