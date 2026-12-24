"""Провайдер для OpenAI-совместимых API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from ..exceptions import ContentBlockedError, EmptyResponseError, InvalidRequestError, UnsupportedCapabilityError
from ..multimodal import ImageInput, build_openai_multimodal_messages, messages_contain_images
from .error_handling import build_openai_raw_fragment, build_response_fragment, handle_openai_api_error


def _native_content_has_image(value: object) -> bool:
    """Проверяет нативные объекты (например, Gemini Content/Part) на изображения."""
    if isinstance(value, (list, tuple)):
        return any(_native_content_has_image(item) for item in value)
    if isinstance(value, Mapping):
        parts = value.get("parts")
        if isinstance(parts, (list, tuple)):
            return any(_native_content_has_image(part) for part in parts)
        for blob_attr in ("inline_data", "file_data", "inlineData", "fileData"):
            blob = value.get(blob_attr)
            if isinstance(blob, Mapping):
                mime = blob.get("mime_type") or blob.get("mimeType")
                if isinstance(mime, str) and mime.startswith("image/"):
                    return True
        return False
    parts = getattr(value, "parts", None)
    items = parts if isinstance(parts, (list, tuple)) else [value]
    for item in items:
        for blob_attr in ("inline_data", "file_data"):
            blob = getattr(item, blob_attr, None)
            mime = getattr(blob, "mime_type", None) if blob is not None else None
            if isinstance(mime, str) and mime.startswith("image/"):
                return True
    return False


class OpenAICompatibleProvider:
    """Провайдер для любых клиентов, совместимых с OpenAI Chat Completions API.

    Работает с AsyncOpenAI, LiteLLM, Ollama, vLLM, DeepSeek и др.
    Не требует жесткой зависимости от пакета openai в проекте.
    """

    # Список строк трактуется как единый промпт (склейка через "\n"), а не батч задач.
    supports_batch_lists = False

    def __init__(
        self,
        client: Any,
        model: str,
        temperature: float = 0.0,
        extra_kwargs: dict[str, Any] | None = None,
        supports_vision: bool | None = None,
    ) -> None:
        """Инициализирует провайдер.

        Args:
            client: Экземпляр асинхронного клиента (например, AsyncOpenAI).
            model: Имя модели (например, 'gpt-4o-mini', 'deepseek-chat').
            temperature: Температура генерации.
            extra_kwargs: Дополнительные аргументы для client.chat.completions.create.
            supports_vision: Явный признак поддержки изображений (None — не задан).
        """
        self.client = client
        self.model = model
        self.temperature = temperature
        self.extra_kwargs = extra_kwargs or {}
        self.supports_vision = supports_vision

    async def execute(self, data: object) -> str:
        """Выполняет запрос к OpenAI-совместимому API.

        Поддерживаемые формы ``data`` совпадают с семантикой остальных провайдеров:

        - ``str`` — одиночное пользовательское сообщение;
        - ``list[str]`` — строки, склеиваются через ``"\\n"`` в одно сообщение;
        - ``list[dict]`` — готовый список сообщений Chat API;
        - ``dict`` с ``messages`` и опциональными ``system_instruction``/``system_prompt``;
        - ``dict`` с ``role`` и ``content`` — одно сообщение;
        - ``dict`` с ``prompt``/``content`` и опциональными ``system_instruction``/``system_prompt``;
        - прочие объекты — преобразуются в строку пользовательского сообщения.

        Args:
            data: Данные запроса в одной из поддерживаемых форм.

        Returns:
            Текстовое содержимое первого ответа модели.

        Raises:
            InvalidRequestError: Если список содержит элементы неподдерживаемых типов.
            EmptyResponseError: Если ответ не содержит текста; ошибка включает finish_reason и фрагмент.
            ContentBlockedError: Если ответ заблокирован фильтром безопасности (finish_reason=content_filter).
            CHLLMError: Классифицированные ошибки клиента (авторизация, лимиты, сеть и т.п.).
        """
        messages: list[dict[str, Any]]
        if isinstance(data, str):
            messages = [{"role": "user", "content": data}]
        elif isinstance(data, list):
            if not data:
                messages = [{"role": "user", "content": ""}]
            elif all(isinstance(item, dict) for item in data):
                messages = data
            elif all(isinstance(item, str) for item in data):
                messages = [{"role": "user", "content": "\n".join(data)}]
            else:
                if _native_content_has_image(data):
                    raise UnsupportedCapabilityError(
                        f"Модель '{self.model}' не поддерживает нативные объекты с изображениями"
                    )
                raise InvalidRequestError("Список данных должен состоять только из строк или словарей сообщений.")
        elif isinstance(data, dict):
            if isinstance(data.get("messages"), list):
                messages_data = data["messages"]
                if not all(isinstance(item, Mapping) for item in messages_data):
                    raise InvalidRequestError("Список messages должен состоять только из словарей сообщений.")
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                prepared: list[dict[str, Any]] = [{"role": "system", "content": str(sys_prompt)}] if sys_prompt else []
                prepared.extend(messages_data)
                messages = prepared
            elif "role" in data and "content" in data:
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                message_data = {
                    key: value for key, value in data.items() if key not in ("system_instruction", "system_prompt")
                }
                messages = (
                    [{"role": "system", "content": str(sys_prompt)}, message_data] if sys_prompt else [message_data]
                )
            else:
                prompt = str(data.get("prompt") or data.get("content") or data)
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                messages = [{"role": "system", "content": str(sys_prompt)}] if sys_prompt else []
                messages.append({"role": "user", "content": prompt})
        else:
            if _native_content_has_image(data):
                raise UnsupportedCapabilityError(
                    f"Модель '{self.model}' не поддерживает нативные объекты с изображениями"
                )
            messages = [{"role": "user", "content": str(data)}]

        if self.supports_vision is False and messages_contain_images(messages):
            raise UnsupportedCapabilityError(f"Модель '{self.model}' не поддерживает vision/изображения")

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                **self.extra_kwargs,
            )

            choices = getattr(response, "choices", None)
            if not choices:
                raise EmptyResponseError(
                    "Ответ OpenAI-совместимого API пустой: отсутствует список choices.",
                    finish_reason=None,
                    content_length=0,
                    raw_fragment=build_response_fragment(response),
                    provider="openai",
                )

            choice = choices[0]
            finish_reason_raw = getattr(choice, "finish_reason", None)
            finish_reason = str(finish_reason_raw) if finish_reason_raw is not None else None
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None)
            content_length = len(content) if isinstance(content, str) else 0

            if finish_reason and finish_reason.lower() == "content_filter":
                raise ContentBlockedError(
                    f"Ответ OpenAI-совместимого API заблокирован фильтром безопасности (finish_reason={finish_reason})."
                )

            if not content or (isinstance(content, str) and not content.strip()):
                raise EmptyResponseError(
                    "Ответ OpenAI-совместимого API не содержит текста "
                    f"(finish_reason={finish_reason}, content_length={content_length}).",
                    finish_reason=finish_reason,
                    content_length=content_length,
                    raw_fragment=build_openai_raw_fragment(message),
                    provider="openai",
                )

            return str(content)
        except Exception as e:
            self.handle_api_error(e)

    def handle_api_error(self, e: BaseException) -> NoReturn:
        """Классифицирует ошибки клиента OpenAI-совместимого API.

        Делегирует общую duck-typed классификацию в ``handle_openai_api_error``.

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
        handle_openai_api_error(e)

    def pack_single_prompt(self, prompt: str) -> object:
        """Упаковывает промпт в структуру сообщений Chat API.

        Args:
            prompt: Текст промпта.

        Returns:
            Список со структурой сообщений для OpenAI Chat API.
        """
        return [{"role": "user", "content": prompt}]

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[ImageInput]) -> object:
        """Упаковывает промпт и изображения в сообщения OpenAI Chat API.

        Args:
            prompt: Текст промпта.
            images: Последовательность изображений.

        Returns:
            Список сообщений с content-блоками text и image_url.
        """
        return build_openai_multimodal_messages(prompt, images)
