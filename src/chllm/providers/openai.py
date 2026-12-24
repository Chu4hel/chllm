"""Провайдер для OpenAI-совместимых API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..exceptions import InvalidRequestError
from ..multimodal import ImageInput, build_openai_multimodal_messages


class OpenAICompatibleProvider:
    """Провайдер для любых клиентов, совместимых с OpenAI Chat Completions API.

    Работает с AsyncOpenAI, LiteLLM, Ollama, vLLM, DeepSeek и др.
    Не требует жесткой зависимости от пакета openai в проекте.
    """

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
                raise InvalidRequestError("Список данных должен состоять только из строк или словарей сообщений.")
        elif isinstance(data, dict):
            if isinstance(data.get("messages"), list):
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                prepared: list[dict[str, Any]] = [{"role": "system", "content": str(sys_prompt)}] if sys_prompt else []
                prepared.extend(data["messages"])
                messages = prepared
            elif "role" in data and "content" in data:
                messages = [data]
            else:
                prompt = str(data.get("prompt") or data.get("content") or data)
                sys_prompt = data.get("system_instruction") or data.get("system_prompt")
                messages = [{"role": "system", "content": str(sys_prompt)}] if sys_prompt else []
                messages.append({"role": "user", "content": prompt})
        else:
            messages = [{"role": "user", "content": str(data)}]

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            **self.extra_kwargs,
        )

        # Извлекаем текст ответа
        if hasattr(response, "choices") and response.choices:
            choice = response.choices[0]
            if hasattr(choice, "message") and hasattr(choice.message, "content"):
                return choice.message.content or ""
        return str(response)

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
