"""Провайдер для OpenAI-совместимых API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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

        Args:
            data: Строка, список сообщений или словарь с ключом 'messages'.

        Returns:
            Текстовое содержимое первого ответа модели.
        """
        messages: list[dict[str, Any]]
        if isinstance(data, str):
            messages = [{"role": "user", "content": data}]
        elif isinstance(data, list):
            messages = data
        elif isinstance(data, dict) and "messages" in data:
            messages = data["messages"]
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
