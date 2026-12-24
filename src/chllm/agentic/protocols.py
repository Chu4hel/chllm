"""Протоколы хранилища сессий и интерактивной очереди задач."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel

from .enums import AgentTaskType
from .models import AgentTask, SessionSnapshot


class ISessionStorage(Protocol):
    """Интерфейс хранилища сессий (Dependency Inversion)."""

    async def save_session(self, snapshot: SessionSnapshot) -> None:
        """Сохраняет или обновляет снимок сессии.

        Args:
            snapshot: Экземпляр SessionSnapshot.
        """
        ...

    async def get_session(self, session_id: str) -> SessionSnapshot | None:
        """Возвращает снимок сессии по ее идентификатору.

        Args:
            session_id: Идентификатор сессии.

        Returns:
            Экземпляр SessionSnapshot или None, если сессия не найдена.
        """
        ...

    async def list_sessions(self, parent_id: str | None = None) -> list[SessionSnapshot]:
        """Возвращает список сессий, опционально фильтруя по родителю.

        Args:
            parent_id: Опциональный ID родительской сессии.

        Returns:
            Список снимков сессий.
        """
        ...

    async def delete_session(self, session_id: str) -> bool:
        """Удаляет сессию из хранилища.

        Args:
            session_id: Идентификатор удаляемой сессии.

        Returns:
            True, если сессия была найдена и удалена, иначе False.
        """
        ...


class IInteractiveQueue(Protocol):
    """Протокол интерактивной очереди задач для Human-in-the-Loop."""

    def register_schema(self, schema_name: str, model_cls: type[BaseModel]) -> None:
        """Регистрирует Pydantic-модель для валидации ответа.

        Args:
            schema_name: Имя схемы.
            model_cls: Класс модели Pydantic.
        """
        ...

    async def enqueue_task(
        self,
        task_id: str,
        title: str,
        prompt: str,
        schema_name: str | None = None,
        task_type: AgentTaskType = AgentTaskType.GENERAL,
        context: dict[str, Any] | None = None,
    ) -> BaseModel | str:
        """Помещает задачу в очередь и ожидает решения от человека.

        Args:
            task_id: Идентификатор задачи.
            title: Заголовок задачи.
            prompt: Текст промпта/инструкции.
            schema_name: Имя схемы ответа.
            task_type: Тип задачи.
            context: Дополнительный контекст.

        Returns:
            Результат выполнения задачи.
        """
        ...

    def resolve_task(self, task_id: str, raw_response: str) -> BaseModel | str:
        """Завершает задачу полученным текстовым ответом с парсингом.

        Args:
            task_id: Идентификатор задачи.
            raw_response: Сырой текст ответа от пользователя или LLM.

        Returns:
            Распарсенный или исходный результат.
        """
        ...

    def cancel_task(self, task_id: str) -> None:
        """Отменяет задачу в очереди.

        Args:
            task_id: Идентификатор задачи.
        """
        ...

    def subscribe(
        self,
        on_added: Callable[[AgentTask], None] | None = None,
        on_resolved: Callable[[str, Any], None] | None = None,
        on_cancelled: Callable[[str], None] | None = None,
    ) -> None:
        """Подписывает обработчики на события изменения очереди.

        Args:
            on_added: Коллбэк добавления задачи.
            on_resolved: Коллбэк завершения задачи.
            on_cancelled: Коллбэк отмены задачи.
        """
        ...
