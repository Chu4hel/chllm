"""Pydantic-модели доменных сущностей мультиагентного взаимодействия."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..utils import utc_now
from .enums import AgentTaskStatus, AgentTaskType


class AgentMessage(BaseModel):
    """Сообщение между агентными сессиями (Mailbox payload).

    Attributes:
        sender_id: Идентификатор сессии отправителя.
        recipient_id: Идентификатор сессии получателя.
        content: Текст сообщения или полезная нагрузка.
        timestamp: Время создания сообщения.
        metadata: Дополнительные метаданные сообщения.
    """

    model_config = ConfigDict(frozen=True)

    sender_id: str = Field(..., description="ID сессии отправителя")
    recipient_id: str = Field(..., description="ID сессии получателя")
    content: str = Field(..., description="Текст сообщения или полезная нагрузка")
    timestamp: datetime = Field(default_factory=utc_now, description="Время отправки")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Метаданные")


class SessionSnapshot(BaseModel):
    """Снимок состояния сессии для сериализации и хранения.

    Attributes:
        session_id: Уникальный идентификатор сессии.
        parent_id: Идентификатор родительской сессии (если есть).
        role: Роль или специфика агента (например, "LoreExpert").
        system_prompt: Базовый системный промпт сессии.
        history: История сообщений диалога [{"role": "user/assistant", "content": "..."}].
        created_at: Время создания сессии.
        metadata: Пользовательские метаданные.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str = Field(..., description="Уникальный ID сессии")
    parent_id: str | None = Field(default=None, description="ID родительской сессии")
    role: str = Field(default="Assistant", description="Роль агента")
    system_prompt: str = Field(default="", description="Системный промпт")
    history: list[dict[str, str]] = Field(default_factory=list, description="История диалога")
    created_at: datetime = Field(default_factory=utc_now, description="Время создания")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Метаданные сессии")


class AgentTask(BaseModel):
    """Модель задачи агента в интерактивной очереди или буфере."""

    id: str = Field(..., description="Уникальный идентификатор задачи.")
    title: str = Field(..., description="Заголовок задачи для UI / логов.")
    prompt: str = Field(..., description="Текст промпта или инструкция.")
    schema_name: str | None = Field(
        default=None,
        description="Имя зарегистрированной Pydantic-схемы для парсинга и валидации.",
    )
    task_type: AgentTaskType = Field(
        default=AgentTaskType.GENERAL,
        description="Категория/тип задачи.",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Время создания задачи.",
    )
    status: AgentTaskStatus = Field(
        default=AgentTaskStatus.PENDING,
        description="Текущий статус задачи.",
    )
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Произвольный контекст задачи (метаданные, аргументы, история).",
    )


class AgentStepResult(BaseModel):
    """Результат выполнения одного шага рассуждения или вызова инструмента."""

    step_index: int = Field(..., description="Номер шага агента.")
    raw_response: str | None = Field(
        default=None,
        description="Сырой ответ языковой модели.",
    )
    parsed_data: dict[str, Any] | None = Field(
        default=None,
        description="Структурированные данные после парсинга.",
    )
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Список вызванных инструментов и аргументов.",
    )
    error: str | None = Field(
        default=None,
        description="Текст ошибки, если шаг завершился сбоем.",
    )
