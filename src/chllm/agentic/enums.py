"""Перечисления доменных моделей мультиагентного взаимодействия."""

from enum import StrEnum


class ForkMode(StrEnum):
    """Режим инициализации контекста дочерней агентной сессии."""

    ISOLATED = "isolated"
    INHERIT_PROMPT = "inherit_prompt"
    FORK_HISTORY = "fork_history"


class AgentTaskStatus(StrEnum):
    """Статусы выполнения задачи агентом."""

    PENDING = "pending"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"


class AgentMode(StrEnum):
    """Протокол взаимодействия агента с внешним миром / оператором."""

    API = "api"  # Прямой вызов LLM через API (OpenAI, Anthropic, vLLM, Ollama)
    WEB_CHAT = "web_chat"  # Интерактивный веб-чат Human-in-the-Loop
    BUFFER = "buffer"  # Zero-API файловый буфер (.agent_inbox / .agent_outbox)


class AgentTaskType(StrEnum):
    """Универсальные типы задач агентского взаимодействия."""

    SELF_HEALING = "self_healing"
    CODE_FIX = "code_fix"
    ASSISTANT = "assistant"
    SCORE = "score"
    REPLY = "reply"
    GENERAL = "general"
