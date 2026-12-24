"""Единая настройка логирования: chutils.setup_logger с fallback на стандартный logging."""

from __future__ import annotations

from typing import Any

try:
    from chutils.logger import setup_logger
except ImportError:
    import logging  # chutils: ignore[ChutilsIntegrationRule]

    def setup_logger(name: str = "chllm") -> Any:
        """Создает резервный логгер, если chutils не установлен.

        Args:
            name: Имя логгера.

        Returns:
            Экземпляр стандартного логгера.
        """
        return logging.getLogger(name)


__all__ = ["setup_logger"]
