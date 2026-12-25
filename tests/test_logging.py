"""Тесты настройки логирования chllm._logging."""

from __future__ import annotations

import builtins
import importlib
import logging
from typing import Any

import pytest

import chllm._logging as logging_module


def test_setup_logger_returns_usable_logger() -> None:
    logger = logging_module.setup_logger("chllm.test.logging")
    assert logger is not None
    assert callable(getattr(logger, "info", None))
    assert callable(getattr(logger, "debug", None))


def test_setup_logger_fallback_without_chutils(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chutils.logger" or name.startswith("chutils"):
            raise ImportError("chutils недоступен")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    try:
        fallback_module = importlib.reload(logging_module)
        logger = fallback_module.setup_logger("chllm.fallback.test")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "chllm.fallback.test"
    finally:
        monkeypatch.undo()
        importlib.reload(logging_module)
