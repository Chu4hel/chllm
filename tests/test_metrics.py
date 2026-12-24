from __future__ import annotations

import os
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from chllm.metrics import TokenCounter, UsageMetrics


def test_usage_metrics_initialization():
    metrics = UsageMetrics(prompt_tokens=10, candidates_tokens=5)
    assert metrics.prompt_tokens == 10
    assert metrics.candidates_tokens == 5
    assert metrics.total_tokens == 15


def test_heuristic_token_counter_english():
    # Эвристика по умолчанию: 2.5 символа на токен
    counter = TokenCounter(strategy="heuristic")
    text = "Hello world"  # 11 символов
    # 11 / 2.5 = 4.4 -> 5 (округление вверх)
    assert counter.count(text, language="en") == 5


def test_heuristic_token_counter_russian():
    # Эвристика по умолчанию: 2.5 символа на токен
    counter = TokenCounter(strategy="heuristic")
    text = "Привет мир"  # 10 символов
    # 10 / 2.5 = 4
    assert counter.count(text, language="ru") == 4


def test_token_counter_with_custom_ratios():
    # Тест ручной настройки коэффициентов
    counter = TokenCounter(chars_per_token={"en": 4.0, "ru": 1.5})

    # English: 11 / 4.0 = 2.75 -> 3
    assert counter.count("Hello world", language="en") == 3

    # Russian: 10 / 1.5 = 6.66 -> 7
    assert counter.count("Привет мир", language="ru") == 7


def test_token_counter_with_dict():
    # Подсчет токенов в словаре (JSON-структуре)
    # JSON: '{"key": "value"}' -> 16 символов
    # По умолчанию используется 3.5 для неизвестных языков/структур
    counter = TokenCounter(strategy="heuristic")
    data = {"key": "value"}
    # 16 / 3.5 = 4.57 -> 5
    assert counter.count(data) == 5


class _FakeEncoding:
    """Фейковая кодировка tiktoken с фиксированным числом токенов."""

    def __init__(self, tokens: int) -> None:
        self._tokens = tokens

    def encode(self, text: str, disallowed_special: object = ()) -> list[int]:
        return list(range(self._tokens))


def _install_fake_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
    *,
    encoding_for_model: Callable[[str], Any],
    get_encoding: Callable[[str], Any] | None = None,
) -> types.ModuleType:
    """Подменяет модуль tiktoken фейком в sys.modules на время теста."""
    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = encoding_for_model  # type: ignore[attr-defined]
    fake_module.get_encoding = get_encoding or (lambda name: _FakeEncoding(tokens=1))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    return fake_module


def test_tiktoken_counter():
    pytest.importorskip("tiktoken")
    # Сетевую проверку выполняем в отдельном процессе: при тайм-ауте он
    # завершается, не оставляя живой поток загрузки в текущем процессе.
    script = (
        "import sys\n"
        "try:\n"
        "    from chllm.metrics import TokenCounter\n"
        "    counter = TokenCounter(strategy='tiktoken', model='gpt-4')\n"
        "    encoding = counter._get_tiktoken_encoding()\n"
        "except Exception as exc:\n"
        "    print(f'UNAVAILABLE: {type(exc).__name__}: {exc}')\n"
        "    sys.exit(0)\n"
        "if encoding is None:\n"
        "    print('UNAVAILABLE')\n"
        "    sys.exit(0)\n"
        "print(f'VALUE={counter.count(\"Hello world\")}')\n"
    )
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("Кодировка tiktoken недоступна без сети или кеша (тайм-аут)")
    if result.returncode != 0:
        raise AssertionError(f"Проверка tiktoken завершилась ошибкой: {result.stderr}")
    output = result.stdout.strip()
    if output.startswith("VALUE="):
        assert int(output.split("=", 1)[1]) == 2
        return
    pytest.skip(f"Кодировка tiktoken недоступна без сети или кеша: {output}")


def test_tiktoken_uses_encoding_tokens(monkeypatch: pytest.MonkeyPatch):
    requested_models: list[str] = []

    def encoding_for_model(model: str) -> _FakeEncoding:
        requested_models.append(model)
        return _FakeEncoding(tokens=3)

    _install_fake_tiktoken(monkeypatch, encoding_for_model=encoding_for_model)
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    assert counter.count("Hello world") == 3
    assert requested_models == ["gpt-4"]


def test_tiktoken_falls_back_to_cl100k_base_for_unknown_model(monkeypatch: pytest.MonkeyPatch):
    requested_encodings: list[str] = []

    def encoding_for_model(model: str) -> Any:
        raise KeyError(model)

    def get_encoding(name: str) -> _FakeEncoding:
        requested_encodings.append(name)
        return _FakeEncoding(tokens=2)

    _install_fake_tiktoken(monkeypatch, encoding_for_model=encoding_for_model, get_encoding=get_encoding)
    counter = TokenCounter(strategy="tiktoken", model="unknown-model")
    assert counter.count("Hello world") == 2
    assert requested_encodings == ["cl100k_base"]


def test_tiktoken_encoding_is_loaded_once(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def encoding_for_model(model: str) -> _FakeEncoding:
        calls.append(model)
        return _FakeEncoding(tokens=2)

    _install_fake_tiktoken(monkeypatch, encoding_for_model=encoding_for_model)
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    assert counter.count("one") == 2
    assert counter.count("two") == 2
    assert calls == ["gpt-4"]


def test_tiktoken_falls_back_to_heuristic_without_package(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    # Эвристика: 11 символов / 2.5 -> 5 токенов
    assert counter.count("Hello world", language="en") == 5


@pytest.mark.parametrize("error_type", [ConnectionError, OSError])
def test_tiktoken_falls_back_to_heuristic_on_encoding_for_model_network_error(
    monkeypatch: pytest.MonkeyPatch, error_type: type[OSError]
):
    def encoding_for_model(model: str) -> Any:
        raise error_type("proxy connection failed")

    _install_fake_tiktoken(monkeypatch, encoding_for_model=encoding_for_model)
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    # Сетевая ошибка загрузки кодировки не должна ронять подсчёт: уходим в эвристику
    assert counter.count("Hello world", language="en") == 5


@pytest.mark.parametrize("error_type", [ConnectionError, OSError])
def test_tiktoken_falls_back_to_heuristic_on_get_encoding_network_error(
    monkeypatch: pytest.MonkeyPatch, error_type: type[OSError]
):
    def encoding_for_model(model: str) -> Any:
        raise KeyError(model)

    def get_encoding(name: str) -> Any:
        raise error_type("network unreachable")

    _install_fake_tiktoken(monkeypatch, encoding_for_model=encoding_for_model, get_encoding=get_encoding)
    counter = TokenCounter(strategy="tiktoken", model="unknown-model")
    assert counter.count("Hello world", language="en") == 5
