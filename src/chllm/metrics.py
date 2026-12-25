"""
Модуль для работы с метриками и подсчета токенов в запросах к LLM.
"""

import json
import math
import threading
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field, computed_field

from ._logging import setup_logger

logger = setup_logger("chllm.metrics")

# Предел ожидания сетевой загрузки кодировки tiktoken (в tiktoken 0.7.0
# requests.get вызывается без timeout, поэтому зависание контролируем сами).

_TIKTOKEN_LOAD_TIMEOUT = 10.0
_loader_lock = threading.Lock()
_pending_load_thread: threading.Thread | None = None


def _load_with_timeout(factory: Callable[[], Any], timeout: float) -> Any:
    """Выполняет загрузку в отдельном потоке с ограничением времени ожидания.

    Одновременно допускается только одна фоновая загрузка: пока предыдущая
    не завершилась (например, зависла в сети), новые потоки не создаются.

    Args:
        factory: Функция загрузки без аргументов.
        timeout: Максимальное время ожидания в секундах.

    Returns:
        Результат функции загрузки.

    Raises:
        TimeoutError: Если загрузка не завершилась за отведённое время
            или прошлая загрузка всё ещё выполняется.
    """
    global _pending_load_thread
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["value"] = factory()
        except BaseException as exc:  # пробрасываем исходное исключение загрузки
            outcome["error"] = exc

    with _loader_lock:
        if _pending_load_thread is not None and _pending_load_thread.is_alive():
            raise TimeoutError("Предыдущая загрузка кодировки ещё не завершилась.")
        thread = threading.Thread(target=_target, name="chllm-tiktoken-loader", daemon=True)
        _pending_load_thread = thread
        thread.start()

    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"Загрузка кодировки tiktoken превысила лимит {timeout:.1f}с.")

    with _loader_lock:
        if _pending_load_thread is thread:
            _pending_load_thread = None
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


class UsageMetrics(BaseModel):
    """Модель для хранения данных об использовании токенов.

    Attributes:
        prompt_tokens: Количество токенов в запросе.
        candidates_tokens: Количество токенов в ответе.
    """

    prompt_tokens: int = Field(default=0, ge=0)
    candidates_tokens: int = Field(default=0, ge=0)

    def __init__(self, **data: Any) -> None:
        if "completion_tokens" in data and "candidates_tokens" not in data:
            data["candidates_tokens"] = data.pop("completion_tokens")
        super().__init__(**data)

    @property
    def completion_tokens(self) -> int:
        """Псевдоним для candidates_tokens, принятый в OpenAI API."""
        return self.candidates_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        """Вычисляет общую сумму токенов (вычисляемое поле)."""
        return self.prompt_tokens + self.candidates_tokens


class TokenCounter:
    """Универсальный калькулятор для оценки количества токенов.

    Поддерживает различные стратегии подсчета: от простой эвристики
    до использования библиотек-токенизаторов.
    """

    def __init__(
        self, strategy: str = "heuristic", model: str | None = None, chars_per_token: dict[str, float] | None = None
    ):
        """Инициализирует счетчик.

        Args:
            strategy: Стратегия подсчета ("heuristic", "tiktoken").
            model: Имя модели для точного подбора токенизатора.
            chars_per_token: Кастомные коэффициенты символов на токен.
        """
        self._strategy = strategy
        self._model = model
        self._encoding: Any | None = None
        self._encoding_loaded = False
        self._encoding_lock = threading.Lock()

        # Константы по умолчанию (символов на токен)
        default_ratios = {"en": 2.5, "ru": 2.5, "default": 3.5}

        # Объединяем дефолты с пользовательскими настройками
        self._chars_per_token = default_ratios
        if chars_per_token:
            self._chars_per_token.update(chars_per_token)

    def count(self, data: Any, language: str | None = None) -> int:
        """Подсчитывает или оценивает количество токенов в данных.

        Args:
            data: Текст, словарь или список данных для подсчета.
            language: Код языка. Если None, используется коэффициент 'default'.

        Returns:
            Оценочное или точное количество токенов.
        """
        if data is None:
            return 0

        # Превращаем данные в строку для оценки
        text = self._to_string(data)

        if self._strategy == "tiktoken":
            encoding = self._get_tiktoken_encoding()
            if encoding is not None:
                # Буквальные спецпоследовательности (например, <|endoftext|>) считаем обычным текстом.
                return len(encoding.encode(text, disallowed_special=()))

        # Если язык не указан, используем 'default'
        return self._heuristic_count(text, language or "default")

    def estimate_completion_tokens(
        self, items: list[str], scaling_factor: float = 1.2, per_item_overhead_chars: int = 50, language: str = "ru"
    ) -> int:
        """Оценивает примерное количество токенов в будущем ответе (Completion) ИИ.

        Полезно для планирования лимитов и логирования ожидаемой нагрузки.

        Args:
            items: Список исходных строк (элементов), которые будут обработаны.
            scaling_factor: Коэффициент изменения объема текста (1.2 для перевода, 0.5 для суммаризации).
            per_item_overhead_chars: Технический оверхед на один элемент (структура JSON).
            language: Ожидаемый язык ответа.

        Returns:
            Приблизительное количество токенов в ответе.
        """
        if not items:
            return 0

        total_chars: float = 0.0
        for text in items:
            # Считаем длину результата + оверхед
            item_len = len(text) * scaling_factor
            total_chars += item_len + per_item_overhead_chars

        # Заполнитель из пробелов оцениваем эвристикой: точная токенизация пробелов занижает прогноз.
        return self._heuristic_count(" " * int(total_chars), language)

    def _get_tiktoken_encoding(self) -> Any | None:
        """Лениво загружает кодировку tiktoken для выбранной модели.

        Returns:
            Объект Encoding или None, если tiktoken не установлен,
            кодировку не удалось загрузить или модель неизвестна.
        """
        if self._encoding_loaded:
            return self._encoding
        with self._encoding_lock:
            if self._encoding_loaded:
                return self._encoding
            try:
                self._encoding = self._load_tiktoken_encoding()
            except Exception as exc:
                logger.warning("Не удалось загрузить кодировку tiktoken: %s. Используется эвристика.", exc)
                self._encoding = None
            finally:
                self._encoding_loaded = True
            return self._encoding

    def _load_tiktoken_encoding(self) -> Any | None:
        """Загружает кодировку tiktoken (вызывается под блокировкой экземпляра).

        Returns:
            Объект Encoding или None, если загрузка не удалась.
        """
        try:
            import tiktoken
        except ImportError:
            logger.warning("Пакет tiktoken не установлен. Используется эвристическая оценка токенов.")
            return None

        try:
            self._encoding = _load_with_timeout(
                lambda: tiktoken.encoding_for_model(self._model or "gpt-4"),
                _TIKTOKEN_LOAD_TIMEOUT,
            )
        except (KeyError, ValueError) as exc:
            logger.warning(
                "Не удалось подобрать кодировку tiktoken для модели %s: %s. Пробую cl100k_base.",
                self._model,
                exc,
            )
            try:
                self._encoding = _load_with_timeout(
                    lambda: tiktoken.get_encoding("cl100k_base"),
                    _TIKTOKEN_LOAD_TIMEOUT,
                )
            except TimeoutError as fallback_exc:
                logger.warning(
                    "Загрузка запасной кодировки cl100k_base превысила лимит %.1fс: %s. Используется эвристика.",
                    _TIKTOKEN_LOAD_TIMEOUT,
                    fallback_exc,
                )
                self._encoding = None
            except (KeyError, ValueError) as fallback_exc:
                logger.warning(
                    "Не удалось загрузить кодировку cl100k_base: %s. Используется эвристика.",
                    fallback_exc,
                )
                self._encoding = None
            except OSError as exc:
                logger.warning(
                    "Не удалось загрузить запасную кодировку cl100k_base: %s. Используется эвристика.",
                    exc,
                )
                self._encoding = None
        except TimeoutError as exc:
            logger.warning(
                "Загрузка кодировки tiktoken для модели %s превысила лимит %.1fс: %s. Используется эвристика.",
                self._model,
                _TIKTOKEN_LOAD_TIMEOUT,
                exc,
            )
            self._encoding = None
        except OSError as exc:
            logger.warning(
                "Не удалось загрузить кодировку tiktoken для модели %s: %s. Используется эвристика.",
                self._model,
                exc,
            )
            self._encoding = None
        return self._encoding

    def _heuristic_count(self, text: str, language: str) -> int:
        """Оценивает количество токенов по количеству символов."""
        chars_per_token = self._chars_per_token.get(language, self._chars_per_token["default"])
        if chars_per_token <= 0:
            return 0
        return math.ceil(len(text) / chars_per_token)

    @staticmethod
    def _to_string(data: Any) -> str:
        """Приводит любые входные данные к строковому виду."""
        if isinstance(data, str):
            return data
        if isinstance(data, (dict, list)):
            return json.dumps(data, ensure_ascii=False)
        return str(data)
