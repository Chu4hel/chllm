"""
Модуль для оркестрации запросов к LLM.
Обеспечивает отказоустойчивость, умные ретраи и автоматическое деление батчей.
"""

from __future__ import annotations

import asyncio
import inspect
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

if TYPE_CHECKING:
    from .skills.domain import SkillDefinition
    from .skills.registry import SkillRegistry
    from .triggers.registry import TriggerRegistry

from ._logging import setup_logger
from .exceptions import (
    ContentBlockedError,
    EmptyResponseError,
    InvalidRequestError,
    ParsingError,
    ProxyConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    UnsupportedCapabilityError,
)
from .multimodal import ImageInput, normalize_image
from .utils import split_batch

T = TypeVar("T")

logger = setup_logger(__name__)


def _is_message_history(data: object) -> bool:
    """Проверяет, является ли список историей сообщений Chat API (неделимой).

    Отличает сообщения от произвольных словарей-записей батча по полям
    ``role`` и ``content``.

    Args:
        data: Данные запроса.

    Returns:
        True, если data — непустой список словарей-сообщений Chat API.
    """
    if not isinstance(data, list) or not data:
        return False
    valid_roles = {"system", "user", "assistant", "tool", "developer"}
    return all(
        isinstance(item, Mapping)
        and "role" in item
        and "content" in item
        and str(item["role"]).strip().lower() in valid_roles
        for item in data
    )


def _extract_text_from_result(result: Any) -> str:
    """Извлекает текстовое содержимое из ответа провайдера.

    Args:
        result: Ответ провайдера (строка, словарь или объект).

    Returns:
        Текстовое содержимое ответа или пустая строка, если текст не найден.
    """
    if isinstance(result, str):
        return result

    def _get_field(obj: Any, fields: Sequence[str]) -> Any:
        for field in fields:
            if isinstance(obj, dict):
                if field in obj:
                    return obj[field]
                continue

            # Если это Mock-объект из unittest.mock
            if hasattr(obj, "_mock_children"):
                # Проверяем явно назначенные атрибуты у Mock
                if field in getattr(obj, "_mock_children", {}) or field in getattr(obj, "__dict__", {}):
                    val = getattr(obj, field)
                    if not (hasattr(val, "_mock_return_value") and val._mock_name and not isinstance(val, str)):
                        return val
                    if isinstance(val, (str, int, float, list, dict)):
                        return val
                continue

            if hasattr(obj, field):
                val = getattr(obj, field, None)
                if val is not None:
                    return val
        return None

    text_fields = ("translated_text", "text", "content", "message", "result", "output")
    container_fields = ("batch", "items", "data", "results", "translations")

    # Проверяем, является ли result контейнером (объект или dict)
    for c_field in container_fields:
        container = _get_field(result, [c_field])
        if container and isinstance(container, (list, tuple)) and len(container) > 0:
            first_item = container[0]
            if isinstance(first_item, str):
                return first_item
            val = _get_field(first_item, text_fields)
            if val is not None:
                return str(val)

    # Совместимость с одиночными объектами-ответами
    single_val = _get_field(result, text_fields)
    if single_val is not None:
        return str(single_val)

    return ""


class LLMProvider(Protocol):
    """Интерфейс для провайдеров LLM, работающих с оркестратором."""

    async def execute(self, data: object) -> object:
        """Выполняет один запрос к LLM (батч или одиночный).

        Встроенные провайдеры придерживаются единой семантики для следующих форм ``data``:

        - ``str`` — одиночный пользовательский промпт;
        - ``list[str]`` — строки склеиваются через ``"\\n"`` в один промпт;
        - ``list[dict]`` — готовый список сообщений Chat API (роль + контент);
        - ``dict`` с ``messages`` (списком сообщений) и опциональными
          ``system_instruction`` / ``system_prompt`` — системное сообщение добавляется первым;
        - ``dict`` с ``role`` и ``content`` — одно сообщение;
        - ``dict`` с ``prompt`` или ``content`` и опциональными
          ``system_instruction`` / ``system_prompt``;
        - прочие объекты — приводятся к строке пользовательского сообщения.

        Провайдеры вправе принимать дополнительные формы (например, ``types.Content`` у Gemini).
        Списки со смешанными или неподдерживаемыми типами элементов приводят к
        :class:`InvalidRequestError`.

        Args:
            data: Данные запроса в одной из поддерживаемых форм.

        Returns:
            Ответ от LLM провайдера.
        """

    def pack_single_prompt(self, prompt: str) -> object:
        """Упаковывает строку промпта в структуру данных, ожидаемую этим провайдером.

        Позволяет библиотеке оставаться универсальной.

        Args:
            prompt: Текст промпта.

        Returns:
            Упакованный объект запроса для провайдера.
        """


class MultimodalLLMProvider(LLMProvider, Protocol):
    """Интерфейс для провайдеров LLM с поддержкой мультимодального ввода."""

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[ImageInput]) -> object:
        """Упаковывает текст и изображения в формат запроса провайдера.

        Args:
            prompt: Текст промпта.
            images: Изображения для запроса.

        Returns:
            Упакованный объект запроса для провайдера.
        """


@dataclass
class RetryStrategy:
    """Конфигурация стратегии повторных попыток."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    use_jitter: bool = True
    respect_retry_delay: bool = False
    retryable_errors: tuple[type[Exception], ...] = (
        RateLimitError,
        ServiceUnavailableError,
        ConnectionError,
        ProxyConnectionError,
    )


class Orchestrator:
    """Универсальный оркестратор для надежного выполнения запросов к LLM."""

    def __init__(self, provider: LLMProvider, strategy: RetryStrategy | None = None, logger: Any | None = None):
        """Инициализирует оркестратор.

        Args:
            provider: Экземпляр провайдера LLM.
            strategy: Стратегия повторных попыток.
            logger: Логгер для записи процесса.
        """
        self._provider = provider
        self._strategy = strategy or RetryStrategy()
        self._logger = logger or setup_logger(__name__)

    async def execute(self, data: Any) -> Any:
        """Выполняет запрос с поддержкой ретраев и деления данных.

        Args:
            data: Данные для отправки (строка или список для батча).

        Returns:
            Результат выполнения запроса.
        """
        return await self._execute_with_retries(data)

    async def execute_single(
        self,
        prompt: str,
        *,
        images: Sequence[ImageInput] | None = None,
    ) -> str:
        """Выполняет одиночный запрос к ИИ и возвращает строковый ответ.

        Библиотека не знает о структуре данных приложения, поэтому делегирует
        упаковку промпта провайдеру через pack_single_prompt или
        pack_multimodal_prompt при наличии изображений.

        Args:
            prompt: Текст промпта для отправки в модель.
            images: Последовательность изображений (bytes, путь, data URL или base64).

        Returns:
            Текстовый ответ модели.

        Raises:
            UnsupportedCapabilityError: Если провайдер не поддерживает изображения.
            CHLLMError: Ошибки вызова провайдера пробрасываются без подавления.
        """
        if not prompt and not images:
            return ""

        if images:
            packer = getattr(self._provider, "pack_multimodal_prompt", None)
            if not callable(packer) or getattr(self._provider, "supports_vision", None) is False:
                raise UnsupportedCapabilityError(
                    f"Провайдер '{type(self._provider).__name__}' не поддерживает vision/изображения"
                )
            request_data = packer(prompt, images)
        else:
            # Провайдер сам знает, как превратить строку в нужный ему объект
            request_data = self._provider.pack_single_prompt(prompt)

        result = await self.execute(request_data)
        return _extract_text_from_result(result)

    async def execute_structured(
        self,
        prompt: str,
        response_model: type[T],
        *,
        max_correction_retries: int = 2,
        container_key: str | None = None,
        container_keys: str | Sequence[str] | None = None,
        field_aliases: Mapping[str, str] | None = None,
        images: Sequence[ImageInput] | None = None,
    ) -> list[T]:
        """Выполняет структурированный запрос с автоматическим циклом самоисправления (Self-Correction).

        Если модель вернула ответ, не прошедший валидацию Pydantic или содержащий битую структуру,
        оркестратор делает повторный запрос с описанием ошибки валидации и просьбой исправить JSON.

        Args:
            prompt: Исходный текст промпта.
            response_model: Pydantic-модель для валидации элементов.
            max_correction_retries: Максимальное количество попыток самоисправления.
            container_key: Имя целевого контейнера (если есть).
            container_keys: Список допустимых ключей контейнера.
            field_aliases: Маппинг алиасов полей.
            images: Последовательность изображений (bytes, путь, data URL или base64).

        Returns:
            Список валидированных объектов целевой модели.

        Raises:
            ParsingError: Если после всех попыток коррекции не удалось получить валидные данные,
                а также сразу при пустом ответе модели (без self-correction).
            UnsupportedCapabilityError: Если провайдер не поддерживает изображения.
            CHLLMError: Ошибки вызова провайдера пробрасываются без self-correction.
        """
        from .parser import RobustLLMParser

        parser = RobustLLMParser(logger=self._logger)
        current_prompt = prompt
        last_response_text = ""
        if images:
            # Сначала проверяем возможность провайдера, чтобы не читать изображения
            # для провайдеров с supports_vision=False.
            packer = getattr(self._provider, "pack_multimodal_prompt", None)
            if not callable(packer) or getattr(self._provider, "supports_vision", None) is False:
                raise UnsupportedCapabilityError(
                    f"Провайдер '{type(self._provider).__name__}' не поддерживает vision/изображения"
                )
            # Снимок изображений на весь цикл самоисправления: файлы читаются один раз.
            # Каждый элемент нормализуется отдельно, чтобы нестандартное изображение
            # (которое может интерпретировать сам провайдер) не отменяло снимок остальных.
            snapshot: list[ImageInput] = []
            for image in images:
                try:
                    snapshot.append(normalize_image(image))
                except (InvalidRequestError, OSError):
                    snapshot.append(image)
            images = tuple(snapshot)

        for correction_attempt in range(max_correction_retries + 1):
            try:
                response_text = await self.execute_single(current_prompt, images=images)
            except EmptyResponseError as exc:
                raise ParsingError(
                    f"Ответ модели пуст (finish_reason={exc.finish_reason}, длина контента={exc.content_length}). {exc}"
                ) from exc
            last_response_text = response_text

            if not response_text.strip():
                raise ParsingError(
                    "Ответ модели пуст (длина 0). Не удалось распарсить валидные элементы модели "
                    f"{getattr(response_model, '__name__', str(response_model))}."
                )

            items = parser.parse_items(
                response_text,
                validation_model=response_model,
                container_key=container_key,
                container_keys=container_keys,
                field_aliases=field_aliases,
            )

            if items:
                return items

            # Если элементы не найдены или не прошли валидацию, готовим запрос на исправление
            if correction_attempt < max_correction_retries:
                self._logger.warning(
                    "Ответ LLM не прошел валидацию структуры %s. Попытка исправления %d/%d.",
                    getattr(response_model, "__name__", str(response_model)),
                    correction_attempt + 1,
                    max_correction_retries,
                )
                current_prompt = (
                    f"{prompt}\n\n"
                    f"--- ПРЕДЫДУЩИЙ ОТВЕТ СОДЕРЖАЛ ОШИБКУ ---\n"
                    f"Твой предыдущий ответ не удалось распарсить или он не соответствовал схеме:\n"
                    f"```\n{response_text[:1000]}\n```\n"
                    f"Пожалуйста, исправь ошибки и верни СТРОГО валидный JSON в соответствии со схемой."
                )

        raise ParsingError(
            f"Не удалось распарсить валидные элементы модели "
            f"{getattr(response_model, '__name__', str(response_model))} после "
            f"{max_correction_retries + 1} попыток. Последний ответ: {last_response_text[:300]}"
        )

    async def _execute_with_retries(self, data: Any) -> Any:
        """Внутренний цикл выполнения запроса с ретраями."""
        last_error = None

        for attempt in range(self._strategy.max_retries + 1):
            try:
                return await self._provider.execute(data)

            except ContentBlockedError:
                # Если контент заблокирован, ретраи бессмысленны,
                # пробуем поделить батч, если это список независимых элементов,
                # но не историю сообщений Chat API и не единый промпт провайдера.
                if self._can_split_list(data):
                    self._logger.warning("Контент заблокирован. Пробую разделить батч.")
                    return await self._split_and_execute(data)
                raise

            except self._strategy.retryable_errors as e:
                last_error = e
                if attempt == self._strategy.max_retries:
                    self._logger.error("Все попытки исчерпаны. Последняя ошибка: %s", e)
                    raise

                # Расчет задержки: учитываем server retry_delay из ошибки при включенном respect_retry_delay
                server_delay = getattr(e, "retry_delay", None)
                if (
                    self._strategy.respect_retry_delay
                    and server_delay is not None
                    and isinstance(server_delay, (int, float))
                    and server_delay > 0
                ):
                    delay = min(float(server_delay), self._strategy.max_delay)
                else:
                    delay = min(
                        self._strategy.base_delay * (self._strategy.exponential_base**attempt),
                        self._strategy.max_delay,
                    )
                    if self._strategy.use_jitter:
                        delay = delay * random.uniform(0.8, 1.2)

                self._logger.warning(
                    "Ошибка при вызове LLM (%s). Попытка %d/%d через %.1fс.",
                    type(e).__name__,
                    attempt + 1,
                    self._strategy.max_retries,
                    delay,
                )
                await asyncio.sleep(delay)

            except Exception as e:
                self._logger.error("Критическая ошибка оркестратора: %s", e)
                raise

        if last_error:
            raise last_error

    def _can_split_list(self, data: object) -> bool:
        """Определяет, можно ли делить список как батч независимых задач.

        Учитывает семантику провайдера: встроенные провайдеры склеивают
        ``list[str]`` в единый промпт и помечены ``supports_batch_lists = False``.

        Args:
            data: Данные запроса.

        Returns:
            True, если список можно разделить на части после блокировки контента.
        """
        if not isinstance(data, list) or len(data) <= 1:
            return False
        if _is_message_history(data):
            return False
        return getattr(self._provider, "supports_batch_lists", True) is not False

    async def _split_and_execute(self, batch: list[Any]) -> list[Any]:
        """Рекурсивно делит батч пополам и выполняет части."""
        if len(batch) <= 1:
            # Если в батче 1 элемент и он заблокирован - пробрасываем ошибку выше
            res = await self._provider.execute(batch)
            return res if isinstance(res, list) else [res]

        part1, part2 = split_batch(batch)

        self._logger.info("Деление батча на части: %d и %d элементов.", len(part1), len(part2))

        # Выполняем обе части (каждая со своими ретраями)
        res1 = await self._execute_with_retries(part1)
        res2 = await self._execute_with_retries(part2)

        # Объединяем результаты.
        # Предполагаем, что результат провайдера для списка - тоже список.
        if isinstance(res1, list) and isinstance(res2, list):
            return res1 + res2

        return [res1, res2]


class AgentOrchestrator(Orchestrator):
    """Расширенный оркестратор для работы в режиме автономного агента.

    Поддерживает цикл "запрос -> вызов инструментов -> результат -> запрос",
    подсистему динамических навыков (Lazy Skills System) и текстовые fallback-триггеры.
    """

    async def execute_tools(
        self,
        response_text: str,
        tools: dict[str, Callable[..., Any]],
        triggers: TriggerRegistry | None = None,
    ) -> str | None:
        """Анализирует текст ответа, и если найдены вызовы инструментов или триггеры, выполняет их.

        Возвращает строку с результатами. Если инструментов нет, возвращает None.

        Args:
            response_text: Текст ответа модели, возможно содержащий вызовы инструментов.
            tools: Словарь доступных функций-инструментов.
            triggers: Опциональный реестр текстовых fallback-триггеров.

        Returns:
            Результаты выполнения инструментов в виде строки или None.
        """
        from .parser import RobustLLMParser

        parser = RobustLLMParser(logger=self._logger)

        tool_calls = parser.parse_tool_calls(response_text, triggers=triggers)
        if not tool_calls:
            return None

        results = []
        for call in tool_calls:
            if call.name in tools:
                self._logger.info("Выполнение инструмента: %s", call.name)
                try:
                    tool_func = tools[call.name]
                    if inspect.iscoroutinefunction(tool_func):
                        res = await tool_func(**call.args)
                    else:
                        res = tool_func(**call.args)
                        if inspect.isawaitable(res):
                            res = await res
                    results.append(f"Result of {call.name}: {res}")
                except Exception as e:
                    self._logger.error("Ошибка при выполнении инструмента %s: %s", call.name, e)
                    results.append(f"Error executing {call.name}: {e}")
            else:
                self._logger.warning("Инструмент %s не найден", call.name)
                results.append(f"Error: Tool {call.name} is not available.")

        return "\n".join(results)

    async def execute_loop(
        self,
        prompt: str,
        tools: dict[str, Callable[..., Any]] | None = None,
        max_iterations: int = 5,
        skills: SkillRegistry | None = None,
        preload_skills: Sequence[str] | None = None,
        triggers: TriggerRegistry | None = None,
    ) -> str:
        """Запускает цикл автономной работы агента с поддержкой инструментов, навыков и триггеров.

        Args:
            prompt: Начальный промпт для ИИ.
            tools: Словарь доступных Python-функций {имя: функция}.
            max_iterations: Максимальное количество итераций (защита от зацикливания).
            skills: Опциональный реестр навыков для ленивой загрузки.
            preload_skills: Список имен навыков для немедленной активации (Zero-RTT).
            triggers: Опциональный реестр текстовых fallback-триггеров.

        Returns:
            Финальный текстовый ответ ИИ.
        """
        from .triggers.registry import TriggerRegistry

        effective_triggers = triggers if triggers is not None else TriggerRegistry.create_default()
        active_tools: dict[str, Callable[..., Any]] = dict(tools or {})
        active_loaded_skills: dict[str, SkillDefinition] = {}

        if skills is not None:

            async def load_skill(name: str) -> str:
                clean_name = name.strip()
                if clean_name in active_loaded_skills:
                    return f"Skill '{clean_name}' is already loaded."

                skill = await skills.load_skill(clean_name)
                if skill is None:
                    catalog = await skills.get_catalog()
                    avail = ", ".join(s.name for s in catalog) if catalog else "none"
                    return f"Error: Skill '{clean_name}' not found. Available skills: {avail}"

                active_loaded_skills[clean_name] = skill
                if skill.tools:
                    active_tools.update(skill.tools)
                self._logger.info("Загружен навык: %s", clean_name)
                return f"Skill '{clean_name}' successfully loaded. Follow its instructions."

            active_tools["load_skill"] = load_skill

            if preload_skills:
                for skill_name in preload_skills:
                    await load_skill(skill_name)

        def _format_skills_block() -> str:
            if not active_loaded_skills:
                return ""
            blocks = ["--- ACTIVE SKILLS INSTRUCTIONS ---"]
            for s_name, s_def in active_loaded_skills.items():
                blocks.append(f"[SKILL: {s_name}]\n{s_def.instruction.strip()}")
            return "\n\n".join(blocks)

        conversation_history: list[str] = [prompt]
        skills_block = _format_skills_block()
        current_prompt = f"{skills_block}\n\n{prompt}" if skills_block else prompt
        last_response = ""

        for i in range(max_iterations):
            self._logger.info("Агентная итерация %d/%d", i + 1, max_iterations)

            # 1. Получаем ответ от ИИ
            last_response = await self.execute_single(current_prompt)
            if not last_response:
                break

            # 2. Выполняем tool_calls (JSON и текстовые триггеры унифицированно)
            tool_results = await self.execute_tools(
                last_response,
                active_tools,
                triggers=effective_triggers,
            )

            if tool_results is None:
                # Если инструментов и триггеров нет - это финальный ответ
                return effective_triggers.strip_triggers(last_response)

            # 3. Добавляем вызов и результат инструмента в историю диалога
            conversation_history.append(last_response)
            conversation_history.append(f"--- TOOL RESULTS ---\n{tool_results}")

            skills_block = _format_skills_block()
            history_text = "\n\n".join(conversation_history)
            current_prompt = f"{skills_block}\n\n{history_text}" if skills_block else history_text

        self._logger.warning("Достигнут лимит итераций агента (%d)", max_iterations)
        return effective_triggers.strip_triggers(last_response)
