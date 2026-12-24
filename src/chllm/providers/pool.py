"""Провайдер пула API-ключей с прозрачной ротацией и обработкой лимитов."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from .._logging import setup_logger
from ..exceptions import (
    AuthenticationError,
    InvalidRequestError,
    NoActiveKeysError,
    ProxyConnectionError,
    QuotaExceededError,
    RateLimitError,
    UnsupportedCapabilityError,
)
from ..multimodal import ImageInput, MultimodalRequest, messages_contain_images, normalize_image
from ..orchestrator import LLMProvider


def _field(obj: object, key: str) -> object:
    """Читает поле объекта или словаря."""
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _part_has_image(part: object) -> bool:
    """Проверяет inline_data/file_data части (объект или Mapping) на MIME ``image/*``."""
    for attr in ("inline_data", "file_data"):
        blob = _field(part, attr)
        if blob is None:
            continue
        mime = _field(blob, "mime_type")
        if isinstance(mime, str) and mime.startswith("image/"):
            return True
    return False


def _content_has_image(item: object) -> bool:
    """Проверяет один элемент запроса (сообщение или Content/Part) на изображения."""
    if isinstance(item, Mapping):
        messages = item.get("messages")
        if isinstance(messages, list):
            mapping_messages = [message for message in messages if isinstance(message, Mapping)]
            return messages_contain_images(mapping_messages)
        parts = item.get("parts")
        if isinstance(parts, list):
            return any(_part_has_image(part) for part in parts)
        if "content" in item:
            return messages_contain_images([item])
        return _part_has_image(item)
    parts_attr = getattr(item, "parts", None)
    if isinstance(parts_attr, (list, tuple)):
        return any(_part_has_image(part) for part in parts_attr)
    return _part_has_image(item)


def _data_contains_images(data: object) -> bool:
    """Проверяет, содержит ли запрос изображения.

    Учитывает отложенный ``MultimodalRequest``, список сообщений Chat API,
    словарь с ``messages``, одиночное сообщение и нативный контент Gemini
    (``inline_data``/``file_data`` с MIME ``image/*``).

    Args:
        data: Данные запроса.

    Returns:
        True, если в запросе есть изображения.
    """
    if isinstance(data, MultimodalRequest):
        return True
    if isinstance(data, list):
        return any(_content_has_image(item) for item in data)
    return _content_has_image(data)


class KeyStatus(StrEnum):
    """Статус API-ключа в пуле."""

    ACTIVE = "active"
    COOLDOWN = "cooldown"
    EXHAUSTED = "exhausted"
    BANNED = "banned"


class RotationStrategy(StrEnum):
    """Стратегия выбора ключа из пула."""

    ROUND_ROBIN = "round_robin"
    LEAST_RECENTLY_USED = "least_recently_used"
    PRIORITY = "priority"


class KeyItem(BaseModel):
    """Информация о состоянии ключа в пуле."""

    key: str
    status: KeyStatus = KeyStatus.ACTIVE
    cooldown_until: float = 0.0
    failure_count: int = 0
    success_count: int = 0
    last_used_at: float = 0.0
    status_message: str = ""

    def is_available(self, now: float | None = None) -> bool:
        """Проверяет доступность ключа для выполнения запросов.

        Args:
            now: Текущая метка времени (по умолчанию time.time()).

        Returns:
            True, если ключ готов к использованию, иначе False.
        """
        current_time = now if now is not None else time.time()
        if self.status == KeyStatus.BANNED:
            return False
        if self.status in (KeyStatus.COOLDOWN, KeyStatus.EXHAUSTED):
            return current_time >= self.cooldown_until
        return self.status == KeyStatus.ACTIVE

    def mark_rate_limited(self, retry_delay: float, message: str = "") -> None:
        """Переводит ключ в состояние кулдауна (429 RPM/TPM).

        Не понижает более строгие состояния BANNED/EXHAUSTED и не сокращает
        уже установленную более длинную паузу.

        Args:
            retry_delay: Задержка в секундах до повторного использования.
            message: Описание причины паузы.
        """
        self.failure_count += 1
        if self.status == KeyStatus.BANNED:
            return
        new_until = time.time() + max(1.0, retry_delay)
        if self.status == KeyStatus.EXHAUSTED:
            if new_until > self.cooldown_until:
                self.cooldown_until = new_until
            return
        if self.status == KeyStatus.COOLDOWN and new_until <= self.cooldown_until:
            return
        self.status = KeyStatus.COOLDOWN
        self.cooldown_until = new_until
        self.status_message = message

    def mark_exhausted(self, duration_seconds: float = 28800.0, message: str = "") -> None:
        """Переводит ключ в состояние исчерпанной суточной квоты.

        Не понижает BANNED и не сокращает уже установленную более длинную паузу.

        Args:
            duration_seconds: Длительность деактивации (по умолчанию 8 часов).
            message: Описание причины.
        """
        self.failure_count += 1
        if self.status == KeyStatus.BANNED:
            return
        new_until = time.time() + duration_seconds
        if self.status == KeyStatus.EXHAUSTED and new_until <= self.cooldown_until:
            return
        self.status = KeyStatus.EXHAUSTED
        self.cooldown_until = new_until
        self.status_message = message

    def mark_banned(self, message: str = "") -> None:
        """Перманентно блокирует ключ при ошибках аутентификации.

        Args:
            message: Причина блокировки.
        """
        self.status = KeyStatus.BANNED
        self.failure_count += 1
        self.status_message = message

    def mark_success(self) -> None:
        """Фиксирует успешный вызов ключа.

        Сбрасывает счётчик ошибок только для активного ключа: успех запроса,
        запущенного до решения о паузе или блокировке, не должен возвращать
        ключ в ACTIVE до истечения установленной паузы.
        """
        if self.status == KeyStatus.ACTIVE:
            self.failure_count = 0
            self.status_message = ""
        self.success_count += 1
        self.last_used_at = time.time()


class KeyPoolProvider:
    """Провайдер с поддержкой пула ключей и бесшовной ротации.

    Реализует интерфейс LLMProvider. При получении RateLimitError (429) или
    QuotaExceededError прозрачно переключает запрос на следующий доступный ключ
    из пула без прерывания задачи.
    """

    def __init__(
        self,
        keys: Sequence[str] | None = None,
        provider_factory: Callable[[str], LLMProvider] | None = None,
        providers: Sequence[LLMProvider] | None = None,
        strategy: RotationStrategy | str = RotationStrategy.ROUND_ROBIN,
        rate_limit_cooldown: float = 60.0,
        quota_cooldown_hours: float = 8.0,
        max_wait_for_key_seconds: float = 0.0,
        logger: Any | None = None,
    ) -> None:
        """Инициализирует KeyPoolProvider.

        Args:
            keys: Список строковых API-ключей.
            provider_factory: Функция-фабрика создания LLMProvider по ключу.
            providers: Предсозданный список LLMProvider (альтернатива keys + factory).
            strategy: Стратегия ротации ('round_robin', 'least_recently_used', 'priority').
            rate_limit_cooldown: Базовая пауза для 429 RPM/TPM при отсутствии retryDelay (сек).
            quota_cooldown_hours: Время кулдауна при исчерпании суточной квоты (часы).
            max_wait_for_key_seconds: Время ожидания пробуждения ключа, если все ключи в кулдауне.
            logger: Пользовательский логгер.
        """
        self.rate_limit_cooldown = rate_limit_cooldown
        self.quota_cooldown_hours = quota_cooldown_hours
        self.max_wait_for_key_seconds = max_wait_for_key_seconds
        self.logger = logger or setup_logger("chllm.providers.pool")

        if isinstance(strategy, str):
            self.strategy = RotationStrategy(strategy.lower())
        else:
            self.strategy = strategy

        self._keys: list[KeyItem] = []
        self._provider_map: dict[str, LLMProvider] = {}
        self._provider_factory = provider_factory
        self._current_index = 0
        self._lock = asyncio.Lock()
        self._last_batch_support: bool | None = None

        if providers is not None:
            for idx, prov in enumerate(providers):
                k_id = f"provider-{idx}"
                self._keys.append(KeyItem(key=k_id))
                self._provider_map[k_id] = prov
        elif keys is not None:
            for k in keys:
                self._keys.append(KeyItem(key=k))

        if not self._keys:
            raise ValueError("Необходимо передать хотя бы один ключ или провайдер в KeyPoolProvider.")

    @classmethod
    def from_providers(
        cls,
        providers: Sequence[LLMProvider],
        strategy: RotationStrategy | str = RotationStrategy.ROUND_ROBIN,
        **kwargs: Any,
    ) -> KeyPoolProvider:
        """Создает KeyPoolProvider на основе готовых экземпляров провайдеров.

        Args:
            providers: Последовательность провайдеров.
            strategy: Стратегия ротации.
            **kwargs: Дополнительные аргументы конструктора.

        Returns:
            Сконфигурированный экземпляр KeyPoolProvider.
        """
        return cls(providers=providers, strategy=strategy, **kwargs)

    def _get_provider_for_key(self, key: str) -> LLMProvider:
        """Возвращает или создает экземпляр провайдера для указанного ключа."""
        if key in self._provider_map:
            return self._provider_map[key]

        if self._provider_factory is None:
            raise ValueError(f"Отсутствует provider_factory для создания провайдера под ключ {key[:6]}...")

        provider = self._provider_factory(key)
        self._provider_map[key] = provider
        return provider

    def _refresh_cooldowns(self, now: float) -> None:
        """Переводит остывшие ключи из кулдауна в активное состояние."""
        for item in self._keys:
            if item.status in (KeyStatus.COOLDOWN, KeyStatus.EXHAUSTED) and now >= item.cooldown_until:
                self.logger.info("Ключ %s восстановился после кулдауна.", item.key[:6] + "...")
                item.status = KeyStatus.ACTIVE
                item.cooldown_until = 0.0
                item.status_message = ""

    def _select_key(self, available_keys: list[KeyItem]) -> KeyItem:
        """Выбирает ключ из доступных в соответствии со стратегией ротации."""
        if self.strategy == RotationStrategy.ROUND_ROBIN:
            idx = self._current_index % len(available_keys)
            self._current_index = (self._current_index + 1) % len(available_keys)
            return available_keys[idx]

        if self.strategy == RotationStrategy.LEAST_RECENTLY_USED:
            return min(available_keys, key=lambda k: k.last_used_at)

        # PRIORITY: берем первый доступный по исходному порядку в пуле
        return available_keys[0]

    async def acquire_key(self, excluded_keys: set[str] | None = None) -> tuple[KeyItem, LLMProvider]:
        """Атомарно выбирает активный ключ и возвращает соответствующий провайдер.

        Args:
            excluded_keys: Множество ключей, которые следует исключить (например, уже упавшие в этом запросе).

        Returns:
            Кортеж (KeyItem, LLMProvider).

        Raises:
            NoActiveKeysError: Если нет доступных активных ключей.
        """
        async with self._lock:
            now = time.time()
            self._refresh_cooldowns(now)

            available = [
                k for k in self._keys if k.is_available(now) and (excluded_keys is None or k.key not in excluded_keys)
            ]

            # Если ключей нет, но задан max_wait_for_key_seconds, проверяем спящие
            if not available and self.max_wait_for_key_seconds > 0:
                sleeping = [
                    k
                    for k in self._keys
                    if k.status in (KeyStatus.COOLDOWN, KeyStatus.EXHAUSTED)
                    and (excluded_keys is None or k.key not in excluded_keys)
                ]
                if sleeping:
                    earliest_wake = min(k.cooldown_until for k in sleeping)
                    wait_time = earliest_wake - now
                    if 0 < wait_time <= self.max_wait_for_key_seconds:
                        self.logger.warning("Все ключи в кулдауне. Ожидание пробуждения ближайшего: %.1fс.", wait_time)
                        await asyncio.sleep(wait_time)
                        now = time.time()
                        self._refresh_cooldowns(now)
                        available = [
                            k
                            for k in self._keys
                            if k.is_available(now) and (excluded_keys is None or k.key not in excluded_keys)
                        ]

            if not available:
                banned_count = sum(1 for k in self._keys if k.status == KeyStatus.BANNED)
                cooldown_count = sum(1 for k in self._keys if k.status == KeyStatus.COOLDOWN)
                exhausted_count = sum(1 for k in self._keys if k.status == KeyStatus.EXHAUSTED)
                raise NoActiveKeysError(
                    f"В пуле нет доступных активных ключей (всего: {len(self._keys)}, "
                    f"в кулдауне: {cooldown_count}, исчерпано: {exhausted_count}, заблокировано: {banned_count})."
                )

            chosen = self._select_key(available)
            provider = self._get_provider_for_key(chosen.key)
            return chosen, provider

    @staticmethod
    def _supports_multimodal(provider: LLMProvider, *, require_packer: bool = True) -> bool:
        """Проверяет, пригоден ли провайдер для мультимодального запроса.

        Args:
            provider: Проверяемый провайдер.
            require_packer: Нужна ли упаковка изображений (для ``MultimodalRequest``).
                Для готовых сообщений с изображениями достаточно, чтобы провайдер
                не запрещал vision.

        Returns:
            True, если провайдер может обработать запрос с изображениями.
        """
        if isinstance(provider, KeyPoolProvider):
            return provider._has_multimodal_candidates(require_packer=require_packer)
        if getattr(provider, "supports_vision", None) is False:
            return False
        if not require_packer:
            return True
        packer = getattr(type(provider), "pack_multimodal_prompt", None)
        return callable(packer)

    @staticmethod
    def _pack_for_provider(provider: LLMProvider, request: MultimodalRequest) -> object:
        """Упаковывает мультимодальный запрос в формат конкретного провайдера.

        Args:
            provider: Провайдер, выбранный для выполнения попытки.
            request: Отложенный мультимодальный запрос.

        Returns:
            Упакованный запрос для провайдера.

        Raises:
            UnsupportedCapabilityError: Если провайдер не поддерживает изображения.
        """
        packer = getattr(type(provider), "pack_multimodal_prompt", None)
        if not callable(packer) or getattr(provider, "supports_vision", None) is False:
            raise UnsupportedCapabilityError(
                f"Провайдер '{type(provider).__name__}' не поддерживает vision/изображения"
            )
        return packer(provider, request.prompt, request.images)

    def _known_providers(self) -> list[LLMProvider]:
        """Возвращает известных провайдеров пула (с фабрикой — создаёт при необходимости)."""
        providers: list[LLMProvider] = []
        for item in self._keys:
            provider = self._provider_map.get(item.key)
            if provider is None and self._provider_factory is not None:
                try:
                    provider = self._get_provider_for_key(item.key)
                except Exception:
                    continue
            if provider is not None:
                providers.append(provider)
        return providers

    @property
    def supports_vision(self) -> bool:
        """Есть ли в пуле провайдер с упаковщиком изображений и разрешённым vision.

        Возвращает False, если ни один провайдер пула не умеет упаковывать
        изображения или им явно отключён vision. Позволяет оркестратору отклонить
        запрос до чтения файлов изображений.
        """
        return self._has_multimodal_candidates(require_packer=True)

    def _has_multimodal_candidates(self, *, require_packer: bool = True) -> bool:
        """Проверяет наличие в пуле vision-провайдеров независимо от доступности ключей.

        Args:
            require_packer: Требовать ли метод упаковки изображений.

        Returns:
            True, если хотя бы у одного провайдера пула есть vision-возможности.
        """
        return any(
            self._supports_multimodal(provider, require_packer=require_packer) for provider in self._known_providers()
        )

    @property
    def supports_batch_lists(self) -> bool:
        """Признак поддержки списков-батчей провайдером, выбранным в последней попытке.

        Returns:
            Значение ``supports_batch_lists`` выбранного провайдера; если попыток
            ещё не было — True, только если все известные провайдеры пула
            поддерживают батч-списки.
        """
        if self._last_batch_support is not None:
            return self._last_batch_support
        providers: list[Any] = list(self._provider_map.values())
        if not providers:
            return False
        return all(getattr(provider, "supports_batch_lists", True) is not False for provider in providers)

    async def execute(self, data: object) -> object:
        """Выполняет запрос с автоматической прозрачной ротацией ключей при сбоях.

        Для мультимодального запроса (``MultimodalRequest`` или готовые сообщения
        с изображениями) провайдеры без поддержки vision пропускаются:
        выбирается следующий доступный провайдер пула.

        Args:
            data: Данные запроса для провайдера или отложенный ``MultimodalRequest``.

        Returns:
            Ответ от модели.

        Raises:
            NoActiveKeysError: Если ни один ключ не смог обработать запрос.
            UnsupportedCapabilityError: Если для мультимодального запроса в пуле нет подходящих провайдеров.
        """
        attempted_keys: set[str] = set()
        last_error: Exception | None = None
        is_deferred = isinstance(data, MultimodalRequest)
        contains_images = _data_contains_images(data)
        saw_unsupported = False

        while len(attempted_keys) < len(self._keys):
            try:
                key_item, provider = await self.acquire_key(excluded_keys=attempted_keys)
            except NoActiveKeysError as e:
                if last_error is not None:
                    raise last_error from e
                if saw_unsupported and not self._has_multimodal_candidates(require_packer=is_deferred):
                    raise UnsupportedCapabilityError(
                        "Пул не содержит провайдеров с поддержкой vision/изображений"
                    ) from e
                raise

            attempted_keys.add(key_item.key)

            if contains_images and not self._supports_multimodal(provider, require_packer=is_deferred):
                saw_unsupported = True
                self.logger.info(
                    "Провайдер %s не поддерживает vision/изображения; пропуск для мультимодального запроса.",
                    type(provider).__name__,
                )
                continue

            try:
                request_data = self._pack_for_provider(provider, data) if isinstance(data, MultimodalRequest) else data
                result = await provider.execute(request_data)
                key_item.mark_success()
                return result

            except NoActiveKeysError as err:
                # Вложенный пул не смог подобрать активный ключ: не исчерпываем
                # текущий ключ, а пробуем следующий кандидат.
                last_error = err
                self.logger.warning(
                    "Провайдер %s не смог выполнить запрос (нет активных ключей): %s. Пробуем следующий ключ.",
                    type(provider).__name__,
                    err,
                )

            except RateLimitError as err:
                last_error = err
                delay = getattr(err, "retry_delay", self.rate_limit_cooldown)
                key_item.mark_rate_limited(delay, message=str(err))
                self.logger.warning(
                    "Ключ %s получил 429 (пауза %.1fс). Ротация на следующий ключ.",
                    key_item.key[:6] + "...",
                    delay,
                )

            except QuotaExceededError as err:
                last_error = err
                key_item.mark_exhausted(self.quota_cooldown_hours * 3600.0, message=str(err))
                self.logger.warning(
                    "Ключ %s исчерпал суточную квоту. Ротация на следующий ключ.",
                    key_item.key[:6] + "...",
                )

            except AuthenticationError as err:
                last_error = err
                key_item.mark_banned(message=str(err))
                self.logger.error("Ключ %s заблокирован (ошибка аутентификации): %s", key_item.key[:6] + "...", err)

            except ProxyConnectionError as err:
                last_error = err
                key_item.mark_rate_limited(10.0, message=str(err))
                self.logger.warning(
                    "Сетевая ошибка на ключе %s: %s. Пробуем следующий ключ.",
                    key_item.key[:6] + "...",
                    err,
                )

            except UnsupportedCapabilityError as err:
                if not contains_images:
                    raise
                saw_unsupported = True
                self.logger.info(
                    "Провайдер %s не поддерживает vision/изображения; пропуск для мультимодального запроса: %s",
                    type(provider).__name__,
                    err,
                )

            except Exception:
                # Ошибки, не связанные с ключом (например, ContentBlockedError), пробрасываем без ротации
                raise

            finally:
                # Вложенный пул меняет supports_batch_lists внутри execute, поэтому
                # считываем актуальное значение после попытки (в том числе с ошибкой).
                self._last_batch_support = getattr(provider, "supports_batch_lists", True) is not False

        if last_error is not None:
            raise last_error

        if saw_unsupported:
            raise UnsupportedCapabilityError("Пул не содержит провайдеров с поддержкой vision/изображений")

        raise NoActiveKeysError("Все ключи в пуле были опробованы и отклонили запрос.")

    def pack_single_prompt(self, prompt: str) -> object:
        """Делегирует упаковку промпта первому доступному провайдеру или возвращает строку.

        Args:
            prompt: Текст промпта.

        Returns:
            Упакованный запрос.
        """
        for item in self._keys:
            if item.key in self._provider_map:
                return self._provider_map[item.key].pack_single_prompt(prompt)
            if self._provider_factory is not None:
                prov = self._get_provider_for_key(item.key)
                return prov.pack_single_prompt(prompt)
        return prompt

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[ImageInput]) -> object:
        """Формирует отложенный мультимодальный запрос для выбранного при исполнении провайдера.

        Пул ключей выбирает исполнителя во время ``execute``, поэтому изображения
        упаковываются под фактически выбранного провайдера, а не под первого в пуле.
        Изображения заранее нормализуются в неизменяемые байты, чтобы при ротации
        не перечитывать файл по пути. Нестандартные элементы, которые не удалось
        нормализовать, сохраняются как есть для пользовательского упаковщика.

        Args:
            prompt: Текст промпта.
            images: Изображения для запроса.

        Returns:
            Обёртка MultimodalRequest со снимком prompt и images.
        """
        snapshot: list[ImageInput] = []
        for image in images:
            try:
                snapshot.append(normalize_image(image))
            except InvalidRequestError:
                snapshot.append(image)
        return MultimodalRequest(prompt=prompt, images=tuple(snapshot))

    def get_status_summary(self) -> dict[str, Any]:
        """Возвращает сводку по состоянию всех ключей в пуле.

        Returns:
            Словарь со статистикой активных, спящих и заблокированных ключей.
        """
        now = time.time()
        return {
            "total": len(self._keys),
            "active": sum(1 for k in self._keys if k.is_available(now)),
            "cooldown": sum(1 for k in self._keys if k.status == KeyStatus.COOLDOWN),
            "exhausted": sum(1 for k in self._keys if k.status == KeyStatus.EXHAUSTED),
            "banned": sum(1 for k in self._keys if k.status == KeyStatus.BANNED),
            "keys": [
                {
                    "key_prefix": k.key[:8] + "...",
                    "status": k.status.value,
                    "success": k.success_count,
                    "failures": k.failure_count,
                    "cooldown_remaining": max(0.0, k.cooldown_until - now),
                }
                for k in self._keys
            ],
        }

    async def close(self) -> None:
        """Асинхронно закрывает ресурсы всех созданных провайдеров в пуле."""
        for provider in self._provider_map.values():
            if hasattr(provider, "close") and callable(provider.close):
                try:
                    await provider.close()
                except Exception as e:
                    self.logger.debug("Игнорирование ошибки при закрытии провайдера: %s", e)
