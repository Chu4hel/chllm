"""Общие утилиты запуска корутин для интеграции со smolagents."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Coroutine
from typing import Any


def _resolve_target_loop(loop: asyncio.AbstractEventLoop | None) -> asyncio.AbstractEventLoop | None:
    """Возвращает пригодный для запуска event loop.

    Args:
        loop: Переданный цикл событий (может быть None или закрытым).

    Returns:
        Открытый целевой цикл или None, если активного цикла нет.
    """
    target_loop = loop
    if target_loop is None or target_loop.is_closed():
        try:
            target_loop = asyncio.get_running_loop()
        except RuntimeError:
            target_loop = None
    return target_loop


def submit_coroutine(
    coro: Coroutine[Any, Any, Any],
    loop: asyncio.AbstractEventLoop | None,
) -> concurrent.futures.Future[Any]:
    """Отправляет корутину в целевой event loop и возвращает Future с результатом.

    Начиная с Python 3.14 ``asyncio.get_event_loop()`` больше не создаёт цикл событий
    неявно и бросает RuntimeError, поэтому при отсутствии запущенного цикла корутина
    выполняется синхронно через ``asyncio.run`` в текущем потоке.

    Args:
        coro: Корутина для выполнения.
        loop: Целевой цикл событий (может быть None или уже закрытым).

    Returns:
        Future с результатом выполнения корутины.
    """
    target_loop = _resolve_target_loop(loop)
    if target_loop is not None:
        return asyncio.run_coroutine_threadsafe(coro, target_loop)

    future: concurrent.futures.Future[Any] = concurrent.futures.Future()
    try:
        future.set_result(asyncio.run(coro))
    except BaseException as exc:
        future.set_exception(exc)
    return future


def run_coroutine_sync(
    coro: Coroutine[Any, Any, Any],
    loop: asyncio.AbstractEventLoop | None,
) -> Any:
    """Выполняет корутину и возвращает результат, безопасно для Python 3.11–3.15.

    Args:
        coro: Корутина для выполнения.
        loop: Целевой цикл событий (может быть None или уже закрытым).

    Returns:
        Результат выполнения корутины.
    """
    target_loop = _resolve_target_loop(loop)

    running_in_current = False
    if target_loop is not None:
        try:
            running_in_current = asyncio.get_running_loop() is target_loop
        except RuntimeError:
            running_in_current = False

    if running_in_current:
        result: dict[str, Any] = {}

        def _worker() -> None:
            new_loop = asyncio.new_event_loop()
            try:
                result["value"] = new_loop.run_until_complete(coro)
            except BaseException as exc:
                result["exc"] = exc
            finally:
                new_loop.close()

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()
        worker_thread.join()
        if "exc" in result:
            raise result["exc"]
        return result["value"]

    if target_loop is not None:
        fut = asyncio.run_coroutine_threadsafe(coro, target_loop)
        return fut.result()

    return asyncio.run(coro)
