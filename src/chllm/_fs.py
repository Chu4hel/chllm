"""Файловые операции: ``ensure_dir`` и ``atomic_write`` из chutils.fs с fallback на стандартную библиотеку.

При установленном ``chutils>=4.2.0`` используются его реализации; без пакета
работает локальный fallback.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ensure_dir_impl: Callable[..., Any] | None = None
_atomic_write_impl: Callable[..., None] | None = None

try:
    from chutils.fs import atomic_write as _chutils_atomic_write
    from chutils.fs import ensure_dir as _chutils_ensure_dir
except ImportError:
    pass
else:
    _ensure_dir_impl = _chutils_ensure_dir
    _atomic_write_impl = _chutils_atomic_write


def ensure_dir(path: str | Path) -> Path:
    """Гарантирует существование директории.

    Args:
        path: Путь к директории.

    Returns:
        Объект Path созданной или существующей директории.
    """
    if _ensure_dir_impl is not None:
        result: Path = _ensure_dir_impl(path)
        return result
    directory = Path(path)
    os.makedirs(directory, exist_ok=True)
    return directory


def atomic_write(path: str | Path, content: str, encoding: str = "utf-8") -> None:
    """Атомарно записывает текст в файл с повтором замены при блокировке.

    Args:
        path: Целевой путь файла.
        content: Текст для записи.
        encoding: Кодировка файла.

    Returns:
        None.
    """
    if _atomic_write_impl is not None:
        _atomic_write_impl(path, content, encoding=encoding)
        return

    target = Path(path)
    ensure_dir(target.parent)
    # mkstemp даёт уникальное имя с коротким фиксированным префиксом (не зависит
    # от длины имени цели) и создаёт файл с закрытыми правами 0600.
    fd, tmp_name = tempfile.mkstemp(prefix=".chllm-", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    last_error: BaseException | None = None
    wait = 0.05
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
        for _ in range(5):
            try:
                tmp_path.replace(target)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(wait)
                wait *= 2
        if last_error is not None:
            raise last_error
    except Exception:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
