"""Тесты файловых операций chllm._fs (включая fallback-путь без chutils)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

import chllm._fs as fs_module


def test_ensure_dir_creates_nested_directory(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    result = fs_module.ensure_dir(target)
    assert result == target
    assert target.is_dir()


def test_atomic_write_creates_parents_and_writes_content(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.txt"
    fs_module.atomic_write(target, "Привет, мир")
    assert target.read_text(encoding="utf-8") == "Привет, мир"
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []


def test_atomic_write_respects_encoding(tmp_path: Path) -> None:
    target = tmp_path / "cp1251.txt"
    fs_module.atomic_write(target, "Привет", encoding="cp1251")
    assert target.read_bytes().decode("cp1251") == "Привет"


def test_atomic_write_retries_replace_on_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    target = tmp_path / "locked.txt"
    attempts = {"count": 0}
    real_replace = fs_module.os.replace

    def flaky_replace(src: object, dst: object) -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("file is locked")
        real_replace(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(fs_module.os, "replace", flaky_replace)
    monkeypatch.setattr(fs_module.time, "sleep", lambda _: None)

    fs_module.atomic_write(target, "данные")

    assert attempts["count"] == 3
    assert target.read_text(encoding="utf-8") == "данные"


def test_atomic_write_raises_after_all_replace_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    target = tmp_path / "always_locked.txt"
    attempts = {"count": 0}

    def always_fail(src: object, dst: object) -> None:
        attempts["count"] += 1
        raise PermissionError("file is locked")

    monkeypatch.setattr(fs_module.os, "replace", always_fail)
    monkeypatch.setattr(fs_module.time, "sleep", lambda _: None)

    with pytest.raises(PermissionError):
        fs_module.atomic_write(target, "данные")

    assert attempts["count"] == 5
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_ensure_dir_delegates_to_chutils_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []

    def fake_impl(path: str | Path) -> Path:
        calls.append(Path(path))
        return Path(path)

    monkeypatch.setattr(fs_module, "_ensure_dir_impl", fake_impl)
    target = tmp_path / "delegated"
    result = fs_module.ensure_dir(target)
    assert result == target
    assert calls == [target]


def test_atomic_write_delegates_to_chutils_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """При наличии chutils запись делегируется его atomic_write."""
    calls: list[tuple[str | Path, object, str | None]] = []

    def fake_impl(path: str | Path, content: object, encoding: str = "utf-8") -> None:
        calls.append((path, content, encoding))
        Path(path).write_text(str(content), encoding=encoding)

    monkeypatch.setattr(fs_module, "_atomic_write_impl", fake_impl)
    target = tmp_path / "delegated.txt"
    fs_module.atomic_write(target, "текст")

    assert calls == [(target, "текст", "utf-8")]
    assert target.read_text(encoding="utf-8") == "текст"


def test_atomic_write_does_not_close_reused_descriptor_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ошибка os.replace не закрывает чужой файл, получивший номер временного fd."""
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    target = tmp_path / "always_locked.txt"
    other = tmp_path / "other.txt"
    temp_fds: list[int] = []
    real_mkstemp = fs_module.tempfile.mkstemp

    def spy_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        fd, name = real_mkstemp(*args, **kwargs)
        temp_fds.append(fd)
        return fd, name

    opened: dict[str, int] = {}

    def always_fail(src: object, dst: object) -> None:
        if "fd" not in opened:
            # Временный дескриптор уже закрыт контекстом fdopen; новый файл
            # должен получить тот же номер дескриптора.
            opened["fd"] = os.open(other, os.O_CREAT | os.O_RDWR)
        raise PermissionError("file is locked")

    monkeypatch.setattr(fs_module.tempfile, "mkstemp", spy_mkstemp)
    monkeypatch.setattr(fs_module.os, "replace", always_fail)
    monkeypatch.setattr(fs_module.time, "sleep", lambda _: None)
    try:
        with pytest.raises(PermissionError):
            fs_module.atomic_write(target, "данные")
        assert temp_fds
        assert opened["fd"] == temp_fds[0]
        # Дескриптор нового файла должен остаться открытым.
        os.fstat(opened["fd"])
    finally:
        if "fd" in opened:
            os.close(opened["fd"])
