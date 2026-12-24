"""Тесты файловых операций chllm._fs (включая fallback-путь без chutils)."""

from __future__ import annotations

from pathlib import Path

import pytest

import chllm._fs as fs_module


def test_ensure_dir_creates_nested_directory(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    result = fs_module.ensure_dir(target)
    assert result == target
    assert target.is_dir()


def test_atomic_write_creates_parents_and_writes_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    target = tmp_path / "nested" / "file.txt"
    fs_module.atomic_write(target, "Привет, мир")
    assert target.read_text(encoding="utf-8") == "Привет, мир"
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []


def test_atomic_write_respects_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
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
    calls: list[tuple[Path, str, str]] = []

    def fake_impl(path: str | Path, content: str, encoding: str = "utf-8") -> None:
        calls.append((Path(path), content, encoding))

    monkeypatch.setattr(fs_module, "_atomic_write_impl", fake_impl)
    target = tmp_path / "delegated.txt"
    fs_module.atomic_write(target, "текст", encoding="utf-8")
    assert calls == [(target, "текст", "utf-8")]
