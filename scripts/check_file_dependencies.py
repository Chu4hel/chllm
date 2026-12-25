"""Проверка синхронизации зависимостей файлов по карте ``FileDependencySyncRule`` на diff с базой."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from chutils.dev.rules.dependency_sync import match_glob


def load_dependencies(pyproject_path: Path) -> dict[str, list[str]]:
    """Загружает карту зависимостей из ``[tool.chutils.ai-lint.dependencies]``.

    Args:
        pyproject_path: Путь к файлу ``pyproject.toml``.

    Returns:
        Словарь «глоб источника → список глобов зависимых файлов».
    """
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw = data.get("tool", {}).get("chutils", {}).get("ai-lint", {}).get("dependencies", {})
    dependencies: dict[str, list[str]] = {}
    if isinstance(raw, dict):
        for source, deps in raw.items():
            dependencies[str(source)] = [str(dep) for dep in deps] if isinstance(deps, list) else [str(deps)]
    return dependencies


def get_diff_files(repo_root: Path, revision_range: str) -> tuple[list[str], list[str]]:
    """Возвращает изменённые и добавленные файлы в диапазоне ревизий.

    Args:
        repo_root: Корень git-репозитория.
        revision_range: Диапазон ревизий git, например ``origin/master...HEAD``.

    Returns:
        Кортеж (все изменённые файлы, добавленные файлы) в POSIX-относительных путях.
    """

    def _diff(extra: list[str]) -> list[str]:
        result = subprocess.run(
            ["git", "-c", "core.quotepath=false", "diff", "--name-only", *extra, revision_range],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    return _diff([]), _diff(["--diff-filter=A"])


def check_dependencies(
    changed_files: list[str],
    added_files: list[str],
    dependencies: dict[str, list[str]],
    base_dir: Path,
) -> list[str]:
    """Проверяет карту зависимостей для заданного набора изменённых файлов.

    Args:
        changed_files: Изменённые файлы относительно базовой ревизии.
        added_files: Добавленные файлы относительно базовой ревизии.
        dependencies: Карта «глоб источника → список глобов зависимых файлов».
        base_dir: Корень репозитория для сопоставления относительных путей.

    Returns:
        Список описаний нарушений; пустой список, если все зависимости синхронизированы.
    """
    violations: list[str] = []
    all_changed = [base_dir / path for path in changed_files]

    for source_glob, dep_globs in dependencies.items():
        is_new_only = source_glob.startswith("new:")
        clean_glob = source_glob[4:] if is_new_only else source_glob
        pool = added_files if is_new_only else changed_files
        sources = [path for path in pool if match_glob(base_dir / path, clean_glob, base_dir)]
        if not sources:
            continue

        dep_updated = any(match_glob(path, dep_glob, base_dir) for dep_glob in dep_globs for path in all_changed)
        if not dep_updated:
            violations.append(
                f"Для шаблона '{source_glob}' изменены {', '.join(sources)}, "
                f"но связанные файлы ({', '.join(dep_globs)}) не обновлены."
            )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI.

    Args:
        argv: Аргументы командной строки (по умолчанию ``sys.argv[1:]``).

    Returns:
        Код возврата: 0 при успехе, 1 при найденных нарушениях.
    """
    parser = argparse.ArgumentParser(description="Проверка карты зависимостей файлов на diff с базовой ревизией.")
    parser.add_argument(
        "revision_range",
        nargs="?",
        default=None,
        help="Диапазон ревизий git, например origin/master...HEAD",
    )
    args = parser.parse_args(argv)
    if not args.revision_range:
        print("Диапазон ревизий не задан — проверка зависимостей файлов пропущена.")
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    dependencies = load_dependencies(repo_root / "pyproject.toml")
    if not dependencies:
        print("Карта зависимостей не настроена — проверка пропущена.")
        return 0

    changed, added = get_diff_files(repo_root, args.revision_range)
    violations = check_dependencies(changed, added, dependencies, repo_root)
    if violations:
        for violation in violations:
            print(f"FileDependencySyncRule: {violation}", file=sys.stderr)
        return 1
    print("Синхронизация зависимостей файлов соблюдена.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
