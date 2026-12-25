"""Проверки актуальности README.md относительно кода и pyproject.toml."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PYPROJECT = ROOT / "pyproject.toml"
EXAMPLES_DIR = ROOT / "examples"
_MODULE_RE = re.compile(r"`(chllm(?:\.[a-z][a-z0-9_]*)+)`")
_EXTRAS_RE = re.compile(r"chllm\[([^\]]+)\]")


def _extract_code_blocks(language: str) -> list[str]:
    """Извлекает fenced code-блоки указанного языка из README.

    Args:
        language: Язык кода в открывающем fence (например, ``python``).

    Returns:
        Список содержимого найденных блоков.
    """
    blocks: list[str] = []
    current_language: str | None = None
    current_lines: list[str] = []
    for line in README.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if current_language is None:
            if stripped.startswith("```"):
                current_language = stripped[3:].strip()
                current_lines = []
            continue
        if stripped == "```":
            if current_language == language:
                blocks.append("\n".join(current_lines))
            current_language = None
            current_lines = []
        else:
            current_lines.append(line)
    return blocks


def _parse_readme_block(block: str) -> ast.Module:
    """Парсит python-блок README, оборачивая top-level await в async-функцию.

    Args:
        block: Исходный текст python-блока.

    Returns:
        AST-дерево блока.
    """
    try:
        return ast.parse(block)
    except SyntaxError:
        wrapped = "async def _readme_snippet():\n" + textwrap.indent(block, "    ")
        return ast.parse(wrapped)


def _collect_chllm_imports() -> list[tuple[str, str]]:
    """Собирает импорты из ``chllm`` во всех python-блоках README.

    Returns:
        Список пар (модуль, импортируемое имя).
    """
    imports: list[tuple[str, str]] = []
    for block in _extract_code_blocks("python"):
        tree = _parse_readme_block(block)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "chllm" or node.module.startswith("chllm."))
            ):
                for alias in node.names:
                    imports.append((node.module, alias.name))
    return imports


def test_readme_python_blocks_parse() -> None:
    """Все python-блоки README компилируются."""
    blocks = _extract_code_blocks("python")
    assert blocks
    for index, block in enumerate(blocks, start=1):
        try:
            _parse_readme_block(block)
        except SyntaxError as exc:
            pytest.fail(f"Python-блок #{index} в README не компилируется: {exc}\n{block}")


def test_readme_imports_exist_in_package() -> None:
    """Импорты из chllm в README указывают на существующие публичные имена."""
    import chllm

    imports = _collect_chllm_imports()
    assert imports
    for module_name, attr_name in imports:
        if module_name == "chllm":
            assert attr_name in chllm.__all__, f"README импортирует {attr_name}, но имени нет в chllm.__all__"
            assert hasattr(chllm, attr_name), f"README импортирует {attr_name}, но оно недоступно из chllm"
        else:
            module = importlib.import_module(module_name)
            assert hasattr(module, attr_name), f"README импортирует {module_name}.{attr_name}, но такого имени нет"


def test_readme_module_references_importable() -> None:
    """Модули chllm, упомянутые в README в обратных кавычках, импортируемы."""
    modules = sorted(set(_MODULE_RE.findall(README.read_text(encoding="utf-8"))))
    assert modules
    for module_name in modules:
        assert importlib.util.find_spec(module_name) is not None, (
            f"README ссылается на несуществующий модуль {module_name}"
        )


def test_readme_extras_match_pyproject() -> None:
    """Список extras в README совпадает с optional-dependencies в pyproject.toml."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    declared = set(data["project"]["optional-dependencies"])
    documented: set[str] = set()
    for match in _EXTRAS_RE.finditer(README.read_text(encoding="utf-8")):
        documented.update(part.strip() for part in match.group(1).split(","))
    assert documented == declared, (
        f"В README указаны extras {sorted(documented)}, в pyproject.toml — {sorted(declared)}"
    )


@pytest.mark.parametrize("script", sorted(EXAMPLES_DIR.glob("*.py")), ids=lambda path: path.name)
def test_example_script_runs(script: Path) -> None:
    """Каждый пример из examples/ запускается без ошибок."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == 0, f"{script.name} завершился с ошибкой:\n{result.stderr}"
