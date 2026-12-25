"""Тесты проверки синхронизации зависимостей файлов для CI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_script() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_file_dependencies.py"
    spec = importlib.util.spec_from_file_location("check_file_dependencies", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_load_dependencies_reads_pyproject(tmp_path: Path) -> None:
    module = _load_script()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[tool.chutils.ai-lint.dependencies]\n"src/**/*.py" = ["README.md"]\n',
        encoding="utf-8",
    )

    assert module.load_dependencies(pyproject) == {"src/**/*.py": ["README.md"]}


def test_check_dependencies_reports_missing_doc_update(tmp_path: Path) -> None:
    module = _load_script()
    dependencies = {"src/chllm/**/*.py": ["README.md"]}

    violations = module.check_dependencies(["src/chllm/parser.py"], [], dependencies, tmp_path)

    assert len(violations) == 1
    assert "README.md" in violations[0]


def test_check_dependencies_passes_when_doc_updated(tmp_path: Path) -> None:
    module = _load_script()
    dependencies = {"src/chllm/**/*.py": ["README.md"]}

    violations = module.check_dependencies(["src/chllm/parser.py", "README.md"], [], dependencies, tmp_path)

    assert violations == []


def test_check_dependencies_new_prefix_checks_added_files_only(tmp_path: Path) -> None:
    module = _load_script()
    dependencies = {"new:src/chllm/**/*.py": ["AGENTS.md"]}

    assert module.check_dependencies(["src/chllm/parser.py"], [], dependencies, tmp_path) == []
    violations = module.check_dependencies(["src/chllm/parser.py"], ["src/chllm/parser.py"], dependencies, tmp_path)
    assert len(violations) == 1
