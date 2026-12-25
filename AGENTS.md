# Манифест ИИ: chllm

`chllm` — отказоустойчивый Python-фреймворк для работы с LLM: парсинг и восстановление структурированных ответов, оркестрация запросов и ретраев, провайдеры и интеграции.

Подробное описание компонентов пакета — в `src/chllm/antigravity.md`.

## Структура репозитория

- `src/chllm/` — исходный код пакета.
- `tests/` — тесты pytest.
- `examples/` — исполняемые примеры использования.
- `scripts/` — вспомогательные скрипты проверок.
- `.github/workflows/ci.yml` — конфигурация CI.

## Окружение и проверки

Требуется Python 3.11+ и `uv`.

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run chutils dev ai-lint --strict
uv run pytest --cov=chllm --cov-report=term-missing --cov-fail-under=70
```

## Соглашения

- Публичный API экспортируется из `chllm.__init__` (`chllm.__all__`).
- Публичные классы и функции имеют типизацию и docstring в стиле Google.
- Сообщения коммитов — Conventional Commits: английский тег, описание на русском в повелительном наклонении.
- Документация обновляется вместе с изменением поведения; связи файлов заданы в `[tool.chutils.ai-lint.dependencies]` в `pyproject.toml`.
