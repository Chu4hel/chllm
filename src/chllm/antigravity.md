# Манифест ИИ: chllm (Robust LLM Framework)

Модуль chllm представляет собой отказоустойчивый фреймворк для взаимодействия с LLM-провайдерами, управления контекстом промптов и надежного парсинга структурированных ответов.

## Назначение и Архитектура

Модуль изолирует работу с нейросетевыми моделями от доменной логики приложения.

### Ключевые компоненты:

1. **RobustLLMParser (parser.py)**:
   - Извлечение JSON, Markdown и очистка ответа от технического шума LLM.
   - Восстановление поврежденного JSON, Zero-Config Fallback и валидация схем Pydantic.
   - Потоковый парсинг неполного JSON чанками (`parse_stream`).

2. **Orchestrator, AgentOrchestrator (orchestrator.py)**:
   - Цикл самоисправления схемы ответов (Self-Correction через `execute_structured`).
   - Стратегии повторных попыток (RetryStrategy) с экспоненциальной задержкой.
   - Бинарное деление батчей при блокировке контента.

3. **AsyncBatchProcessor (batch_processor.py)**:
   - Асинхронная параллельная обработка списков с ограничением параллелизма (семафор) и изоляцией ошибок.

4. **PromptBuilder, ContextBuilder (builder.py, context.py)**:
   - Динамическая сборка промптов с автогенерацией строгой JSON-схемы по Pydantic-модели (`response_model`).
   - Управление контекстом и историей диалогов, сжатие истории (`compress_history_messages`).

5. **ContentMasker (masking.py)**:
   - Маскирование и защитная подстановка чувствительных данных и тегов перед отправкой в LLM.

6. **TokenCounter, UsageMetrics (metrics.py)**:
   - Подсчет токенов и сбор статистики использования API.

7. **Buffer (buffer/)**:
   - `FileTaskQueue`, `BufferProvider`, `ITaskQueue`: Zero-API обмен задачами через файловый буфер.

8. **Agentic (agentic/)**:
   - `InteractiveTaskQueue`, `AgentTask`, `AgentSession`, `ConversationPool`: Human-in-the-Loop и мультиагентность.

9. **Providers (providers/)**:
   - `GoogleGenAIProvider`, `OpenAICompatibleProvider`, `OpenAIRouterProvider`, `KeyPoolProvider`, `GenericCallableProvider`.

10. **Skills (skills/)**:
    - `SkillRegistry`, `SkillValidator`, источники и метаданные динамических навыков.

11. **Triggers (triggers/)**:
    - `TriggerRegistry`, `TextCommandTrigger`: текстовые fallback-триггеры.

12. **Chunker (chunker.py)**:
    - `TextChunker`, `TokenChunker`: нарезка текстов по токенам.

13. **Summarizer (summarizer.py)**:
    - `HierarchicalProcessor`, `ChainedSummarizer`: Map-Reduce суммаризация.

14. **Tools (tools/)**:
    - `CliTool`, `CliToolConfig`: оболочка внешних CLI-инструментов.

15. **Integrations (integrations/smolagents/)**:
    - `WebChatSmolModel`, `BufferSmolModel`, `BaseSmolToolAdapter`, `@agent_tool`, `create_agent_model`.

16. **Teams (teams.py)**:
    - `AgentTeam`, `AgentSpec`: шаблоны Multi-Agent Teams.

17. **Agent (agent/)**:
    - Совместимый с `ch_agent` пакет для миграции.

18. **Файловые операции (_fs.py)**:
    - `ensure_dir`, `atomic_write`: используют `chutils.fs` (при `chutils>=4.2.0`), иначе — локальный fallback.

## Правила использования
- При работе с ответами LLM всегда использовать RobustLLMParser.
- Ошибки LLM обрабатывать через иерархию CHLLMError (например, RateLimitError, QuotaExceededError).
