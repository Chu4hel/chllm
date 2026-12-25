"""Контрактные тесты единой семантики ``LLMProvider.execute`` для встроенных провайдеров."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from chllm.exceptions import InvalidRequestError
from chllm.providers import (
    GenericCallableProvider,
    GoogleGenAIProvider,
    KeyPoolProvider,
    OpenAICompatibleProvider,
    OpenAIRouterProvider,
)


def _make_openai() -> tuple[OpenAICompatibleProvider, AsyncMock]:
    """Создаёт OpenAI-провайдер с моком клиента и возвращает также мок create."""
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "ok"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    create = AsyncMock(return_value=mock_response)
    mock_client.chat.completions.create = create
    return OpenAICompatibleProvider(client=mock_client, model="test-model"), create


def _make_router() -> tuple[OpenAIRouterProvider, AsyncMock]:
    """Создаёт роутер с моком httpx-клиента и возвращает также мок post."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    post = AsyncMock(return_value=mock_response)
    mock_client.post = post
    return OpenAIRouterProvider(client=mock_client, is_blg=False), post


def _make_google() -> tuple[GoogleGenAIProvider, AsyncMock]:
    """Создаёт Google-провайдер с моком клиента и возвращает также мок generate_content."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    return GoogleGenAIProvider(client=mock_client, model="gemini-2.5-flash"), generate


def _router_messages(post: AsyncMock) -> list[dict[str, Any]]:
    """Извлекает отправленные сообщения из payload POST-запроса роутера."""
    payload = post.call_args.kwargs["json"]
    return payload["messages"]


def _openai_messages(create: AsyncMock) -> list[dict[str, Any]]:
    """Извлекает отправленные сообщения из вызова chat.completions.create."""
    return create.call_args.kwargs["messages"]


def _google_contents(generate: AsyncMock) -> Any:
    """Извлекает аргумент contents из вызова generate_content."""
    return generate.call_args.kwargs["contents"]


def _google_part_texts(content: Any) -> list[str]:
    """Возвращает тексты частей Content Gemini."""
    parts = getattr(content, "parts", None) or []
    return [str(getattr(part, "text", "")) for part in parts]


@pytest.mark.asyncio
async def test_contract_string_prompt():
    """Строка превращается в одно пользовательское сообщение у всех провайдеров."""
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute("привет") == "ok"
    assert await router.execute("привет") == "ok"
    assert await google.execute("привет") == "ok"

    expected = [{"role": "user", "content": "привет"}]
    assert _openai_messages(create) == expected
    assert _router_messages(post) == expected
    assert _google_contents(generate) == "привет"


@pytest.mark.asyncio
async def test_contract_list_of_strings_joined_with_newline():
    """list[str] склеивается через перевод строки в один пользовательский промпт."""
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute(["Часть 1", "Часть 2"]) == "ok"
    assert await router.execute(["Часть 1", "Часть 2"]) == "ok"
    assert await google.execute(["Часть 1", "Часть 2"]) == "ok"

    expected = [{"role": "user", "content": "Часть 1\nЧасть 2"}]
    assert _openai_messages(create) == expected
    assert _router_messages(post) == expected
    assert _google_contents(generate) == "Часть 1\nЧасть 2"


@pytest.mark.asyncio
async def test_contract_empty_list_gives_empty_prompt():
    """Пустой список даёт пустой пользовательский промпт."""
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute([]) == "ok"
    assert await router.execute([]) == "ok"
    assert await google.execute([]) == "ok"

    expected = [{"role": "user", "content": ""}]
    assert _openai_messages(create) == expected
    assert _router_messages(post) == expected
    assert _google_contents(generate) == ""


@pytest.mark.asyncio
async def test_contract_list_of_message_dicts_passed_as_messages():
    """list[dict] передаётся как готовый список сообщений; Gemini конвертирует роли."""
    messages = [
        {"role": "system", "content": "инструкция"},
        {"role": "user", "content": "вопрос"},
    ]
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute(messages) == "ok"
    assert await router.execute(messages) == "ok"
    assert await google.execute(messages) == "ok"

    assert _openai_messages(create) == messages
    assert _router_messages(post) == messages
    # Gemini: системное сообщение уходит в system_instruction, а не в contents пользователем
    contents = _google_contents(generate)
    assert isinstance(contents, list) and len(contents) == 1
    assert _google_part_texts(contents[0]) == ["вопрос"]
    assert generate.call_args.kwargs["config"].system_instruction == "инструкция"


@pytest.mark.asyncio
@pytest.mark.parametrize("system_key", ["system_instruction", "system_prompt"])
async def test_contract_dict_messages_with_system_prepended(system_key: str):
    """dict с messages и системным ключом передаёт системную инструкцию отдельно."""
    data = {
        "messages": [{"role": "user", "content": "вопрос"}],
        system_key: "инструкция",
    }
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute(data) == "ok"
    assert await router.execute(data) == "ok"
    assert await google.execute(data) == "ok"

    expected = [
        {"role": "system", "content": "инструкция"},
        {"role": "user", "content": "вопрос"},
    ]
    assert _openai_messages(create) == expected
    assert _router_messages(post) == expected
    # Gemini: системная инструкция уходит в config.system_instruction, contents — только диалог
    contents = _google_contents(generate)
    assert isinstance(contents, list) and len(contents) == 1
    assert _google_part_texts(contents[0]) == ["вопрос"]
    assert generate.call_args.kwargs["config"].system_instruction == "инструкция"


@pytest.mark.asyncio
async def test_contract_dict_single_message():
    """dict с role/content передаётся как одно сообщение."""
    data = {"role": "user", "content": "привет"}
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute(data) == "ok"
    assert await router.execute(data) == "ok"
    assert await google.execute(data) == "ok"

    assert _openai_messages(create) == [data]
    assert _router_messages(post) == [data]
    contents = _google_contents(generate)
    assert isinstance(contents, list) and len(contents) == 1
    assert _google_part_texts(contents[0]) == ["привет"]


@pytest.mark.asyncio
@pytest.mark.parametrize("system_key", ["system_instruction", "system_prompt"])
async def test_contract_dict_prompt_with_system(system_key: str):
    """dict с prompt и системным ключом формирует system + user сообщения."""
    data = {"prompt": "вопрос", system_key: "инструкция"}
    openai_provider, create = _make_openai()
    router, post = _make_router()
    google, generate = _make_google()

    assert await openai_provider.execute(data) == "ok"
    assert await router.execute(data) == "ok"
    assert await google.execute(data) == "ok"

    expected = [
        {"role": "system", "content": "инструкция"},
        {"role": "user", "content": "вопрос"},
    ]
    assert _openai_messages(create) == expected
    assert _router_messages(post) == expected
    assert _google_contents(generate) == "вопрос"
    assert generate.call_args.kwargs["config"].system_instruction == "инструкция"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_list",
    [
        [{"role": "user", "content": "вопрос"}, "строка"],
        ["строка", 123],
    ],
)
async def test_contract_invalid_list_raises_invalid_request(bad_list: list[Any]):
    """Смешанные/неподдерживаемые элементы списка дают InvalidRequestError."""
    openai_provider, _ = _make_openai()
    router, _ = _make_router()
    google, _ = _make_google()

    with pytest.raises(InvalidRequestError):
        await openai_provider.execute(bad_list)
    with pytest.raises(InvalidRequestError):
        await router.execute(bad_list)
    with pytest.raises(InvalidRequestError):
        await google.execute(bad_list)


@pytest.mark.asyncio
async def test_contract_generic_callable_passes_data_through():
    """GenericCallableProvider передаёт данные в функцию без изменений."""

    async def echo(data: object) -> str:
        return f"echo:{data}"

    provider = GenericCallableProvider(echo)
    assert provider.pack_single_prompt("промпт") == "промпт"
    assert await provider.execute({"prompt": "вопрос"}) == "echo:{'prompt': 'вопрос'}"


@pytest.mark.asyncio
async def test_contract_key_pool_delegates_execute():
    """KeyPoolProvider прозрачно делегирует execute и pack_single_prompt."""

    class _StubProvider:
        def __init__(self) -> None:
            self.calls: list[object] = []

        async def execute(self, data: object) -> str:
            self.calls.append(data)
            return "ok"

        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

    stub = _StubProvider()
    pool = KeyPoolProvider.from_providers([stub])
    payload = {"messages": [{"role": "user", "content": "вопрос"}]}

    assert await pool.execute(payload) == "ok"
    assert stub.calls == [payload]
    assert pool.pack_single_prompt("промпт") == "промпт"


def test_contract_pack_single_prompt_shapes():
    """pack_single_prompt возвращает ожидаемую форму для каждого провайдера."""
    openai_provider, _ = _make_openai()
    router, _ = _make_router()
    google, _ = _make_google()

    assert openai_provider.pack_single_prompt("промпт") == [{"role": "user", "content": "промпт"}]
    assert router.pack_single_prompt("промпт") == "промпт"
    assert google.pack_single_prompt("промпт") == "промпт"
