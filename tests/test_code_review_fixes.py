"""Регрессионные тесты по замечаниям CodeRabbit к PR #5."""

from __future__ import annotations

import base64
import stat
import sys
import types
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import chllm._fs as fs_module
import chllm.metrics as metrics_module
from chllm.exceptions import (
    ContentBlockedError,
    InvalidRequestError,
    ProxyConnectionError,
    UnsupportedCapabilityError,
)
from chllm.metrics import TokenCounter
from chllm.multimodal import MultimodalRequest, normalize_image, normalize_images
from chllm.orchestrator import Orchestrator
from chllm.providers.error_handling import handle_openai_api_error
from chllm.providers.google_capabilities import model_supports_vision
from chllm.providers.google_genai import GoogleGenAIProvider
from chllm.providers.openai import OpenAICompatibleProvider
from chllm.providers.pool import KeyPoolProvider, RotationStrategy
from chllm.providers.router import OpenAIRouterProvider

# ---------------------------------------------------------------------------
# _fs.atomic_write: короткий префикс временного файла и права 0600
# ---------------------------------------------------------------------------


def test_atomic_write_uses_short_temp_prefix(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Временный файл не наследует длину имени цели и имеет короткий префикс."""
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    captured: dict[str, object] = {}
    real_mkstemp = fs_module.tempfile.mkstemp

    def spy(*args: Any, **kwargs: Any) -> tuple[int, str]:
        captured.update(kwargs)
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(fs_module.tempfile, "mkstemp", spy)
    target = tmp_path / "file.txt"
    fs_module.atomic_write(target, "данные")

    assert target.read_text(encoding="utf-8") == "данные"
    assert captured.get("prefix") == ".chllm-"
    assert list(tmp_path.glob(".chllm-*.tmp")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-права файлов")
def test_atomic_write_creates_private_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fallback-запись создаёт файл с правами только для владельца (0600)."""
    monkeypatch.setattr(fs_module, "_atomic_write_impl", None)
    target = tmp_path / "secret.json"
    fs_module.atomic_write(target, "{}")

    assert stat.S_IMODE(target.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# metrics.TokenCounter: tiktoken и спецпоследовательности; эвристика для прогноза
# ---------------------------------------------------------------------------


def _install_tiktoken(monkeypatch: pytest.MonkeyPatch, encoding: object) -> None:
    """Подменяет tiktoken на фейковый модуль с заданной кодировкой."""
    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = lambda model: encoding  # type: ignore[attr-defined]
    fake_module.get_encoding = lambda name: encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)


def test_tiktoken_count_treats_special_sequences_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Буквальная спецпоследовательность не роняет count: encode вызывается с disallowed_special=()."""
    seen: list[object] = []

    class _Encoding:
        def encode(self, text: str, disallowed_special: object = "all") -> list[int]:
            seen.append(disallowed_special)
            if disallowed_special == "all" and "<|endoftext|>" in text:
                raise ValueError("Encountered text corresponding to disallowed special token")
            return [1, 2, 3]

    _install_tiktoken(monkeypatch, _Encoding())
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")

    assert counter.count("text <|endoftext|>") == 3
    assert seen == [()]


def test_estimate_completion_tokens_uses_heuristic_for_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Прогноз по заполнителю считается эвристикой, а не токенизацией пробелов."""
    calls: list[str] = []

    class _Encoding:
        def encode(self, text: str, disallowed_special: object = ()) -> list[int]:
            calls.append(text)
            return list(range(13))

    _install_tiktoken(monkeypatch, _Encoding())
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")

    # 1200 символов * 1.2 + 50 = 1490; эвристика ru: 1490 / 2.5 = 596
    assert counter.estimate_completion_tokens(["Hello world " * 100]) == 596
    assert calls == []


# ---------------------------------------------------------------------------
# multimodal: длинный base64 не должен падать на проверке пути
# ---------------------------------------------------------------------------


def test_normalize_image_long_base64_does_not_fail_on_path_check() -> None:
    """Строка base64 длиннее NAME_MAX нормализуется как base64, а не как путь."""
    raw = b"\x89PNG\r\n\x1a\n" + b"\x00" * 400
    encoded = base64.b64encode(raw).decode("ascii")
    assert len(encoded) > 255

    image = normalize_image(encoded)

    assert image.mime_type == "image/png"
    assert image.data == raw


# ---------------------------------------------------------------------------
# Gemini: сообщения с ролью system уходят в system_instruction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_google_messages_system_role_uses_system_instruction() -> None:
    """Системное сообщение Gemini не превращается в пользовательский текст."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client)

    messages = [
        {"role": "system", "content": "инструкция"},
        {"role": "user", "content": "вопрос"},
    ]
    assert await provider.execute(messages) == "ok"

    kwargs = generate.call_args.kwargs
    assert kwargs["config"].system_instruction == "инструкция"
    contents = kwargs["contents"]
    assert isinstance(contents, list) and len(contents) == 1
    parts = contents[0].parts or []
    assert [part.text for part in parts] == ["вопрос"]


@pytest.mark.asyncio
async def test_google_single_system_message_dict_uses_system_instruction() -> None:
    """Одиночное сообщение с ролью system передаётся как system_instruction."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client)

    assert await provider.execute({"role": "system", "content": "только инструкция"}) == "ok"

    kwargs = generate.call_args.kwargs
    assert kwargs["config"].system_instruction == "только инструкция"


# ---------------------------------------------------------------------------
# Router: content_filter с пустым content — это блокировка, а не пустой ответ
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_content_filter_without_content_raises_content_blocked() -> None:
    """finish_reason=content_filter при content=null даёт ContentBlockedError."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"finish_reason": "content_filter", "message": {"content": None}}]}
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = OpenAIRouterProvider(client=mock_client, is_blg=False)

    with pytest.raises(ContentBlockedError):
        await provider.generate("Привет")


# ---------------------------------------------------------------------------
# error_handling: таймауты httpx классифицируются как ProxyConnectionError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timeout_name", ["ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout"])
def test_httpx_timeout_classes_map_to_proxy_connection_error(timeout_name: str) -> None:
    """Конкретные классы таймаутов httpx дают ProxyConnectionError."""
    httpx = pytest.importorskip("httpx")
    timeout_cls = getattr(httpx, timeout_name)

    with pytest.raises(ProxyConnectionError):
        handle_openai_api_error(timeout_cls("timeout"))


# ---------------------------------------------------------------------------
# google_capabilities: ресурсный префикс models/ не ломает определение vision
# ---------------------------------------------------------------------------


def test_model_supports_vision_strips_models_prefix() -> None:
    """Имя вида models/gemini-2.5-flash распознаётся как vision-модель."""
    assert model_supports_vision("models/gemini-2.5-flash") is True
    assert model_supports_vision("gemini-2.5-flash") is True
    assert model_supports_vision("models/text-embedding-004") is False


# ---------------------------------------------------------------------------
# Orchestrator: пустой текст с изображениями и неделимость истории сообщений
# ---------------------------------------------------------------------------


class _MultimodalStubProvider:
    """Заглушка мультимодального провайдера."""

    def __init__(self) -> None:
        self.received: list[object] = []

    async def execute(self, data: object) -> str:
        self.received.append(data)
        return "ok"

    def pack_single_prompt(self, prompt: str) -> str:
        return prompt

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[str]) -> dict[str, object]:
        return {"prompt": prompt, "images": list(images)}


@pytest.mark.asyncio
async def test_execute_single_empty_prompt_with_images_calls_provider() -> None:
    """execute_single("", images=[...]) не возвращает пустую строку по раннему выходу."""
    provider = _MultimodalStubProvider()
    orchestrator = Orchestrator(provider)

    result = await orchestrator.execute_single("", images=["img"])

    assert result == "ok"
    assert provider.received == [{"prompt": "", "images": ["img"]}]


@pytest.mark.asyncio
async def test_orchestrator_does_not_split_message_history_on_content_blocked() -> None:
    """История сообщений Chat API не делится на части при ContentBlockedError."""
    provider = MagicMock()
    provider.pack_single_prompt = lambda p: p
    provider.execute = AsyncMock(side_effect=ContentBlockedError("finish_reason=SAFETY"))
    orchestrator = Orchestrator(provider)
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]

    with pytest.raises(ContentBlockedError):
        await orchestrator.execute(messages)

    provider.execute.assert_awaited_once_with(messages)


# ---------------------------------------------------------------------------
# KeyPoolProvider: упаковка под фактически выбранного провайдера и supports_vision
# ---------------------------------------------------------------------------


class _PoolStubProvider:
    """Провайдер-заглушка для смешанного пула."""

    def __init__(self, tag: str, supports_vision: bool | None = True) -> None:
        self.tag = tag
        self.supports_vision = supports_vision
        self.received: list[object] = []
        self.packed_image_data: list[list[bytes]] = []

    async def execute(self, data: object) -> str:
        self.received.append(data)
        return f"{self.tag}:{data}"

    def pack_single_prompt(self, prompt: str) -> str:
        return prompt

    def pack_multimodal_prompt(self, prompt: str, images: Sequence[str]) -> str:
        normalized = normalize_images(images)  # type: ignore[arg-type]
        self.packed_image_data.append([image.data for image in normalized])
        return f"{self.tag}-packed:{prompt}"


@pytest.mark.asyncio
async def test_pool_packs_multimodal_for_selected_provider() -> None:
    """В смешанном пуле каждый провайдер получает изображения в своём формате."""
    png = b"\x89PNG\r\n\x1a\nfake"
    first = _PoolStubProvider("first")
    second = _PoolStubProvider("second")
    pool = KeyPoolProvider.from_providers([first, second], strategy=RotationStrategy.ROUND_ROBIN)

    request = pool.pack_multimodal_prompt("Опиши", [png])
    assert isinstance(request, MultimodalRequest)

    assert await pool.execute(request) == "first:first-packed:Опиши"
    assert await pool.execute(request) == "second:second-packed:Опиши"
    assert first.received == ["first-packed:Опиши"]
    assert second.received == ["second-packed:Опиши"]
    assert first.packed_image_data == [[png]]
    assert second.packed_image_data == [[png]]


@pytest.mark.asyncio
async def test_pool_multimodal_raises_for_provider_without_vision() -> None:
    """Провайдер с supports_vision=False не получает изображения."""
    png = b"\x89PNG\r\n\x1a\nfake"
    provider = _PoolStubProvider("novision", supports_vision=False)
    pool = KeyPoolProvider.from_providers([provider])

    request = pool.pack_multimodal_prompt("Опиши", [png])
    with pytest.raises(UnsupportedCapabilityError):
        await pool.execute(request)
    assert provider.received == []


@pytest.mark.asyncio
async def test_pool_skips_unsuitable_provider_for_multimodal() -> None:
    """В смешанном пуле текстовый провайдер пропускается в пользу мультимодального."""
    png = b"\x89PNG\r\n\x1a\nfake"
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    multimodal = _PoolStubProvider("vision", supports_vision=True)
    pool = KeyPoolProvider.from_providers([text_only, multimodal], strategy=RotationStrategy.ROUND_ROBIN)

    request = pool.pack_multimodal_prompt("Опиши", [png])
    assert await pool.execute(request) == "vision:vision-packed:Опиши"
    assert text_only.received == []
    assert multimodal.received == ["vision-packed:Опиши"]


@pytest.mark.asyncio
async def test_pool_snapshot_images_before_rotation(tmp_path) -> None:
    """Путь к изображению читается один раз при упаковке; замена файла не меняет запрос."""
    original = b"\x89PNG\r\n\x1a\noriginal"
    image_path = tmp_path / "image.png"
    image_path.write_bytes(original)

    first = _PoolStubProvider("first")
    first.execute = AsyncMock(side_effect=ProxyConnectionError("lost"))  # type: ignore[method-assign]
    second = _PoolStubProvider("second")
    pool = KeyPoolProvider.from_providers([first, second], strategy=RotationStrategy.ROUND_ROBIN)

    request = pool.pack_multimodal_prompt("Опиши", [str(image_path)])
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nreplaced")

    assert await pool.execute(request) == "second:second-packed:Опиши"
    assert second.packed_image_data == [[original]]


# ---------------------------------------------------------------------------
# Второй раунд замечаний CodeRabbit: сообщения, батчи, провайдеры, метрики
# ---------------------------------------------------------------------------


def _openai_mock() -> tuple[OpenAICompatibleProvider, AsyncMock]:
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "ok"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    create = AsyncMock(return_value=mock_response)
    mock_client.chat.completions.create = create
    return OpenAICompatibleProvider(client=mock_client, model="test-model"), create


def _router_mock() -> tuple[OpenAIRouterProvider, AsyncMock]:
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    post = AsyncMock(return_value=mock_response)
    mock_client.post = post
    return OpenAIRouterProvider(client=mock_client, is_blg=False), post


def _google_mock() -> tuple[GoogleGenAIProvider, AsyncMock]:
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    return GoogleGenAIProvider(client=mock_client), generate


@pytest.mark.asyncio
async def test_orchestrator_does_not_split_unified_prompt_for_batchless_provider() -> None:
    """Провайдер со склейкой list[str] (supports_batch_lists=False) не получает части."""
    provider = MagicMock()
    provider.pack_single_prompt = lambda p: p
    provider.supports_batch_lists = False
    provider.execute = AsyncMock(side_effect=ContentBlockedError("blocked"))
    orchestrator = Orchestrator(provider)

    with pytest.raises(ContentBlockedError):
        await orchestrator.execute(["часть 1", "часть 2"])

    provider.execute.assert_awaited_once_with(["часть 1", "часть 2"])


@pytest.mark.asyncio
async def test_orchestrator_splits_non_message_dict_batch() -> None:
    """Список словарей без role/content — батч независимых задач, а не история сообщений."""
    provider = MagicMock()
    provider.pack_single_prompt = lambda p: p

    async def execute(data: object) -> str:
        if isinstance(data, list) and len(data) > 1:
            raise ContentBlockedError("blocked")
        return f"ok:{data}"

    provider.execute = AsyncMock(side_effect=execute)
    orchestrator = Orchestrator(provider)

    result = await orchestrator.execute([{"text": "a"}, {"text": "b"}])

    assert result == ["ok:[{'text': 'a'}]", "ok:[{'text': 'b'}]"]


@pytest.mark.asyncio
async def test_router_generate_preserves_system_instruction_with_messages() -> None:
    """generate(messages=..., system_instruction=...) добавляет системное сообщение, не мутируя вход."""
    provider, post = _router_mock()
    input_messages = [{"role": "user", "content": "Вопрос"}]

    assert await provider.generate(messages=input_messages, system_instruction="Верни JSON") == "ok"

    sent = post.call_args.kwargs["json"]["messages"]
    assert sent == [
        {"role": "system", "content": "Верни JSON"},
        {"role": "user", "content": "Вопрос"},
    ]
    assert input_messages == [{"role": "user", "content": "Вопрос"}]


@pytest.mark.asyncio
async def test_providers_reject_mixed_messages_list() -> None:
    """Смешанный список messages отклоняется через InvalidRequestError у всех провайдеров."""
    data = {"messages": [{"role": "user", "content": "x"}, "y"]}
    openai_provider, _ = _openai_mock()
    router, _ = _router_mock()
    google, _ = _google_mock()

    for provider in (openai_provider, router, google):
        with pytest.raises(InvalidRequestError):
            await provider.execute(data)


@pytest.mark.asyncio
async def test_google_rejects_images_when_supports_vision_false() -> None:
    """supports_vision=False не пропускает image_url в сообщениях в Gemini SDK."""
    mock_client = MagicMock()
    generate = AsyncMock()
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, supports_vision=False)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "что на фото"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]

    with pytest.raises(UnsupportedCapabilityError):
        await provider.execute(messages)
    generate.assert_not_awaited()


def test_tiktoken_missing_package_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Отсутствие tiktoken сопровождается предупреждением о переходе на эвристику."""
    fake_logger = MagicMock()
    monkeypatch.setattr(metrics_module, "logger", fake_logger)
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    counter = TokenCounter(strategy="tiktoken", model="gpt-4")

    assert counter.count("Hello world", language="en") == 5
    assert fake_logger.warning.called


def test_tiktoken_unknown_model_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Неизвестная модель tiktoken сопровождается предупреждением о запасной кодировке."""
    fake_logger = MagicMock()
    monkeypatch.setattr(metrics_module, "logger", fake_logger)

    class _Encoding:
        def encode(self, text: str, disallowed_special: object = ()) -> list[int]:
            return [1, 2]

    def encoding_for_model(model: str) -> Any:
        raise KeyError(model)

    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = encoding_for_model  # type: ignore[attr-defined]
    fake_module.get_encoding = lambda name: _Encoding()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    counter = TokenCounter(strategy="tiktoken", model="unknown-model")

    assert counter.count("Hello world") == 2
    assert fake_logger.warning.called
