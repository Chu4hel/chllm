"""Регрессионные тесты по замечаниям CodeRabbit к PR #5."""

from __future__ import annotations

import base64
import stat
import sys
import threading
import time
import types
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

import chllm._fs as fs_module
import chllm.metrics as metrics_module
from chllm.exceptions import (
    AuthenticationError,
    CHLLMError,
    ContentBlockedError,
    EmptyResponseError,
    InvalidRequestError,
    NoActiveKeysError,
    ProxyConnectionError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
    UnsupportedCapabilityError,
)
from chllm.metrics import TokenCounter
from chllm.multimodal import (
    MultimodalRequest,
    NormalizedImage,
    build_gemini_contents_from_messages,
    normalize_image,
    normalize_images,
    split_gemini_system_instruction,
)
from chllm.orchestrator import Orchestrator
from chllm.providers.callable import GenericCallableProvider
from chllm.providers.error_handling import handle_openai_api_error
from chllm.providers.google_capabilities import model_supports_vision
from chllm.providers.google_genai import GoogleGenAIProvider
from chllm.providers.openai import OpenAICompatibleProvider
from chllm.providers.pool import KeyItem, KeyPoolProvider, KeyStatus, RotationStrategy
from chllm.providers.router import OpenAIRouterProvider
from chllm.summarizer import HierarchicalProcessor, MapReduceConfig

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
    """Запись создаёт файл с правами только для владельца (0600)."""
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


def test_normalize_image_decodes_percent_encoded_data_url() -> None:
    """Percent-encoding (например, %3D) в base64-части data URL декодируется."""
    raw = b"\x89PNG\r\n\x1a\nfake image bytesX"
    encoded = base64.b64encode(raw).decode("ascii")
    assert "=" in encoded
    data_url = "data:image/png;base64," + encoded.replace("=", "%3D")

    image = normalize_image(data_url)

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


# ---------------------------------------------------------------------------
# Третий раунд замечаний CodeRabbit (PR #5)
# ---------------------------------------------------------------------------


class _Product(BaseModel):
    """Модель для проверки снимка изображений в execute_structured."""

    title: str
    price: float


@pytest.mark.asyncio
async def test_wrapped_connect_error_in_chain_maps_to_proxy_connection_error() -> None:
    """Промежуточная причина httpx.ConnectError в цепочке APIConnectionError даёт ProxyConnectionError."""
    httpx = pytest.importorskip("httpx")

    class _FakeAPIConnectionError(Exception):
        pass

    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    try:
        try:
            raise httpx.ConnectError("DNS lookup failed", request=req)
        except httpx.ConnectError as exc:
            raise _FakeAPIConnectionError("Connection error.") from exc
    except _FakeAPIConnectionError as outer:
        provider, create = _openai_mock()
        create.side_effect = outer
        with pytest.raises(ProxyConnectionError):
            await provider.execute("Привет")


@pytest.mark.asyncio
async def test_http_reason_phrase_does_not_hide_daily_quota() -> None:
    """Исключение от response.raise_for_status() с телом «daily quota» — QuotaExceededError."""
    httpx = pytest.importorskip("httpx")
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx.Response(429, text="daily quota exceeded per day", request=req)
    with pytest.raises(httpx.HTTPStatusError) as err_info:
        resp.raise_for_status()

    provider, create = _openai_mock()
    create.side_effect = err_info.value
    with pytest.raises(QuotaExceededError):
        await provider.execute("Привет")


@pytest.mark.asyncio
async def test_openai_rejects_images_on_direct_execute_when_vision_disabled() -> None:
    """Прямой execute с image_url при supports_vision=False отклоняется UnsupportedCapabilityError."""
    mock_client = MagicMock()
    create = AsyncMock()
    mock_client.chat.completions.create = create
    provider = OpenAICompatibleProvider(client=mock_client, model="text-only", supports_vision=False)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "опиши"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]

    for payload in (messages, {"messages": messages}, messages[0]):
        with pytest.raises(UnsupportedCapabilityError):
            await provider.execute(payload)
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_router_rejects_images_when_vision_disabled() -> None:
    """Роутер с supports_vision=False отклоняет image_url в messages."""
    mock_client = MagicMock()
    post = AsyncMock()
    mock_client.post = post
    provider = OpenAIRouterProvider(client=mock_client, is_blg=False, supports_vision=False)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "опиши"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]

    with pytest.raises(UnsupportedCapabilityError):
        await provider.generate(messages=messages)
    with pytest.raises(UnsupportedCapabilityError):
        await provider.execute(messages)
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_google_timeout_estimation_counts_contents_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Таймаут оценивается по тексту contents, а не по пустому prompt."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
    provider = GoogleGenAIProvider(client=mock_client)
    captured: list[int] = []

    def fake_timeout(tokens: int) -> float:
        captured.append(tokens)
        return 1.0

    monkeypatch.setattr(provider, "calculate_dynamic_timeout", fake_timeout)
    contents = [types.SimpleNamespace(parts=[types.SimpleNamespace(text="x" * 24000)])]

    assert await provider.generate(contents=contents) == "ok"
    assert captured == [6000]

    captured.clear()
    assert await provider.generate(contents=contents, expected_output_tokens=42) == "ok"
    assert captured == [42]


@pytest.mark.asyncio
async def test_google_rejects_native_content_with_image_when_vision_disabled() -> None:
    """Native Content/Part с вложением-изображением отклоняется при supports_vision=False."""
    google_types = pytest.importorskip("google.genai.types")
    mock_client = MagicMock()
    generate = AsyncMock()
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, supports_vision=False)
    part = google_types.Part.from_bytes(data=b"\x89PNG\r\n\x1a\nfake", mime_type="image/png")
    content = google_types.Content(role="user", parts=[part])

    for payload in ([content], content):
        with pytest.raises(UnsupportedCapabilityError):
            await provider.execute(payload)
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_google_merges_instance_and_request_system_instruction() -> None:
    """Инструкция экземпляра сохраняется вместе с инструкцией запроса."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, system_instruction="базовая")

    await provider.execute({"prompt": "вопрос", "system_instruction": "доп"})
    assert generate.call_args.kwargs["config"].system_instruction == "базовая\n\nдоп"

    await provider.execute([{"role": "system", "content": "из истории"}, {"role": "user", "content": "вопрос"}])
    assert generate.call_args.kwargs["config"].system_instruction == "базовая\n\nиз истории"


@pytest.mark.asyncio
async def test_pool_vision_key_cooldown_keeps_no_active_keys_error() -> None:
    """Когда vision-провайдер временно в cooldown, пул не выдаёт UnsupportedCapabilityError."""
    png = b"\x89PNG\r\n\x1a\nfake"
    vision = _PoolStubProvider("vision", supports_vision=True)
    text = _PoolStubProvider("text", supports_vision=False)
    pool = KeyPoolProvider.from_providers([vision, text], strategy=RotationStrategy.ROUND_ROBIN)
    pool._keys[0].mark_rate_limited(600.0)

    request = pool.pack_multimodal_prompt("Опиши", [png])
    with pytest.raises(NoActiveKeysError):
        await pool.execute(request)
    assert vision.received == []
    assert text.received == []


@pytest.mark.asyncio
async def test_pool_continues_after_nested_pool_rejects_vision() -> None:
    """UnsupportedCapabilityError от вложенного пула не обрывает поиск vision-провайдера."""
    png = b"\x89PNG\r\n\x1a\nfake"
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    inner = KeyPoolProvider.from_providers([text_only])
    vision = _PoolStubProvider("vision", supports_vision=True)
    outer = KeyPoolProvider.from_providers([inner, vision], strategy=RotationStrategy.ROUND_ROBIN)

    request = outer.pack_multimodal_prompt("Опиши", [png])
    assert await outer.execute(request) == "vision:vision-packed:Опиши"
    assert text_only.received == []
    assert vision.received == ["vision-packed:Опиши"]


@pytest.mark.asyncio
async def test_pool_batch_support_requires_all_known_providers() -> None:
    """supports_batch_lists пула истинно только если все известные провайдеры поддерживают батчи."""
    batch_provider = _PoolStubProvider("batch")
    text_provider = _PoolStubProvider("text")
    text_provider.supports_batch_lists = False  # type: ignore[attr-defined]
    pool = KeyPoolProvider.from_providers([batch_provider, text_provider], strategy=RotationStrategy.ROUND_ROBIN)

    assert pool.supports_batch_lists is False
    assert await pool.execute("раз") == "batch:раз"
    assert pool.supports_batch_lists is False

    single_pool = KeyPoolProvider.from_providers([batch_provider], strategy=RotationStrategy.ROUND_ROBIN)
    assert single_pool.supports_batch_lists is True


@pytest.mark.asyncio
async def test_pool_batch_support_uses_provider_factory_before_first_request() -> None:
    """supports_batch_lists учитывает провайдеров, создаваемых фабрикой, до первого запроса."""
    batch_provider = _PoolStubProvider("batch")
    pool = KeyPoolProvider(keys=["key-1"], provider_factory=lambda key: batch_provider)

    assert pool.supports_batch_lists is True


@pytest.mark.asyncio
async def test_execute_structured_snapshots_images_across_retries(tmp_path) -> None:
    """Изображения снимаются один раз на весь цикл self-correction в execute_structured."""
    original = b"\x89PNG\r\n\x1a\noriginal"
    changed = b"\x89PNG\r\n\x1a\nchanged!"
    image_path = tmp_path / "img.png"
    image_path.write_bytes(original)
    seen: list[bytes] = []

    class _Provider:
        def __init__(self) -> None:
            self.calls = 0

        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

        def pack_multimodal_prompt(self, prompt: str, images: Sequence[object]) -> dict[str, object]:
            imgs = normalize_images(images)  # type: ignore[arg-type]
            seen.append(imgs[0].data)
            return {"prompt": prompt, "images": [image.data for image in imgs]}

        async def execute(self, data: object) -> str:
            self.calls += 1
            if self.calls == 1:
                image_path.write_bytes(changed)
                return '{"items": [{"title": "Broken"'
            return '{"items": [{"title": "Pen", "price": 1.5}]}'

    orchestrator = Orchestrator(_Provider())
    result = await orchestrator.execute_structured("Prompt", _Product, images=[image_path], max_correction_retries=1)

    assert len(result) == 1
    assert result[0].title == "Pen"
    assert seen == [original, original]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_chunk_error", [True, False])
async def test_reduce_intermediate_error_respects_flag(
    monkeypatch: pytest.MonkeyPatch, fail_on_chunk_error: bool
) -> None:
    """Отказ одной промежуточной группы Reduce не обрывает остальные при fail_on_chunk_error=False."""
    provider = MagicMock()
    provider.pack_single_prompt = lambda p: p
    orchestrator = Orchestrator(provider)
    config = MapReduceConfig(chunk_size=10, overlap_tokens=0, fail_on_chunk_error=fail_on_chunk_error)
    processor = HierarchicalProcessor(orchestrator, config=config)
    calls = {"n": 0}

    async def execute_single(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return "summary"

    monkeypatch.setattr(orchestrator, "execute_single", AsyncMock(side_effect=execute_single))

    if fail_on_chunk_error:
        with pytest.raises(CHLLMError):
            await processor._hierarchical_reduce(["A" * 500, "B" * 500])
    else:
        assert await processor._hierarchical_reduce(["A" * 500, "B" * 500]) == "summary"


# ---------------------------------------------------------------------------
# Пятый раунд замечаний CodeRabbit (PR #5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_structured_checks_vision_before_reading_images(monkeypatch: pytest.MonkeyPatch) -> None:
    """Провайдер с supports_vision=False получает UnsupportedCapabilityError до чтения файлов."""
    import chllm.orchestrator as orchestrator_module

    calls = {"n": 0}

    def fail_normalize(image: object) -> object:
        calls["n"] += 1
        raise OSError("unreadable image")

    monkeypatch.setattr(orchestrator_module, "normalize_image", fail_normalize)

    class _Provider:
        supports_vision = False

        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

        def pack_multimodal_prompt(self, prompt: str, images: Sequence[object]) -> str:
            return prompt

        async def execute(self, data: object) -> str:
            return "ok"

    orchestrator = Orchestrator(_Provider())
    with pytest.raises(UnsupportedCapabilityError):
        await orchestrator.execute_structured("Prompt", _Product, images=["missing.png"])
    assert calls["n"] == 0


def test_model_supports_vision_normalizes_vertex_resource_names() -> None:
    """Ресурсные имена Vertex AI и сокращение google/ нормализуются перед проверкой семейства."""
    assert model_supports_vision("publishers/google/models/gemini-2.5-flash") is True
    assert (
        model_supports_vision("projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.5-flash")
        is True
    )
    assert model_supports_vision("google/gemini-2.5-flash") is True
    assert model_supports_vision("publishers/google/models/gemini-2.5-flash-preview-tts") is False
    assert model_supports_vision("publishers/google/models/text-embedding-004") is False


@pytest.mark.asyncio
async def test_google_generate_rejects_dict_contents_with_image_when_vision_disabled() -> None:
    """Словарная форма contents с inline_data-изображением отклоняется при supports_vision=False."""
    mock_client = MagicMock()
    generate = AsyncMock()
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, supports_vision=False)
    contents = {
        "role": "user",
        "parts": [{"inline_data": {"mime_type": "image/png", "data": b"\x89PNG\r\n\x1a\nfake"}}],
    }

    with pytest.raises(UnsupportedCapabilityError):
        await provider.generate(contents=contents)
    generate.assert_not_awaited()

    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    text_contents = {"role": "user", "parts": [{"text": "привет"}]}
    assert await provider.generate(contents=text_contents) == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload_kind", ["list", "messages_dict", "single_message"])
async def test_pool_skips_visionless_provider_for_ready_messages(payload_kind: str) -> None:
    """Готовые сообщения с image_url пропускают провайдера без vision и сохраняют структуру."""
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    vision = _PoolStubProvider("vision", supports_vision=True)
    pool = KeyPoolProvider.from_providers([text_only, vision], strategy=RotationStrategy.ROUND_ROBIN)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "опиши"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    if payload_kind == "list":
        payload: object = messages
    elif payload_kind == "messages_dict":
        payload = {"messages": messages}
    else:
        payload = messages[0]

    result = await pool.execute(payload)

    assert result == f"vision:{payload}"
    assert text_only.received == []
    assert vision.received == [payload]


@pytest.mark.asyncio
async def test_pool_continues_after_provider_rejects_images_in_ready_messages() -> None:
    """UnsupportedCapabilityError от провайдера на готовых сообщениях с картинкой ротирует пул."""
    rejecting = _PoolStubProvider("rejecting", supports_vision=None)
    rejecting.execute = AsyncMock(side_effect=UnsupportedCapabilityError("no images"))  # type: ignore[method-assign]
    vision = _PoolStubProvider("vision", supports_vision=True)
    pool = KeyPoolProvider.from_providers([rejecting, vision], strategy=RotationStrategy.ROUND_ROBIN)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "опиши"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]

    result = await pool.execute(messages)

    assert result == f"vision:{messages}"
    assert rejecting.received == []
    assert vision.received == [messages]


# ---------------------------------------------------------------------------
# Шестой раунд замечаний CodeRabbit (PR #5)
# ---------------------------------------------------------------------------


def test_retry_after_infinite_value_falls_back() -> None:
    """Бесконечный Retry-After отклоняется: используется тело или значение по умолчанию."""
    cases = [
        ('{"error": {"message": "Too many requests", "retryDelay": "75s"}}', 75.0),
        ("Too many requests", 60.0),
    ]
    for body, expected in cases:
        err = _status_exception(429, body, {"Retry-After": "inf"})
        with pytest.raises(RateLimitError) as exc_info:
            handle_openai_api_error(err)
        assert exc_info.value.retry_delay == expected


def test_generic_quota_exceeded_with_minute_limit_stays_rate_limit_error() -> None:
    """Общий код quota_exceeded при явном минутном лимите остаётся RateLimitError."""
    body = '{"error": {"code": "quota_exceeded", "message": "Requests per minute limit reached"}}'
    err = _status_exception(429, body, {})
    with pytest.raises(RateLimitError):
        handle_openai_api_error(err)


@pytest.mark.asyncio
async def test_pool_handles_non_mapping_messages_without_attribute_error() -> None:
    """Несловарный элемент messages не роняет пул и передаётся пользовательскому провайдеру как есть."""
    provider = _PoolStubProvider("text")
    pool = KeyPoolProvider.from_providers([provider])
    payload = {"messages": [{"role": "user", "content": "x"}, "y"]}

    result = await pool.execute(payload)

    assert result == f"text:{payload}"
    assert provider.received == [payload]


@pytest.mark.asyncio
async def test_pool_preserves_invalid_request_error_for_bad_messages() -> None:
    """Для OpenAI-провайдера некорректные messages по-прежнему дают InvalidRequestError."""
    provider, create = _openai_mock()
    pool = KeyPoolProvider.from_providers([provider])

    with pytest.raises(InvalidRequestError):
        await pool.execute({"messages": [{"role": "user", "content": "x"}, "y"]})
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_pool_routes_native_gemini_content_with_image_to_vision_provider() -> None:
    """Нативный Content/Part с inline_data-изображением направляется vision-провайдеру."""
    image_part = types.SimpleNamespace(inline_data=types.SimpleNamespace(mime_type="image/png", data=b"png"))
    content = types.SimpleNamespace(role="user", parts=[image_part])
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    vision = _PoolStubProvider("vision", supports_vision=True)
    pool = KeyPoolProvider.from_providers([text_only, vision], strategy=RotationStrategy.ROUND_ROBIN)

    await pool.execute([content])

    assert text_only.received == []
    assert vision.received == [[content]]


@pytest.mark.asyncio
async def test_pool_passes_native_text_content_to_text_only_provider() -> None:
    """Нативный текстовый Content передаётся провайдеру без vision-фильтрации."""
    content = types.SimpleNamespace(role="user", parts=[types.SimpleNamespace(text="привет")])
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    pool = KeyPoolProvider.from_providers([text_only])

    await pool.execute([content])

    assert text_only.received == [[content]]


@pytest.mark.asyncio
async def test_pool_routes_ready_multimodal_messages_to_generic_callable_provider() -> None:
    """Готовые сообщения с изображениями принимает GenericCallableProvider без упаковщика."""
    seen: list[object] = []

    async def call(data: object) -> str:
        seen.append(data)
        return "ok"

    pool = KeyPoolProvider.from_providers([GenericCallableProvider(call)])
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        }
    ]

    assert await pool.execute(messages) == "ok"
    assert seen == [messages]


def test_pool_pack_multimodal_prompt_preserves_unrecognized_image(tmp_path) -> None:
    """Нестандартный элемент изображения сохраняется для пользовательского упаковщика."""
    image_path = tmp_path / "img.png"
    data = b"\x89PNG\r\n\x1a\noriginal"
    image_path.write_bytes(data)
    pool = KeyPoolProvider.from_providers([_PoolStubProvider("p")])

    request = pool.pack_multimodal_prompt("Опиши", [image_path, "img1"])

    assert isinstance(request, MultimodalRequest)
    assert isinstance(request.images[0], NormalizedImage)
    assert request.images[0].data == data
    assert request.images[1] == "img1"


@pytest.mark.asyncio
async def test_pool_does_not_exhaust_key_on_nested_no_active_keys_error() -> None:
    """NoActiveKeysError вложенного пула не переводит внешний ключ в EXHAUSTED."""
    failing = _PoolStubProvider("failing")
    failing.execute = AsyncMock(side_effect=NoActiveKeysError("нет активных ключей"))  # type: ignore[method-assign]
    inner = KeyPoolProvider.from_providers([failing])
    fallback = _PoolStubProvider("fallback")
    outer = KeyPoolProvider.from_providers([inner, fallback], strategy=RotationStrategy.ROUND_ROBIN)

    result = await outer.execute("запрос")

    assert result == "fallback:запрос"
    assert outer._keys[0].status == KeyStatus.ACTIVE


@pytest.mark.asyncio
async def test_router_rejects_images_from_extra_payload_when_vision_disabled() -> None:
    """extra_payload не может подменить messages с изображениями при supports_vision=False."""
    mock_client = MagicMock()
    post = AsyncMock()
    mock_client.post = post
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        }
    ]
    provider = OpenAIRouterProvider(
        client=mock_client,
        is_blg=False,
        supports_vision=False,
        extra_payload={"messages": messages},
    )

    with pytest.raises(UnsupportedCapabilityError):
        await provider.generate("привет")
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_pool_all_vision_disabled_rejected_before_reading_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пул без vision-провайдеров отклоняет запрос до чтения файлов изображений."""
    import chllm.orchestrator as orchestrator_module

    calls = {"n": 0}

    def fail_normalize(image: object) -> object:
        calls["n"] += 1
        raise OSError("unreadable image")

    monkeypatch.setattr(orchestrator_module, "normalize_image", fail_normalize)
    pool = KeyPoolProvider.from_providers([_PoolStubProvider("textonly", supports_vision=False)])
    orchestrator = Orchestrator(pool)

    with pytest.raises(UnsupportedCapabilityError):
        await orchestrator.execute_single("Опиши", images=["missing.png"])
    assert calls["n"] == 0


def test_model_supports_vision_supports_flash_aliases() -> None:
    """Официальные alias Flash и Flash-Lite считаются vision-моделями."""
    assert model_supports_vision("gemini-flash-latest") is True
    assert model_supports_vision("gemini-flash-lite-latest") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("system_key", ["system_instruction", "system_prompt"])
async def test_router_single_message_preserves_system_instruction(system_key: str) -> None:
    """Одиночное сообщение с system_instruction/system_prompt передаёт инструкцию отдельно."""
    provider, post = _router_mock()

    result = await provider.execute({"role": "user", "content": "Вопрос", system_key: "Верни JSON"})

    assert result == "ok"
    messages = post.call_args.kwargs["json"]["messages"]
    assert messages == [
        {"role": "system", "content": "Верни JSON"},
        {"role": "user", "content": "Вопрос"},
    ]
    assert system_key not in messages[1]


def test_model_supports_vision_supports_robotics_er_2() -> None:
    """gemini-robotics-er-2-preview поддерживает изображения."""
    assert model_supports_vision("gemini-robotics-er-2-preview") is True


@pytest.mark.parametrize("exc_name", ["WriteError", "CloseError"])
def test_httpx_network_error_subclasses_map_to_proxy_connection_error(exc_name: str) -> None:
    """WriteError/CloseError через предка httpx.NetworkError классифицируются как сетевые."""
    httpx = pytest.importorskip("httpx")
    exc_cls = getattr(httpx, exc_name)
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")

    with pytest.raises(ProxyConnectionError):
        handle_openai_api_error(exc_cls("network failure", request=req))


@pytest.mark.asyncio
async def test_google_generate_rejects_camelcase_dict_contents_image() -> None:
    """camelCase-ключи inlineData/mimeType в словарных contents отклоняются без vision."""
    mock_client = MagicMock()
    generate = AsyncMock()
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, supports_vision=False)
    contents = {
        "role": "user",
        "parts": [{"inlineData": {"mimeType": "image/png", "data": b"\x89PNG\r\n\x1a\nfake"}}],
    }

    with pytest.raises(UnsupportedCapabilityError):
        await provider.generate(contents=contents)
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_router_rejects_images_in_tuple_extra_payload_when_vision_disabled() -> None:
    """Кортеж сообщений в extra_payload также проверяется на изображения."""
    mock_client = MagicMock()
    post = AsyncMock()
    mock_client.post = post
    messages = (
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        },
    )
    provider = OpenAIRouterProvider(
        client=mock_client,
        is_blg=False,
        supports_vision=False,
        extra_payload={"messages": messages},
    )

    with pytest.raises(UnsupportedCapabilityError):
        await provider.generate("привет")
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_pool_without_packer_rejected_before_reading_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пул только из GenericCallableProvider отклоняет images до чтения файлов."""
    import chllm.orchestrator as orchestrator_module

    calls = {"n": 0}

    def fail_normalize(image: object) -> object:
        calls["n"] += 1
        raise OSError("unreadable image")

    monkeypatch.setattr(orchestrator_module, "normalize_image", fail_normalize)

    async def call(data: object) -> str:
        return "ok"

    pool = KeyPoolProvider.from_providers([GenericCallableProvider(call)])
    orchestrator = Orchestrator(pool)

    with pytest.raises(UnsupportedCapabilityError):
        await orchestrator.execute_single("Опиши", images=["missing.png"])
    with pytest.raises(UnsupportedCapabilityError):
        await orchestrator.execute_structured("Опиши", _Product, images=["missing.png"])
    assert calls["n"] == 0


def test_403_moderation_maps_to_content_blocked() -> None:
    """403 с признаками модерации классифицируется как ContentBlockedError, а не авторизация."""
    err = _status_exception(403, "content_filter triggered", {})
    with pytest.raises(ContentBlockedError):
        handle_openai_api_error(err)


def test_403_forbidden_stays_authentication_error() -> None:
    """403 без признаков модерации остаётся AuthenticationError."""
    err = _status_exception(403, "Forbidden", {})
    with pytest.raises(AuthenticationError):
        handle_openai_api_error(err)


def test_unauthorized_text_with_other_status_not_auth_error() -> None:
    """Текст unauthorized при другом HTTP-статусе не приводит к блокировке ключа."""
    err = _status_exception(400, "unauthorized token mentioned in prompt", {})
    with pytest.raises(CHLLMError) as exc_info:
        handle_openai_api_error(err)
    assert not isinstance(exc_info.value, AuthenticationError)


# ---------------------------------------------------------------------------
# Четвёртый раунд замечаний CodeRabbit (PR #5)
# ---------------------------------------------------------------------------


def test_tiktoken_loading_timeout_falls_back_to_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Зависшая загрузка кодировки не блокирует count: используется эвристика."""
    release = threading.Event()

    def slow(model: str) -> Any:
        release.wait(1.0)
        return object()

    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = slow  # type: ignore[attr-defined]
    fake_module.get_encoding = slow  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    monkeypatch.setattr(metrics_module, "_TIKTOKEN_LOAD_TIMEOUT", 0.05)
    monkeypatch.setattr(metrics_module, "_pending_load_thread", None)

    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    assert counter.count("Hello world", language="en") == 5

    release.set()
    pending = metrics_module._pending_load_thread
    if pending is not None:
        pending.join(timeout=1.0)
    metrics_module._pending_load_thread = None


def test_tiktoken_fallback_loading_timeout_falls_back_to_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Зависшая запасная загрузка cl100k_base также не блокирует count."""
    release = threading.Event()

    def unknown_model(model: str) -> Any:
        raise KeyError(model)

    def slow_encoding(name: str) -> Any:
        release.wait(1.0)
        return object()

    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = unknown_model  # type: ignore[attr-defined]
    fake_module.get_encoding = slow_encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    monkeypatch.setattr(metrics_module, "_TIKTOKEN_LOAD_TIMEOUT", 0.05)
    monkeypatch.setattr(metrics_module, "_pending_load_thread", None)

    counter = TokenCounter(strategy="tiktoken", model="unknown-model")
    assert counter.count("Hello world", language="en") == 5

    release.set()
    pending = metrics_module._pending_load_thread
    if pending is not None:
        pending.join(timeout=1.0)
    metrics_module._pending_load_thread = None


def test_tiktoken_loader_does_not_spawn_new_thread_while_previous_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пока предыдущая загрузка не завершилась, новые потоки не создаются."""
    release = threading.Event()
    calls = {"n": 0}

    def slow(model: str) -> Any:
        calls["n"] += 1
        release.wait(1.0)
        return object()

    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = slow  # type: ignore[attr-defined]
    fake_module.get_encoding = slow  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    monkeypatch.setattr(metrics_module, "_TIKTOKEN_LOAD_TIMEOUT", 0.05)
    monkeypatch.setattr(metrics_module, "_pending_load_thread", None)

    first = TokenCounter(strategy="tiktoken", model="gpt-4")
    assert first.count("Hello world", language="en") == 5
    pending = metrics_module._pending_load_thread
    assert pending is not None and pending.is_alive()

    second = TokenCounter(strategy="tiktoken", model="gpt-4")
    assert second.count("Hello world", language="en") == 5
    assert calls["n"] == 1
    assert metrics_module._pending_load_thread is pending

    release.set()
    pending.join(timeout=1.0)
    metrics_module._pending_load_thread = None


@pytest.mark.asyncio
async def test_execute_structured_snapshots_normalizable_images_alongside_custom(tmp_path) -> None:
    """Нестандартный элемент не отменяет снимок остальных изображений."""
    original = b"\x89PNG\r\n\x1a\noriginal"
    changed = b"\x89PNG\r\n\x1a\nchanged!"
    image_path = tmp_path / "img.png"
    image_path.write_bytes(original)
    seen: list[tuple[object, ...]] = []

    class _Provider:
        def __init__(self) -> None:
            self.calls = 0

        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

        def pack_multimodal_prompt(self, prompt: str, images: Sequence[object]) -> dict[str, object]:
            received = tuple(images)
            seen.append(received)
            return {"prompt": prompt, "images": received}

        async def execute(self, data: object) -> str:
            self.calls += 1
            if self.calls == 1:
                image_path.write_bytes(changed)
                return '{"items": [{"title": "Broken"'
            return '{"items": [{"title": "Pen", "price": 1.5}]}'

    orchestrator = Orchestrator(_Provider())
    result = await orchestrator.execute_structured(
        "Prompt", _Product, images=[image_path, "img1"], max_correction_retries=1
    )

    assert result[0].title == "Pen"
    assert len(seen) == 2
    for first, second in seen:
        assert isinstance(first, NormalizedImage)
        assert first.data == original
        assert second == "img1"


def test_suppressed_timeout_context_does_not_hide_auth_error() -> None:
    """401, созданный через `from None`, остаётся AuthenticationError, а не сетевым таймаутом."""
    httpx = pytest.importorskip("httpx")
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    try:
        try:
            raise httpx.ReadTimeout("timeout", request=req)
        except httpx.ReadTimeout:
            try:
                resp = httpx.Response(401, text="unauthorized", request=req)
                resp.raise_for_status()
            except httpx.HTTPStatusError:
                raise RuntimeError("401") from None
    except RuntimeError as outer:
        outer.status_code = 401  # type: ignore[attr-defined]
        outer.response = types.SimpleNamespace(  # type: ignore[attr-defined]
            status_code=401, text="unauthorized", headers={}
        )
        with pytest.raises(AuthenticationError):
            handle_openai_api_error(outer)


def _status_exception(status: int, body: str, headers: dict[str, str]) -> BaseException:
    """Создаёт исключение с полями ответа, которые разбирает handle_openai_api_error."""
    response = types.SimpleNamespace(status_code=status, text=body, headers=headers)
    err = RuntimeError(f"HTTP {status}")
    err.status_code = status  # type: ignore[attr-defined]
    err.response = response  # type: ignore[attr-defined]
    return err


def test_retry_after_header_sets_rate_limit_delay() -> None:
    """Заголовок Retry-After задаёт retry_delay для 429."""
    err = _status_exception(429, '{"error": {"message": "Too many requests"}}', {"Retry-After": "120"})
    with pytest.raises(RateLimitError) as exc_info:
        handle_openai_api_error(err)
    assert exc_info.value.retry_delay == 120.0


def test_retry_after_header_sets_service_unavailable_delay() -> None:
    """Заголовок Retry-After задаёт retry_delay для 503."""
    err = _status_exception(503, "Service Unavailable", {"retry-after": "45"})
    with pytest.raises(ServiceUnavailableError) as exc_info:
        handle_openai_api_error(err)
    assert exc_info.value.retry_delay == 45.0


def test_rate_limit_falls_back_to_body_retry_delay_without_header() -> None:
    """Без заголовка Retry-After задержка берётся из тела (retryDelay)."""
    body = '{"error": {"message": "Too many requests", "retryDelay": "75s"}}'
    err = _status_exception(429, body, {})
    with pytest.raises(RateLimitError) as exc_info:
        handle_openai_api_error(err)
    assert exc_info.value.retry_delay == 75.0


def test_structured_insufficient_quota_maps_to_quota_exceeded() -> None:
    """Структурированный код insufficient_quota распознаётся как исчерпанная квота."""
    body = '{"error": {"type": "insufficient_quota", "message": "Credit balance exhausted"}}'
    err = _status_exception(429, body, {})
    with pytest.raises(QuotaExceededError):
        handle_openai_api_error(err)


def test_regular_rate_limit_429_stays_rate_limit_error() -> None:
    """Обычный временный 429 без кода квоты остаётся RateLimitError."""
    body = '{"error": {"type": "rate_limit_exceeded", "message": "Rate limit reached"}}'
    err = _status_exception(429, body, {})
    with pytest.raises(RateLimitError):
        handle_openai_api_error(err)


def test_model_supports_vision_excludes_tts_variants() -> None:
    """TTS-варианты Gemini не считаются моделями с поддержкой изображений."""
    assert model_supports_vision("gemini-2.5-flash-preview-tts") is False
    assert model_supports_vision("models/gemini-2.5-flash-preview-tts") is False
    assert model_supports_vision("gemini-2.5-flash") is True


@pytest.mark.asyncio
async def test_google_generate_rejects_image_contents_when_vision_disabled() -> None:
    """Прямой generate с изображением в contents отклоняется до обращения к SDK."""
    google_types = pytest.importorskip("google.genai.types")
    mock_client = MagicMock()
    generate = AsyncMock()
    mock_client.aio.models.generate_content = generate
    provider = GoogleGenAIProvider(client=mock_client, supports_vision=False)
    part = google_types.Part.from_bytes(data=b"\x89PNG\r\n\x1a\nfake", mime_type="image/png")
    content = google_types.Content(role="user", parts=[part])

    for contents in (content, [content]):
        with pytest.raises(UnsupportedCapabilityError):
            await provider.generate(contents=contents)
    generate.assert_not_awaited()

    text_contents = [types.SimpleNamespace(parts=[types.SimpleNamespace(text="привет")])]
    mock_response = MagicMock()
    mock_response.text = "ok"
    generate = AsyncMock(return_value=mock_response)
    mock_client.aio.models.generate_content = generate
    assert await provider.generate(contents=text_contents) == "ok"


@pytest.mark.asyncio
async def test_pool_batch_support_checks_nested_pool_capabilities() -> None:
    """Внешний пул учитывает ограничение батчей вложенного пула до и после запроса."""
    batch_provider = _PoolStubProvider("batch")
    batch_provider.execute = AsyncMock(side_effect=ContentBlockedError("blocked"))  # type: ignore[method-assign]
    text_provider = _PoolStubProvider("text")
    text_provider.supports_batch_lists = False  # type: ignore[attr-defined]
    inner = KeyPoolProvider.from_providers([batch_provider, text_provider], strategy=RotationStrategy.PRIORITY)
    outer = KeyPoolProvider.from_providers([inner], strategy=RotationStrategy.PRIORITY)

    assert inner.supports_batch_lists is False
    assert outer.supports_batch_lists is False
    with pytest.raises(ContentBlockedError):
        await outer.execute(["a", "b"])
    assert inner.supports_batch_lists is False
    assert outer.supports_batch_lists is False


# ---------------------------------------------------------------------------
# Замечания ревью после правок раунда 7
# ---------------------------------------------------------------------------


def test_tiktoken_encoding_initial_load_is_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Второй поток того же TokenCounter ждёт загрузку и получает точный результат."""
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    class _Encoding:
        def encode(self, text: str, disallowed_special: object = ()) -> list[int]:
            return [1, 2]

    def encoding_for_model(model: str) -> _Encoding:
        calls["n"] += 1
        started.set()
        release.wait(1.0)
        return _Encoding()

    fake_module = types.ModuleType("tiktoken")
    fake_module.encoding_for_model = encoding_for_model  # type: ignore[attr-defined]
    fake_module.get_encoding = lambda name: _Encoding()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    monkeypatch.setattr(metrics_module, "_pending_load_thread", None)

    counter = TokenCounter(strategy="tiktoken", model="gpt-4")
    results: list[int] = []

    def worker() -> None:
        results.append(counter.count("Hello world"))

    first = threading.Thread(target=worker)
    first.start()
    assert started.wait(1.0)

    second = threading.Thread(target=worker)
    second.start()
    time.sleep(0.05)
    release.set()
    first.join(timeout=2.0)
    second.join(timeout=2.0)

    assert calls["n"] == 1
    assert results == [2, 2]
    metrics_module._pending_load_thread = None


@pytest.mark.asyncio
async def test_google_rejects_local_path_and_https_in_image_url(tmp_path) -> None:
    """image_url в сообщениях Gemini принимает только data URL, не читая локальные файлы."""
    pytest.importorskip("google.genai.types")
    image_path = tmp_path / "secret.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nsecret")

    local_messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(image_path)}}]}]
    with pytest.raises(InvalidRequestError):
        build_gemini_contents_from_messages(local_messages)

    https_messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}
    ]
    with pytest.raises(InvalidRequestError) as exc_info:
        build_gemini_contents_from_messages(https_messages)
    assert "URL" in str(exc_info.value)

    raw = b"\x89PNG\r\n\x1a\nfake"
    data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    data_messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]}]
    assert build_gemini_contents_from_messages(data_messages)


def test_403_api_key_blocked_maps_to_authentication_error() -> None:
    """403 с кодом api_key_blocked относится к ошибкам авторизации, а не модерации."""
    body = '{"error": {"code": "api_key_blocked", "message": "API key blocked"}}'
    err = _status_exception(403, body, {})
    with pytest.raises(AuthenticationError):
        handle_openai_api_error(err)


def test_400_api_key_blocked_is_not_content_blocked() -> None:
    """api_key_blocked при другом статусе не превращается в ContentBlockedError."""
    body = '{"error": {"code": "api_key_blocked", "message": "API key blocked"}}'
    err = _status_exception(400, body, {})
    with pytest.raises(CHLLMError) as exc_info:
        handle_openai_api_error(err)
    assert not isinstance(exc_info.value, ContentBlockedError)


@pytest.mark.asyncio
async def test_openai_empty_choices_preserves_response_fragment() -> None:
    """Ответ без choices сохраняет ограниченный диагностический фрагмент."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = []
    mock_response.model_dump.return_value = {"id": "resp_123", "error": {"message": "quota"}}
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
    provider = OpenAICompatibleProvider(client=mock_client, model="test-model")

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    fragment = exc_info.value.raw_fragment
    assert fragment is not None
    assert "resp_123" in fragment


@pytest.mark.asyncio
async def test_openai_none_response_has_no_fragment() -> None:
    """Для response=None диагностический фрагмент остаётся None."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=None)
    provider = OpenAICompatibleProvider(client=mock_client, model="test-model")

    with pytest.raises(EmptyResponseError) as exc_info:
        await provider.execute("Привет")

    assert exc_info.value.raw_fragment is None


def test_mark_success_does_not_reactivate_cooldown_or_banned_key() -> None:
    """Успех старого запроса не снимает COOLDOWN/BANNED с ключа."""
    item = KeyItem(key="k")
    item.mark_rate_limited(60.0)
    item.mark_success()
    assert item.status == KeyStatus.COOLDOWN
    assert item.failure_count == 1

    banned = KeyItem(key="b")
    banned.mark_banned("invalid")
    banned.mark_success()
    assert banned.status == KeyStatus.BANNED

    active = KeyItem(key="a")
    active.failure_count = 2
    active.status_message = "old"
    active.mark_success()
    assert active.status == KeyStatus.ACTIVE
    assert active.failure_count == 0
    assert active.status_message == ""


def test_url_with_rpm_in_hostname_does_not_trigger_rate_limit() -> None:
    """URL с 'rpm' в hostname не превращает HTTP 400 в RateLimitError."""
    httpx = pytest.importorskip("httpx")
    req = httpx.Request("POST", "https://llm-rpm.example.com/v1/chat/completions")
    resp = httpx.Response(400, text='{"error":{"message":"Invalid image format"}}', request=req)
    with pytest.raises(httpx.HTTPStatusError) as err_info:
        resp.raise_for_status()

    with pytest.raises(CHLLMError) as exc_info:
        handle_openai_api_error(err_info.value)
    assert not isinstance(exc_info.value, RateLimitError)


def test_mark_rate_limited_does_not_downgrade_or_shorten() -> None:
    """Поздний 429 не понижает BANNED/EXHAUSTED и не сокращает длинную паузу."""
    banned = KeyItem(key="b")
    banned.mark_banned("invalid")
    banned.mark_rate_limited(60.0)
    assert banned.status == KeyStatus.BANNED

    exhausted = KeyItem(key="e")
    exhausted.mark_exhausted(3600.0)
    exhausted.mark_rate_limited(60.0)
    assert exhausted.status == KeyStatus.EXHAUSTED

    limited = KeyItem(key="l")
    limited.mark_rate_limited(600.0)
    long_until = limited.cooldown_until
    limited.mark_rate_limited(10.0)
    assert limited.status == KeyStatus.COOLDOWN
    assert limited.cooldown_until == long_until

    limited.mark_rate_limited(1200.0)
    assert limited.cooldown_until > long_until


def test_mark_exhausted_does_not_downgrade_banned() -> None:
    """Позднее исчерпание квоты не снимает BANNED."""
    banned = KeyItem(key="b")
    banned.mark_banned("invalid")
    banned.mark_exhausted(3600.0)
    assert banned.status == KeyStatus.BANNED


def test_mark_exhausted_does_not_shorten_longer_cooldown() -> None:
    """Короткая пауза исчерпания квоты не сокращает установленный длинный COOLDOWN."""
    item = KeyItem(key="l")
    item.mark_rate_limited(600.0, message="rate limit")
    long_until = item.cooldown_until

    item.mark_exhausted(10.0, message="quota")

    assert item.status == KeyStatus.COOLDOWN
    assert item.cooldown_until == long_until
    assert item.status_message == "rate limit"


def test_mark_rate_limited_updates_message_when_extending_exhausted() -> None:
    """Продление паузы EXHAUSTED более длинным RateLimit обновляет статусное сообщение."""
    item = KeyItem(key="e")
    item.mark_exhausted(10.0, message="quota")
    item.mark_rate_limited(3600.0, message="rate limit")

    assert item.status == KeyStatus.EXHAUSTED
    assert item.status_message == "rate limit"


@pytest.mark.asyncio
async def test_pool_routes_camelcase_native_image_to_vision_provider() -> None:
    """Пул распознаёт camelCase inlineData/mimeType и направляет запрос vision-провайдеру."""
    text_only = _PoolStubProvider("textonly", supports_vision=False)
    vision = _PoolStubProvider("vision", supports_vision=True)
    pool = KeyPoolProvider.from_providers([text_only, vision], strategy=RotationStrategy.ROUND_ROBIN)
    content = {
        "role": "user",
        "parts": [{"inlineData": {"mimeType": "image/png", "data": b"\x89PNG\r\n\x1a\nfake"}}],
    }

    result = await pool.execute(content)

    assert text_only.received == []
    assert vision.received == [content]
    assert isinstance(result, str)
    assert result.startswith("vision:")


@pytest.mark.asyncio
async def test_pool_and_orchestrator_find_instance_packer() -> None:
    """Упаковщик, заданный на экземпляре, используется пулом и оркестратором."""
    received: list[object] = []

    class _InstancePacker:
        def __init__(self) -> None:
            self.pack_multimodal_prompt = lambda prompt, images: {
                "prompt": prompt,
                "images": list(images),
            }

        def pack_single_prompt(self, prompt: str) -> str:
            return prompt

        async def execute(self, data: object) -> str:
            received.append(data)
            return "ok"

    provider = _InstancePacker()
    pool = KeyPoolProvider.from_providers([provider])
    request = pool.pack_multimodal_prompt("Опиши", ["img"])

    assert await pool.execute(request) == "ok"
    assert received[-1] == {"prompt": "Опиши", "images": ["img"]}

    orchestrator = Orchestrator(provider)
    assert await orchestrator.execute_single("Опиши", images=["img"]) == "ok"
    assert received[-1] == {"prompt": "Опиши", "images": ["img"]}


@pytest.mark.asyncio
async def test_execute_structured_snapshot_ignores_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """OSError при чтении изображения не прерывает снимок — исходный элемент передаётся упаковщику."""
    import chllm.orchestrator as orchestrator_module

    def deny_normalize(image: object) -> object:
        raise OSError("permission denied")

    monkeypatch.setattr(orchestrator_module, "normalize_image", deny_normalize)

    class _Product(BaseModel):
        title: str

    provider = _MultimodalStubProvider()

    async def fake_execute(data: object) -> str:
        provider.received.append(data)
        return '{"items": [{"title": "A"}]}'

    provider.execute = fake_execute  # type: ignore[method-assign]
    orchestrator = Orchestrator(provider)

    result = await orchestrator.execute_structured("Опиши", _Product, images=["missing.png"])

    assert [item.title for item in result] == ["A"]
    assert provider.received[0] == {"prompt": "Опиши", "images": ["missing.png"]}


def test_too_many_requests_in_exception_text_without_status_maps_to_rate_limit() -> None:
    """Фраза Too Many Requests в тексте без HTTP-статуса классифицируется как RateLimitError."""

    class _ClientError(Exception):
        pass

    with pytest.raises(RateLimitError):
        handle_openai_api_error(_ClientError("Too Many Requests"))


def test_custom_timeout_like_name_is_not_treated_as_timeout() -> None:
    """Пользовательское исключение со словом Timeout в имени не считается таймаутом запроса."""

    class BusinessTimeoutError(Exception):
        pass

    with pytest.raises(CHLLMError) as exc_info:
        handle_openai_api_error(BusinessTimeoutError("business rule"))

    assert not isinstance(exc_info.value, ProxyConnectionError)


def test_gemini_helpers_handle_system_role_case_insensitive() -> None:
    """System в любом регистре выносится в system_instruction, а прямой вызов build с system падает."""
    pytest.importorskip("google.genai.types")
    system, dialog = split_gemini_system_instruction(
        [{"role": "System", "content": "инструкция"}, {"role": "User", "content": "вопрос"}]
    )

    assert system == "инструкция"
    assert len(dialog) == 1

    with pytest.raises(InvalidRequestError):
        build_gemini_contents_from_messages([{"role": "SYSTEM", "content": "инструкция"}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RateLimitError("429", retry_delay=60.0),
        QuotaExceededError("quota"),
        AuthenticationError("auth"),
        ProxyConnectionError("proxy"),
    ],
    ids=["rate_limit", "quota", "auth", "proxy"],
)
async def test_pool_logs_do_not_expose_api_key_prefix(error: Exception) -> None:
    """Логи пула содержат безопасный идентификатор ключа, а не фрагмент API-ключа."""
    secret = "sk-live-super-secret-0123456789"
    provider = _PoolStubProvider("p")
    provider.execute = AsyncMock(side_effect=error)  # type: ignore[method-assign]
    logger = MagicMock()
    pool = KeyPoolProvider(keys=[secret], provider_factory=lambda key: provider, logger=logger)

    with pytest.raises(type(error)):
        await pool.execute("ping")

    logged = " ".join(str(call) for call in logger.method_calls)
    assert secret[:6] not in logged
    assert "sk-live" not in logged
    assert "key-" in logged


@pytest.mark.asyncio
async def test_pool_cooldown_recovery_log_does_not_expose_api_key_prefix() -> None:
    """Лог восстановления ключа после кулдауна не раскрывает префикс API-ключа."""
    secret = "sk-live-super-secret-0123456789"
    provider = _PoolStubProvider("p")
    logger = MagicMock()
    pool = KeyPoolProvider(keys=[secret], provider_factory=lambda key: provider, logger=logger)
    item = pool._keys[0]
    item.status = KeyStatus.COOLDOWN
    item.cooldown_until = time.time() - 1.0

    await pool.acquire_key()

    logged = " ".join(str(call) for call in logger.method_calls)
    assert secret[:6] not in logged
    assert "key-" in logged


@pytest.mark.asyncio
async def test_pool_missing_factory_error_masks_api_key_prefix() -> None:
    """Ошибка отсутствия provider_factory не содержит префикс API-ключа."""
    secret = "sk-live-super-secret-0123456789"
    pool = KeyPoolProvider(keys=[secret])

    with pytest.raises(ValueError) as exc_info:
        await pool.acquire_key()

    assert secret[:6] not in str(exc_info.value)
    assert "key-" in str(exc_info.value)
