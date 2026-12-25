"""Тесты команд агентов chllm.teams на фейковом модуле smolagents."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

import chllm.teams as teams_module
from chllm.teams import AgentSpec, AgentTeam, build_specialist, create_researcher_developer_verifier_team


class _FakeAgent:
    """Фейковый агент smolagents для проверки фабрик команд."""

    kind: str = "base"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.prompt_templates: dict[str, Any] = {}
        self.name: str | None = None
        self.description: str | None = None
        self.runs: list[tuple[str, dict[str, Any]]] = []

    def run(self, task: str, **kwargs: Any) -> str:
        self.runs.append((task, kwargs))
        return f"done:{task}"


@pytest.fixture
def fake_smolagents(monkeypatch: pytest.MonkeyPatch) -> list[_FakeAgent]:
    """Подменяет модуль smolagents фейковыми CodeAgent/ToolCallingAgent."""
    created: list[_FakeAgent] = []
    fake_module = types.ModuleType("smolagents")

    class CodeAgent(_FakeAgent):
        kind = "code"

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            created.append(self)

    class ToolCallingAgent(_FakeAgent):
        kind = "tool_calling"

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            created.append(self)

    fake_module.CodeAgent = CodeAgent  # type: ignore[attr-defined]
    fake_module.ToolCallingAgent = ToolCallingAgent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smolagents", fake_module)
    return created


def test_teams_logger_uses_chllm_namespace() -> None:
    assert getattr(teams_module.logger, "name", None) == "chllm.teams"


def test_build_specialist_sets_metadata_and_prompt(fake_smolagents: list[_FakeAgent]) -> None:
    spec = AgentSpec(
        name="researcher",
        description="Исследует задачу",
        tools=[],
        system_prompt="Ты исследователь",
        max_steps=5,
        kind="tool_calling",
    )
    agent = build_specialist(spec, model=object())

    assert agent.kind == "tool_calling"
    assert agent.name == "researcher"
    assert agent.description == "Исследует задачу"
    assert agent.prompt_templates["system_prompt"] == "Ты исследователь"
    assert agent.kwargs["max_steps"] == 5
    assert fake_smolagents == [agent]


def test_build_specialist_uses_custom_factory(fake_smolagents: list[_FakeAgent]) -> None:
    spec = AgentSpec(name="custom", description="Особый агент")
    factory_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakeAgent:
        factory_calls.append(kwargs)
        return _FakeAgent(**kwargs)

    agent = build_specialist(spec, model="model", agent_factory=factory)
    assert factory_calls and factory_calls[0]["model"] == "model"
    assert agent.name == "custom"
    assert fake_smolagents == []


def test_agent_team_builds_coordinator_and_runs(fake_smolagents: list[_FakeAgent]) -> None:
    specs = [
        AgentSpec(name="researcher", description="Исследователь"),
        AgentSpec(name="developer", description="Разработчик", kind="tool_calling"),
    ]
    team = AgentTeam(coordinator_model="model", specialists=specs, coordinator_max_steps=7)

    assert team.coordinator.name == "coordinator"
    assert team.coordinator.kwargs["max_steps"] == 7
    assert len(team.coordinator.kwargs["managed_agents"]) == 2
    assert [agent.name for agent in team.specialists] == ["researcher", "developer"]

    assert team.run("сделай задачу") == "done:сделай задачу"


@pytest.mark.asyncio
async def test_agent_team_arun(fake_smolagents: list[_FakeAgent]) -> None:
    team = AgentTeam(
        coordinator_model="model",
        specialists=[AgentSpec(name="dev", description="Разработчик")],
        coordinator_kind="tool_calling",
    )
    assert team.coordinator.kind == "tool_calling"
    assert await team.arun("асинхронная задача") == "done:асинхронная задача"


def test_create_researcher_developer_verifier_team(fake_smolagents: list[_FakeAgent]) -> None:
    team = create_researcher_developer_verifier_team("model", coordinator_tools=[])
    assert [agent.name for agent in team.specialists] == ["researcher", "developer", "verifier"]
    assert team.coordinator.name == "coordinator"
