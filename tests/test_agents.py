from __future__ import annotations

import json
from typing import Any

import httpx
from conftest import make_async_client, make_sync_client
from mock_server import MockServer

from ninetwos import Agent, AgentExecution, AgentList

DEVICE_TOKEN = "ntwd_11111111-1111-4111-8111-111111111111_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQ"
AGENT = {
    "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    "slug": "security-review",
    "name": "Security Review",
    "description": "Review authorized code.",
    "lifecycle": "active",
    "version": 2,
    "config": {
        "schema": "ninetwos.agent/v1",
        "identity": {"slug": "security-review", "name": "Security Review", "description": ""},
        "instructions": {"system": "Inspect.", "objective": "", "skills": [], "promptTemplates": [], "output": ""},
        "model": {"provider": "ninetwos", "modelId": "zuv-1"},
        "tools": {"native": ["read"], "custom": [], "mcp": [], "extensions": [], "codeMode": False, "integrations": []},
        "execution": {
            "location": "local",
            "repositoryScope": [],
            "permissions": {"read": True, "write": False, "shell": False, "network": False, "externalWrite": False},
            "toolApproval": "allow-authorized",
            "toolExecution": "parallel",
            "limits": {},
            "persistence": "session",
        },
        "triggers": {"manual": True, "events": []},
        "artifacts": [],
        "completion": {"criteria": []},
        "recovery": {"mode": "session", "maxAttempts": 1},
    },
    "createdBy": "user",
    "createdAt": "2026-01-01T00:00:00Z",
    "updatedAt": "2026-01-01T00:00:00Z",
    "archivedAt": None,
}
EXECUTION = {
    "id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
    "agentId": AGENT["id"],
    "agentVersion": 2,
    "libraryId": None,
    "config": AGENT["config"],
    "input": "Review this scope",
    "status": "queued",
    "executionLocation": "local",
    "workerRef": None,
    "modelProvider": "ninetwos",
    "modelId": "zuv-1",
    "output": "",
    "error": None,
    "events": [],
    "artifacts": [],
    "usage": {},
    "costUsd": None,
    "requestedBy": "user",
    "missionId": None,
    "monitorId": None,
    "cancelRequestedAt": None,
    "createdAt": "2026-01-01T00:00:00Z",
    "updatedAt": "2026-01-01T00:00:00Z",
    "startedAt": None,
    "completedAt": None,
}


def test_shared_agents_and_executions_sync() -> None:
    calls: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, dict(request.headers), body))
        if request.method == "GET" and request.url.path == "/api/account/agents":
            return httpx.Response(200, json={"agents": [AGENT], "executions": [EXECUTION], "library": []})
        if request.method == "POST" and request.url.path == "/api/account/agents/executions":
            return httpx.Response(201, json={"execution": EXECUTION})
        if request.method == "POST" and request.url.path == "/api/account/agents":
            return httpx.Response(201, json={"agent": AGENT})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "unexpected"}})

    client = make_sync_client(
        MockServer(),
        api_key=DEVICE_TOKEN,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        listed = client.agents.list()
        assert isinstance(listed, AgentList)
        assert isinstance(listed.agents[0], Agent)
        assert listed.agents[0].version == 2
        created = client.agents.create(AGENT["config"])
        assert created.slug == "security-review"
        execution = client.agents.execute(
            agent_id=AGENT["id"],
            input="Review this scope",
            model_id="zuv-1",
            reasoning_effort="high",
            idempotency_key="agent-key",
        )
        assert isinstance(execution, AgentExecution)
        assert execution.status == "queued"
    finally:
        client.close()

    assert [call[:2] for call in calls] == [
        ("GET", "/api/account/agents"),
        ("POST", "/api/account/agents"),
        ("POST", "/api/account/agents/executions"),
    ]
    assert calls[0][2]["authorization"] == f"Bearer {DEVICE_TOKEN}"
    assert calls[2][2]["idempotency-key"] == "agent-key"
    assert calls[2][3]["model"] == {
        "provider": "ninetwos",
        "modelId": "zuv-1",
        "reasoningEffort": "high",
    }


async def test_shared_agents_async() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"agents": [AGENT], "executions": [], "library": []})

    client = make_async_client(
        MockServer(),
        api_key=DEVICE_TOKEN,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        result = await client.agents.list()
        assert result.agents[0].id == AGENT["id"]
    finally:
        await client.aclose()