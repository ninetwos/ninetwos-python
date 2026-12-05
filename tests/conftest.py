from __future__ import annotations

from typing import Any

import httpx
import pytest
from mock_server import MockServer

from ninetwos import AsyncNinetwos, Ninetwos, RetryPolicy


def make_sync_client(server: MockServer, **overrides: Any) -> Ninetwos:
    transport = httpx.MockTransport(server.sync_handler)
    http_client = httpx.Client(transport=transport)
    kwargs: dict[str, Any] = {
        "api_key": "ntw_test_key",
        "base_url": "https://mock.ninetwos.test",
        "http_client": http_client,
        "retry_policy": RetryPolicy(max_retries=2, base_delay=0.0, max_delay=0.0, jitter=False),
        "recovery_poll_interval": 0.0,
        "recovery_timeout": 1.0,
        "recovery_max_attempts": 4,
    }
    kwargs.update(overrides)
    return Ninetwos(**kwargs)


def make_async_client(server: MockServer, **overrides: Any) -> AsyncNinetwos:
    transport = httpx.MockTransport(server.async_handler)
    http_client = httpx.AsyncClient(transport=transport)
    kwargs: dict[str, Any] = {
        "api_key": "ntw_test_key",
        "base_url": "https://mock.ninetwos.test",
        "http_client": http_client,
        "retry_policy": RetryPolicy(max_retries=2, base_delay=0.0, max_delay=0.0, jitter=False),
        "recovery_poll_interval": 0.0,
        "recovery_timeout": 1.0,
        "recovery_max_attempts": 4,
    }
    kwargs.update(overrides)
    return AsyncNinetwos(**kwargs)


@pytest.fixture
def server() -> MockServer:
    return MockServer()


@pytest.fixture
def client(server: MockServer) -> Ninetwos:
    return make_sync_client(server)


@pytest.fixture
def async_client(server: MockServer) -> AsyncNinetwos:
    return make_async_client(server)