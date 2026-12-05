"""Offline interoperability checks against the OpenAI Python client.

These tests exercise the *wire shape* of the provisional API only. They do
not make the NineTwo's SDK a drop-in replacement for the OpenAI SDK, and they do
not establish full OpenAI parity (tools, responses API, structured outputs,
logprobs, etc. are out of scope).
"""

from __future__ import annotations

import httpx
import pytest
from mock_server import MockServer

openai = pytest.importorskip("openai")


def make_openai_client(server: MockServer, **kwargs):
    http_client = httpx.Client(transport=httpx.MockTransport(server.sync_handler))
    return openai.OpenAI(
        api_key="ntw_test_key",
        base_url="https://mock.ninetwos.test/v1",
        http_client=http_client,
        max_retries=0,
        **kwargs,
    )


def test_openai_client_parses_non_streaming_response(server: MockServer):
    client = make_openai_client(server)
    result = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
    )
    assert result.choices[0].message.content == "Hello"
    assert result.usage is not None
    assert result.usage.total_tokens == 5


def test_openai_client_parses_sse_stream(server: MockServer):
    server.stream_text_parts = ["Hel", "lo"]
    client = make_openai_client(server)
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)
    text = "".join(
        chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices
    )
    assert text == "Hello"