"""Tests for the `subscription-proxy` backend (Hermes-style OAuth proxy)."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from graphify import llm


def test_subscription_proxy_api_key_placeholder(monkeypatch):
    monkeypatch.delenv("GRAPHIFY_SUBSCRIPTION_PROXY_KEY", raising=False)
    assert llm._get_backend_api_key("subscription-proxy") == "subscription-proxy"


def test_subscription_proxy_uses_configured_url(monkeypatch):
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_URL", "http://127.0.0.1:7777/v1")
    assert llm._subscription_proxy_base_url() == "http://127.0.0.1:7777/v1"


def test_extract_files_direct_routes_through_openai_compat(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_URL", "http://127.0.0.1:8645/v1")
    f = tmp_path / "foo.md"
    f.write_text("# Foo\n\nContent.\n")
    fake = {"nodes": [], "edges": [], "hyperedges": [], "input_tokens": 1, "output_tokens": 2}
    with patch("graphify.llm._call_openai_compat", return_value=fake) as call:
        llm.extract_files_direct(files=[f], backend="subscription-proxy", root=tmp_path)
    assert call.call_args[0][0] == "http://127.0.0.1:8645/v1"
    assert call.call_args[0][1] == "subscription-proxy"


def test_detect_backend_prefers_subscription_proxy(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "MOONSHOT_API_KEY",
                "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                "AWS_PROFILE", "AWS_REGION", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_URL", "http://127.0.0.1:8645/v1")
    assert llm.detect_backend() == "subscription-proxy"


def test_backend_registered_with_zero_cost():
    assert "subscription-proxy" in llm.BACKENDS
    assert llm.estimate_cost("subscription-proxy", 1_000_000, 1_000_000) == 0.0
