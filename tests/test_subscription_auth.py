"""Tests for subscription/OAuth backend discovery."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from graphify import subscription_auth as sa


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        *sa.SUBSCRIPTION_PROXY_URL_ENV_VARS,
        sa.SUBSCRIPTION_PROXY_KEY_ENV,
        sa.SUBSCRIPTION_PROXY_MODEL_ENV,
        sa.SUBSCRIPTION_PROXY_CHECK_ENV,
    ):
        monkeypatch.delenv(var, raising=False)


def test_subscription_proxy_url_defaults_to_hermes_port():
    assert sa.subscription_proxy_url() == "http://127.0.0.1:8645/v1"


def test_subscription_proxy_url_honours_graphify_env(monkeypatch):
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_URL", "http://127.0.0.1:9999/v1/")
    assert sa.subscription_proxy_url() == "http://127.0.0.1:9999/v1"


def test_subscription_proxy_configured_when_env_set(monkeypatch):
    assert sa.subscription_proxy_configured() is False
    monkeypatch.setenv("HERMES_PROXY_URL", "http://127.0.0.1:8645/v1")
    assert sa.subscription_proxy_configured() is True
    assert sa.subscription_proxy_available() is True


def test_subscription_proxy_probe_when_check_enabled(monkeypatch):
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_CHECK", "1")
    with patch.object(sa, "_proxy_reachable", return_value=True):
        assert sa.subscription_proxy_available() is True
    with patch.object(sa, "_proxy_reachable", return_value=False):
        assert sa.subscription_proxy_available() is False


def test_detect_subscription_backend_prefers_proxy(monkeypatch):
    monkeypatch.setenv("GRAPHIFY_SUBSCRIPTION_PROXY_URL", "http://127.0.0.1:8645/v1")
    with patch.object(sa, "cli_available", return_value=True):
        assert sa.detect_subscription_backend() == "subscription-proxy"


def test_detect_subscription_backend_falls_back_to_claude(monkeypatch):
    with patch.object(sa, "cli_available", side_effect=lambda name: name == "claude"):
        assert sa.detect_subscription_backend() == "claude-cli"


def test_detect_subscription_backend_falls_back_to_codex(monkeypatch):
    with patch.object(sa, "cli_available", side_effect=lambda name: name == "codex"):
        assert sa.detect_subscription_backend() == "codex-cli"


def test_detect_subscription_backend_none_when_unavailable(monkeypatch):
    with patch.object(sa, "cli_available", return_value=False):
        assert sa.detect_subscription_backend() is None


def test_format_subscription_hint_mentions_hermes_proxy():
    hint = sa.format_subscription_hint()
    assert "hermes proxy start" in hint
    assert "codex-cli" in hint
    assert "claude-cli" in hint
