"""Subscription and OAuth credential discovery for headless graphify extract.

Inspired by Hermes Agent's provider model: use the agent's existing login
(Claude Code, Codex, Hermes proxy) instead of requiring a separate API key.

Supported paths (checked in priority order by ``detect_subscription_backend``):
- ``subscription-proxy`` — local OpenAI-compatible proxy (e.g. ``hermes proxy start``)
- ``claude-cli`` — Claude Code CLI (``claude -p``)
- ``codex-cli`` — OpenAI Codex CLI (``codex exec``)
"""
from __future__ import annotations

import os
import shutil
import urllib.error
import urllib.request
from typing import Literal

SubscriptionBackend = Literal["subscription-proxy", "claude-cli", "codex-cli"]

DEFAULT_SUBSCRIPTION_PROXY_URL = "http://127.0.0.1:8645/v1"
SUBSCRIPTION_PROXY_URL_ENV_VARS = (
    "GRAPHIFY_SUBSCRIPTION_PROXY_URL",
    "HERMES_PROXY_URL",
)
SUBSCRIPTION_PROXY_KEY_ENV = "GRAPHIFY_SUBSCRIPTION_PROXY_KEY"
SUBSCRIPTION_PROXY_MODEL_ENV = "GRAPHIFY_SUBSCRIPTION_PROXY_MODEL"
SUBSCRIPTION_PROXY_CHECK_ENV = "GRAPHIFY_SUBSCRIPTION_PROXY_CHECK"

SUBSCRIPTION_BACKENDS: frozenset[str] = frozenset({
    "subscription-proxy",
    "claude-cli",
    "codex-cli",
})


def cli_available(name: str) -> bool:
    """Return True when *name* is on ``$PATH`` (e.g. ``claude``, ``codex``)."""
    return shutil.which(name) is not None


def subscription_proxy_url() -> str:
    """Resolve the subscription proxy base URL from env, else Hermes default."""
    for env_var in SUBSCRIPTION_PROXY_URL_ENV_VARS:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return raw.rstrip("/")
    return DEFAULT_SUBSCRIPTION_PROXY_URL


def subscription_proxy_api_key() -> str:
    """Placeholder key — proxies attach real OAuth credentials upstream."""
    return os.environ.get(SUBSCRIPTION_PROXY_KEY_ENV, "").strip() or "subscription-proxy"


def subscription_proxy_configured() -> bool:
    """True when the user explicitly pointed graphify at a subscription proxy."""
    return any(os.environ.get(v, "").strip() for v in SUBSCRIPTION_PROXY_URL_ENV_VARS)


def _proxy_reachable(base_url: str, *, timeout: float = 1.5) -> bool:
    """Best-effort probe of ``/v1/models`` on the proxy."""
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": "Bearer probe"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError as exc:
        # Proxy is up even when auth/upstream fails — any HTTP response counts.
        return exc.code < 500
    except Exception:
        return False


def subscription_proxy_available(*, probe: bool | None = None) -> bool:
    """True when a subscription proxy should be considered usable."""
    if subscription_proxy_configured():
        return True
    if probe is None:
        raw = os.environ.get(SUBSCRIPTION_PROXY_CHECK_ENV, "").strip().lower()
        probe = raw in {"1", "true", "yes", "on"}
    if not probe:
        return False
    return _proxy_reachable(subscription_proxy_url())


def subscription_backend_available(backend: str) -> bool:
    """Return whether *backend* can run without a pay-as-you-go API key."""
    if backend == "subscription-proxy":
        return subscription_proxy_available()
    if backend == "claude-cli":
        return cli_available("claude")
    if backend == "codex-cli":
        return cli_available("codex")
    return False


def detect_subscription_backend() -> SubscriptionBackend | None:
    """Return the first subscription/OAuth backend that looks usable."""
    if subscription_proxy_available():
        return "subscription-proxy"
    if cli_available("claude"):
        return "claude-cli"
    if cli_available("codex"):
        return "codex-cli"
    return None


def format_subscription_hint() -> str:
    """User-facing hint when no API key or subscription auth is found."""
    lines = [
        "No LLM API key or subscription auth found.",
        "",
        "API keys: GEMINI_API_KEY/GOOGLE_API_KEY, MOONSHOT_API_KEY, ANTHROPIC_API_KEY,",
        "OPENAI_API_KEY, DEEPSEEK_API_KEY, or pass --backend explicitly.",
        "",
        "Subscription / OAuth (no separate API key):",
        "  graphify extract . --backend claude-cli     # Claude Code subscription",
        "  graphify extract . --backend codex-cli        # OpenAI Codex subscription",
        "  hermes proxy start && graphify extract . --backend subscription-proxy",
        "",
        "Or set GRAPHIFY_SUBSCRIPTION_PROXY_URL=http://127.0.0.1:8645/v1 when using",
        "Hermes Agent's subscription proxy (hermes proxy start).",
    ]
    return "\n".join(lines)
