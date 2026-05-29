"""Tests for the `codex-cli` subscription backend."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from graphify import llm

_EXTRACTION_JSON = json.dumps({
    "nodes": [
        {"id": "foo_module", "label": "Foo", "file_type": "document", "source_file": "foo.md"},
    ],
    "edges": [],
    "hyperedges": [],
    "input_tokens": 0,
    "output_tokens": 0,
})


@pytest.fixture
def fake_codex(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_response_is_hollow", lambda raw, parsed: False)
    with patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("graphify.llm._run_codex_exec", return_value=_EXTRACTION_JSON) as run:
        yield run


def test_returns_parsed_nodes(fake_codex):
    result = llm._call_codex_cli("dummy", max_tokens=8192)
    assert len(result["nodes"]) == 1
    assert result["model"] == "codex-subscription"


def test_plain_text_helper(fake_codex):
    fake_codex.return_value = "rank these PRs"
    assert llm._call_codex_cli_plain("rank these PRs") == "rank these PRs"


def test_raises_when_cli_missing():
    with patch("shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="Codex CLI not found"):
            llm._run_codex_exec("dummy")


def test_extract_files_direct_dispatches_to_codex_cli(tmp_path, fake_codex):
    f = tmp_path / "foo.md"
    f.write_text("# Foo\n\nSome content.\n")
    result = llm.extract_files_direct(files=[f], backend="codex-cli", root=tmp_path)
    assert fake_codex.called
    assert len(result["nodes"]) == 1


def test_backend_registered_with_zero_cost():
    assert "codex-cli" in llm.BACKENDS
    assert llm.estimate_cost("codex-cli", 1_000_000, 1_000_000) == 0.0


def test_detect_backend_prefers_codex_cli(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "MOONSHOT_API_KEY",
                "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                "AWS_PROFILE", "AWS_REGION", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    with patch("graphify.subscription_auth.cli_available", side_effect=lambda n: n == "codex"):
        assert llm.detect_backend() == "codex-cli"
