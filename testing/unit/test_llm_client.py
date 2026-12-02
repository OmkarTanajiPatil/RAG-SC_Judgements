"""Unit tests for ingestion.llm_client (LLMClient — single key, retry)."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from ingestion.llm_client import LLMClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_resp(text: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=text))]
    return resp


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def test_init_picks_up_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env_key")
    client = LLMClient(model="groq/openai/gpt-oss-20b")
    assert client._api_key == "gsk_env_key"


def test_init_explicit_key_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env_key")
    client = LLMClient(model="groq/openai/gpt-oss-20b", api_key="gsk_explicit")
    assert client._api_key == "gsk_explicit"


def test_init_local_model_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(
        model="ollama/hf.co/bartowski/google_gemma-3-4b-it-qat-GGUF:Q3_K_M",
        api_base="http://localhost:11434",
    )
    assert client._api_key is None
    assert client.api_base == "http://localhost:11434"


def test_init_max_retries_clamped_to_one() -> None:
    client = LLMClient(max_retries=0)
    assert client.max_retries == 1


# ---------------------------------------------------------------------------
# Successful call
# ---------------------------------------------------------------------------

def test_complete_success_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(model="groq/openai/gpt-oss-20b", api_key="gsk_test", max_retries=3)

    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp('{"ok": 1}')) as mock_comp:
        result = client.complete("some prompt")

    assert result == '{"ok": 1}'
    mock_comp.assert_called_once()
    call_kwargs = mock_comp.call_args[1]
    assert call_kwargs["api_key"] == "gsk_test"
    assert call_kwargs["model"] == "groq/openai/gpt-oss-20b"


def test_complete_success_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(
        model="ollama/gemma3:4b",
        api_base="http://localhost:11434",
        max_retries=1,
    )

    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("ollama response")) as mock_comp:
        result = client.complete("local prompt")

    assert result == "ollama response"
    call_kwargs = mock_comp.call_args[1]
    assert call_kwargs["api_base"] == "http://localhost:11434"
    assert "api_key" not in call_kwargs  # no key for local


def test_complete_strips_whitespace() -> None:
    client = LLMClient(api_key="k", max_retries=1)
    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("  hello  ")):
        assert client.complete("p") == "hello"


# ---------------------------------------------------------------------------
# Provider tracking
# ---------------------------------------------------------------------------

def test_last_provider_used_groq() -> None:
    client = LLMClient(model="groq/openai/gpt-oss-20b", api_key="k", max_retries=1)
    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("x")):
        client.complete("p")
    assert client.last_provider_used == "groq"


def test_last_provider_used_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(model="ollama/llama3:8b", max_retries=1)
    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("x")):
        client.complete("p")
    assert client.last_provider_used == "ollama"


# ---------------------------------------------------------------------------
# Retry behaviour
# ---------------------------------------------------------------------------

def test_complete_retries_on_error_then_succeeds() -> None:
    client = LLMClient(api_key="k", max_retries=3, retry_wait_seconds=0)

    with patch(
        "ingestion.llm_client.litellm.completion",
        side_effect=[RuntimeError("transient 500"), RuntimeError("transient 500"), _mock_resp('{"result": "ok"}')],
    ) as mock_comp:
        result = client.complete("prompt")

    assert result == '{"result": "ok"}'
    assert mock_comp.call_count == 3


def test_complete_retries_exact_max_then_raises() -> None:
    client = LLMClient(api_key="k", max_retries=3, retry_wait_seconds=0)

    with patch(
        "ingestion.llm_client.litellm.completion",
        side_effect=RuntimeError("persistent error"),
    ) as mock_comp:
        with pytest.raises(RuntimeError, match="LLM call failed after 3 attempt"):
            client.complete("prompt")

    assert mock_comp.call_count == 3


def test_complete_raises_immediately_with_max_retries_one() -> None:
    client = LLMClient(api_key="k", max_retries=1, retry_wait_seconds=0)

    with patch(
        "ingestion.llm_client.litellm.completion",
        side_effect=RuntimeError("immediate error"),
    ) as mock_comp:
        with pytest.raises(RuntimeError, match="LLM call failed after 1 attempt"):
            client.complete("p")

    assert mock_comp.call_count == 1


def test_complete_no_sleep_on_last_attempt() -> None:
    """Ensure time.sleep is not called after the final failed attempt."""
    client = LLMClient(api_key="k", max_retries=2, retry_wait_seconds=5.0)

    with patch("ingestion.llm_client.litellm.completion", side_effect=RuntimeError("fail")):
        with patch("ingestion.llm_client.time.sleep") as mock_sleep:
            with pytest.raises(RuntimeError):
                client.complete("p")

    # sleep called only between attempt 1 and 2, not after attempt 2
    assert mock_sleep.call_count == 1
    mock_sleep.assert_called_with(5.0)


# ---------------------------------------------------------------------------
# api_key / api_base forwarding
# ---------------------------------------------------------------------------

def test_api_base_not_sent_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(model="groq/openai/gpt-oss-20b", api_key="k", api_base=None, max_retries=1)

    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("x")) as mock_comp:
        client.complete("p")

    assert "api_base" not in mock_comp.call_args[1]


def test_api_key_not_sent_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(model="ollama/llama3:8b", api_key=None, max_retries=1)

    with patch("ingestion.llm_client.litellm.completion", return_value=_mock_resp("x")) as mock_comp:
        client.complete("p")

    assert "api_key" not in mock_comp.call_args[1]
