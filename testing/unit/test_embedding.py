"""Unit tests for configured LiteLLM embeddings."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from ingestion.embedding import EmbeddingClient


def test_embedding_client_batches_requests_and_preserves_input_order() -> None:
    responses = [
        SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[2.0]),
                SimpleNamespace(index=0, embedding=[1.0]),
            ]
        ),
        SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0])]),
    ]
    config = {
        "model": "ollama/nomic-embed-text",
        "api_base": "http://localhost:11434",
        "timeout": 30,
        "batch_size": 2,
    }

    with patch("ingestion.embedding.litellm.embedding", side_effect=responses) as embed:
        vectors = EmbeddingClient(config).embed(["first", "second", "third"])

    assert vectors == [[1.0], [2.0], [3.0]]
    assert embed.call_count == 2
    assert embed.call_args_list[0].kwargs == {
        "model": "ollama/nomic-embed-text",
        "input": ["first", "second"],
        "timeout": 30,
        "api_base": "http://localhost:11434",
    }
    assert embed.call_args_list[1].kwargs["input"] == ["third"]


def test_embedding_client_empty_input_does_not_call_provider() -> None:
    with patch("ingestion.embedding.litellm.embedding") as embed:
        assert EmbeddingClient({}).embed([]) == []

    embed.assert_not_called()
