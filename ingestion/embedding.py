"""Text embedding client backed by LiteLLM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import litellm


class EmbeddingClient:
    """Create vectors for text batches using a configurable LiteLLM model."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.model = str(config.get("model", "ollama/nomic-embed-text"))
        self.api_base = config.get("api_base")
        self.timeout = int(config.get("timeout", 120))
        self.batch_size = int(config.get("batch_size", 32))
        if self.timeout <= 0:
            raise ValueError("embedding.timeout must be greater than zero")
        if self.batch_size <= 0:
            raise ValueError("embedding.batch_size must be greater than zero")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding per input text, preserving input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            call_kwargs: dict[str, Any] = {
                "model": self.model,
                "input": batch,
                "timeout": self.timeout,
            }
            if self.api_base:
                call_kwargs["api_base"] = self.api_base

            response = litellm.embedding(**call_kwargs)
            data = response.get("data") if isinstance(response, dict) else response.data
            if data is None or len(data) != len(batch):
                raise ValueError(
                    f"Embedding model returned {0 if data is None else len(data)} vectors "
                    f"for {len(batch)} input texts"
                )

            items = list(data)
            indices = [
                item.get("index") if isinstance(item, dict) else getattr(item, "index", None)
                for item in items
            ]
            if all(index is not None for index in indices):
                items = [item for _, item in sorted(zip(indices, items), key=lambda pair: pair[0])]

            for item in items:
                vector = (
                    item.get("embedding")
                    if isinstance(item, dict)
                    else getattr(item, "embedding", None)
                )
                if vector is None:
                    raise ValueError("Embedding model response is missing an embedding vector")
                vectors.append([float(value) for value in vector])

        return vectors
