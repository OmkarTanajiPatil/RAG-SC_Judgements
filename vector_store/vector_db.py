"""Qdrant connection helpers.

The default configuration targets the local Qdrant instance from
``docker-compose.yml``. Set ``QDRANT_URL`` (and optionally
``QDRANT_API_KEY`` and ``QDRANT_TIMEOUT``) when connecting to another
instance.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid5

# Ensure project root is in sys.path when running file directly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from core.logger import get_logger
from core.utils import read_yaml_config
from ingestion.models import DocumentChunk


__all__ = [
    "QdrantSettings",
    "QdrantVectorStore",
    "clear_qdrant_collection",
    "connect_to_qdrant",
    "create_qdrant_client",
    "ensure_collection",
]

logger = get_logger(__name__)

CONFIG_FILE = os.getenv("CONFIG_FILE", "db_urls.yaml")
CONFIG = read_yaml_config(CONFIG_FILE) or {}

raw_url = (
    CONFIG.get("qdrant_url1")
    or (CONFIG.get("qdrant", {}).get("url") if isinstance(CONFIG.get("qdrant"), dict) else None)
    or CONFIG.get("url")
    or "http://127.0.0.1:6333"
)
if not str(raw_url).startswith(("http://", "https://")):
    DEFAULT_QDRANT_URL = f"http://{raw_url}"
else:
    DEFAULT_QDRANT_URL = str(raw_url)

QDRANT_URL = os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL)


@dataclass(frozen=True, slots=True)
class QdrantSettings:
    """Connection settings for a Qdrant server."""

    url: str = field(default_factory=lambda: QDRANT_URL)
    api_key: str | None = None
    timeout: float = 10.0
    collection_name: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "sc_judgements"))
    vector_size: int = 768
    distance: str = "Cosine"

    @classmethod
    def from_environment(cls) -> QdrantSettings:
        """Build settings from environment variables.

        ``QDRANT_URL`` takes precedence over ``QDRANT_HOST`` and
        ``QDRANT_PORT``. The latter two are provided for deployments that
        configure the server as separate host/port values.
        """

        url = os.getenv("QDRANT_URL")
        if not url:
            host = os.getenv("QDRANT_HOST", "127.0.0.1")
            port = os.getenv("QDRANT_PORT", "6333")
            url = f"http://{host}:{port}"

        api_key = os.getenv("QDRANT_API_KEY") or None
        timeout_value = os.getenv("QDRANT_TIMEOUT", "10")
        try:
            timeout = float(timeout_value)
        except ValueError as error:
            raise ValueError("QDRANT_TIMEOUT must be a number of seconds") from error

        if timeout <= 0:
            raise ValueError("QDRANT_TIMEOUT must be greater than zero")

        vector_size = int(os.getenv("QDRANT_VECTOR_SIZE", "768"))
        if vector_size <= 0:
            raise ValueError("QDRANT_VECTOR_SIZE must be greater than zero")

        return cls(
            url=url,
            api_key=api_key,
            timeout=timeout,
            collection_name=os.getenv("QDRANT_COLLECTION", "sc_judgements"),
            vector_size=vector_size,
            distance=os.getenv("QDRANT_DISTANCE", "Cosine"),
        )


def create_qdrant_client(
    settings: QdrantSettings | None = None,
) -> QdrantClient:
    """Create a Qdrant client without making a network request."""

    resolved_settings = settings or QdrantSettings.from_environment()
    client_kwargs: dict[str, str | float] = {
        "url": resolved_settings.url,
        "timeout": resolved_settings.timeout,
    }
    if resolved_settings.api_key:
        client_kwargs["api_key"] = resolved_settings.api_key

    return QdrantClient(**client_kwargs)


def connect_to_qdrant(
    settings: QdrantSettings | None = None,
) -> QdrantClient:
    """Legacy helper that returns a Qdrant client, optionally ensuring the collection exists.

    This wrapper maintains backward compatibility with code that expects a
    ``connect_to_qdrant`` function. It simply creates a client via
    :func:`create_qdrant_client`. If you need the collection to be created as
    well, call :func:`ensure_collection` separately.
    """
    client = create_qdrant_client(settings)
    return client


def _resolve_distance(distance: str) -> Distance:
    try:
        return Distance[distance.strip().upper()]
    except KeyError as error:
        allowed = ", ".join(member.name.title() for member in Distance)
        raise ValueError(f"Unsupported Qdrant distance {distance!r}; expected one of: {allowed}") from error


def ensure_collection(settings: QdrantSettings | None = None) -> QdrantClient:
    """Create the Qdrant collection if it does not exist.
    Uses the collection_name from QdrantSettings (default 'sc_judgements').
    """
    resolved = settings or QdrantSettings.from_environment()
    client = create_qdrant_client(resolved)
    coll_name = resolved.collection_name
    existing = {c.name for c in client.get_collections().collections}
    if coll_name not in existing:
        client.create_collection(
            collection_name=coll_name,
            vectors_config=VectorParams(
                size=resolved.vector_size,
                distance=_resolve_distance(resolved.distance),
            ),
        )
        logger.info("Created Qdrant collection '%s'", coll_name)
    else:
        logger.info("Qdrant collection '%s' already exists", coll_name)
    return client


class QdrantVectorStore:
    """Store chunk vectors and payloads in a configured Qdrant collection."""

    def __init__(self, settings: QdrantSettings | None = None) -> None:
        self.settings = settings or QdrantSettings.from_environment()
        if self.settings.vector_size <= 0:
            raise ValueError("Qdrant vector_size must be greater than zero")
        self.client = ensure_collection(self.settings)

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> int:
        """Upsert chunks with their embeddings, returning the number stored."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Received {len(chunks)} chunks but {len(vectors)} embedding vectors"
            )
        if not chunks:
            return 0

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.settings.vector_size:
                raise ValueError(
                    f"Embedding dimension {len(vector)} does not match configured Qdrant "
                    f"vector_size {self.settings.vector_size}"
                )
            payload = dict(chunk.metadata)
            payload.update(
                {
                    "document_id": str(chunk.document_id),
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "document_type": chunk.document_type,
                }
            )
            points.append(
                PointStruct(
                    id=str(uuid5(chunk.document_id, f"chunk-{chunk.chunk_index}")),
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.settings.collection_name,
            points=points,
            wait=True,
        )
        logger.info(
            "Upserted %d chunk(s) into Qdrant collection '%s'",
            len(points),
            self.settings.collection_name,
        )
        return len(points)


def clear_qdrant_collection(
    collection_name: str = "sc_judgements",
    settings: QdrantSettings | None = None,
) -> bool:
    """Delete a collection in Qdrant if it exists, wiping all vectors."""
    resolved_settings = settings or QdrantSettings.from_environment()
    client = create_qdrant_client(resolved_settings)
    collections = [c.name for c in client.get_collections().collections]
    if collection_name in collections:
        client.delete_collection(collection_name=collection_name)
        logger.info("Deleted Qdrant collection '%s'", collection_name)
        return True
    logger.info("Qdrant collection '%s' did not exist", collection_name)
    return False


if __name__ == "__main__":
    ensure_collection()
