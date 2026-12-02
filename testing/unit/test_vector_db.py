"""Unit tests for vector_store.vector_db."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4, uuid5

import pytest

from ingestion.models import DocumentChunk
from vector_store.vector_db import (
    QdrantSettings,
    QdrantVectorStore,
    clear_qdrant_collection,
    connect_to_qdrant,
    create_qdrant_client,
)


def test_qdrant_settings_from_environment_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_HOST", raising=False)
    monkeypatch.delenv("QDRANT_PORT", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("QDRANT_TIMEOUT", raising=False)

    settings = QdrantSettings.from_environment()
    assert settings.url == "http://127.0.0.1:6333"
    assert settings.api_key is None
    assert settings.timeout == 10.0


def test_qdrant_settings_url_precedence_and_host_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_HOST", "10.0.0.5")
    monkeypatch.setenv("QDRANT_PORT", "7000")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert QdrantSettings.from_environment().url == "http://10.0.0.5:7000"

    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example.com")
    monkeypatch.setenv("QDRANT_API_KEY", "secret")
    settings = QdrantSettings.from_environment()
    assert settings.url == "https://qdrant.example.com"
    assert settings.api_key == "secret"


@pytest.mark.parametrize("bad_timeout", ["abc", "0", "-5"])
def test_qdrant_settings_invalid_timeout_raises(
    monkeypatch: pytest.MonkeyPatch, bad_timeout: str
) -> None:
    monkeypatch.setenv("QDRANT_TIMEOUT", bad_timeout)
    with pytest.raises(ValueError):
        QdrantSettings.from_environment()


def test_create_and_connect_to_qdrant_success() -> None:
    settings = QdrantSettings(url="http://127.0.0.1:6333", api_key="key123", timeout=5.0)
    mock_client = MagicMock()

    with patch("vector_store.vector_db.QdrantClient", return_value=mock_client) as client_cls:
        created = create_qdrant_client(settings)
        assert created is mock_client
        client_cls.assert_called_once_with(
            url="http://127.0.0.1:6333", timeout=5.0, api_key="key123"
        )

        connected = connect_to_qdrant(settings)
        assert connected is mock_client
        mock_client.get_collections.assert_called_once()


def test_connect_to_qdrant_reraises_on_failure() -> None:
    settings = QdrantSettings(url="http://127.0.0.1:6333", timeout=5.0)
    mock_client = MagicMock()
    mock_client.get_collections.side_effect = ConnectionError("unreachable")

    with patch("vector_store.vector_db.QdrantClient", return_value=mock_client):
        with pytest.raises(ConnectionError, match="unreachable"):
            connect_to_qdrant(settings)


def test_clear_qdrant_collection_exists_and_deleted() -> None:
    mock_client = MagicMock()
    mock_coll = MagicMock()
    mock_coll.name = "sc_judgements"
    mock_client.get_collections.return_value.collections = [mock_coll]

    with patch("vector_store.vector_db.create_qdrant_client", return_value=mock_client):
        res = clear_qdrant_collection("sc_judgements")

    assert res is True
    mock_client.delete_collection.assert_called_once_with(collection_name="sc_judgements")


def test_clear_qdrant_collection_not_exists() -> None:
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []

    with patch("vector_store.vector_db.create_qdrant_client", return_value=mock_client):
        res = clear_qdrant_collection("sc_judgements")

    assert res is False
    mock_client.delete_collection.assert_not_called()


def test_qdrant_vector_store_upserts_chunks_with_payload_and_stable_ids() -> None:
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    settings = QdrantSettings(
        url="http://127.0.0.1:6333",
        collection_name="sc_judgements",
        vector_size=2,
    )
    document_id = uuid4()
    chunk = DocumentChunk(
        document_id=document_id,
        chunk_index=0,
        text="Judgement page text",
        page_number=1,
        metadata={"year": 1950},
    )

    with patch("vector_store.vector_db.create_qdrant_client", return_value=mock_client):
        store = QdrantVectorStore(settings)
        count = store.upsert_chunks([chunk], [[0.1, 0.2]])

    assert count == 1
    mock_client.create_collection.assert_called_once()
    mock_client.upsert.assert_called_once()
    call = mock_client.upsert.call_args.kwargs
    assert call["collection_name"] == "sc_judgements"
    assert call["wait"] is True
    point = call["points"][0]
    assert point.id == str(uuid5(document_id, "chunk-0"))
    assert point.vector == [0.1, 0.2]
    assert point.payload == {
        "year": 1950,
        "document_id": str(document_id),
        "chunk_index": 0,
        "text": "Judgement page text",
        "page_number": 1,
        "document_type": "judgement",
    }


def test_qdrant_vector_store_rejects_mismatched_embedding_dimensions() -> None:
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    settings = QdrantSettings(vector_size=2)
    chunk = DocumentChunk(
        document_id=uuid4(),
        chunk_index=0,
        text="Text",
        page_number=1,
    )

    with patch("vector_store.vector_db.create_qdrant_client", return_value=mock_client):
        store = QdrantVectorStore(settings)
        with pytest.raises(ValueError, match="does not match configured Qdrant"):
            store.upsert_chunks([chunk], [[0.1]])

    mock_client.upsert.assert_not_called()

