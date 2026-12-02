"""Unit tests for ingestion.db."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from ingestion.db import DocumentORM, PostgresRepository, build_postgres_url
from ingestion.models import ExtractedDocument, IngestionStatus, JudgementMetadata


def test_build_postgres_url_success_and_missing_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret123")
    cfg = {
        "host": "127.0.0.1",
        "port": 5438,
        "database": "rag_db",
        "user": "rag_user",
        "password_env": "POSTGRES_PASSWORD",
    }
    assert build_postgres_url(cfg) == "postgresql+psycopg2://rag_user:secret123@127.0.0.1:5438/rag_db"

    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    with patch("ingestion.db.load_dotenv"):
        with pytest.raises(ValueError, match="POSTGRES_PASSWORD"):
            build_postgres_url(cfg)


def _make_repo_with_mock_session(monkeypatch: pytest.MonkeyPatch) -> tuple[PostgresRepository, MagicMock]:
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret123")
    mock_engine = MagicMock()
    mock_session = MagicMock()
    mock_session_cm = MagicMock()
    mock_session_cm.__enter__.return_value = mock_session
    mock_session_factory = MagicMock(return_value=mock_session_cm)

    with (
        patch("ingestion.db.create_engine", return_value=mock_engine),
        patch("ingestion.db.sessionmaker", return_value=mock_session_factory),
    ):
        repo = PostgresRepository({"password_env": "POSTGRES_PASSWORD"})
    return repo, mock_session


def test_postgres_repository_crud_operations(
    monkeypatch: pytest.MonkeyPatch,
    sample_extracted_doc: ExtractedDocument,
    sample_metadata: JudgementMetadata,
) -> None:
    repo, mock_session = _make_repo_with_mock_session(monkeypatch)

    # check_duplicate -> False then True
    mock_session.execute.return_value.scalar_one_or_none.return_value = None
    assert repo.check_duplicate("abc") is False

    mock_session.execute.return_value.scalar_one_or_none.return_value = uuid4()
    assert repo.check_duplicate("abc") is True

    # insert_document
    doc_id = repo.insert_document(sample_extracted_doc, status=IngestionStatus.PROCESSING)
    mock_session.add.assert_called_once()
    added_row = mock_session.add.call_args[0][0]
    assert isinstance(added_row, DocumentORM)
    assert added_row.id == doc_id
    assert added_row.status == "processing"

    # update_metadata & update_status
    mock_row = MagicMock()
    mock_session.get.return_value = mock_row
    repo.update_metadata(doc_id, sample_metadata)
    assert mock_row.doc_metadata["year"] == 2025

    repo.update_status(doc_id, IngestionStatus.COMPLETED)
    assert mock_row.status == "completed"


def test_postgres_repository_update_missing_doc_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, mock_session = _make_repo_with_mock_session(monkeypatch)
    mock_session.get.return_value = None

    with pytest.raises(KeyError, match="Document not found"):
        repo.update_status(uuid4(), IngestionStatus.FAILED)


def test_postgres_repository_clear_all_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, mock_session = _make_repo_with_mock_session(monkeypatch)
    row1 = MagicMock()
    row2 = MagicMock()
    mock_session.scalars.return_value.all.return_value = [row1, row2]

    count = repo.clear_all_documents()
    assert count == 2
    assert mock_session.delete.call_count == 2
    mock_session.commit.assert_called_once()

