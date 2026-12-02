"""Unit tests for ingestion.purge (purge_system_data)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from ingestion.purge import purge_system_data


@pytest.fixture
def test_config_file(tmp_path: Path) -> Path:
    cfg = {
        "processing": {"checkpoint_file": str(tmp_path / "test_ckpt.json")},
        "postgres": {"host": "127.0.0.1", "port": 5438, "database": "rag_db", "user": "rag_user", "password_env": "PG_PW"},
        "qdrant": {"collection_name": "sc_judgements"},
    }
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_file


def test_purge_system_data_success_all(test_config_file: Path) -> None:
    mock_repo = MagicMock()
    mock_repo.clear_all_documents.return_value = 5

    with (
        patch("ingestion.purge.CheckpointManager") as mock_ckpt_cls,
        patch("ingestion.purge.PostgresRepository", return_value=mock_repo),
        patch("ingestion.purge.clear_qdrant_collection", return_value=True),
    ):
        mock_ckpt = mock_ckpt_cls.return_value
        res = purge_system_data(config_path=str(test_config_file))

    assert "Cleared checkpoint" in res["checkpoint"]
    assert "Deleted 5 record(s)" in res["postgres"]
    assert "Deleted Qdrant collection" in res["qdrant"]
    mock_ckpt.clear.assert_called_once()
    mock_repo.clear_all_documents.assert_called_once()


def test_purge_system_data_handles_unreachable_services(test_config_file: Path) -> None:
    with (
        patch("ingestion.purge.CheckpointManager"),
        patch("ingestion.purge.PostgresRepository", side_effect=ConnectionError("PG down")),
        patch("ingestion.purge.clear_qdrant_collection", side_effect=ConnectionError("Qdrant down")),
    ):
        res = purge_system_data(config_path=str(test_config_file))

    assert "PG down" in res["postgres"]
    assert "Qdrant down" in res["qdrant"]


def test_purge_system_data_selective(test_config_file: Path) -> None:
    with patch("ingestion.purge.CheckpointManager") as mock_ckpt_cls:
        res = purge_system_data(
            config_path=str(test_config_file),
            delete_postgres=False,
            delete_qdrant=False,
            delete_checkpoint=True,
        )

    assert "checkpoint" in res
    assert "postgres" not in res
    assert "qdrant" not in res
