"""Helper module to delete ingested data across PostgreSQL, Qdrant, and checkpoint state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.logger import get_logger
from core.utils import read_yaml_config
from ingestion.checkpoint import CheckpointManager
from ingestion.db import PostgresRepository
from vector_store.vector_db import clear_qdrant_collection

logger = get_logger(__name__)


def purge_system_data(
    config_path: str = "ingestion_config.yaml",
    delete_postgres: bool = True,
    delete_qdrant: bool = True,
    delete_checkpoint: bool = True,
) -> dict[str, Any]:
    """Wipe old data from PostgreSQL, Qdrant vector store, and/or checkpoint tracker."""
    config = read_yaml_config(config_path) or {}
    results: dict[str, Any] = {}

    # 1. Reset Checkpoint
    if delete_checkpoint:
        try:
            ckpt_path = config.get("processing", {}).get("checkpoint_file", "ingestion_checkpoint.json")
            ckpt = CheckpointManager(checkpoint_path=ckpt_path)
            ckpt.clear()
            results["checkpoint"] = "Cleared checkpoint state successfully"
            logger.info("Cleared checkpoint state")
        except Exception as exc:
            results["checkpoint"] = f"Failed to clear checkpoint: {exc}"
            logger.warning("Failed to clear checkpoint: %s", exc)

    # 2. Clear PostgreSQL documents table
    if delete_postgres:
        pg_cfg = config.get("postgres", {})
        try:
            repo = PostgresRepository(pg_cfg)
            count = repo.clear_all_documents()
            results["postgres"] = f"Deleted {count} record(s) from PostgreSQL 'documents' table"
            logger.info("Purged PostgreSQL: %d records", count)
        except Exception as exc:
            results["postgres"] = f"Skipped or failed (PostgreSQL unreachable: {exc})"
            logger.warning("PostgreSQL purge skipped/failed: %s", exc)

    # 3. Clear Qdrant Collection
    if delete_qdrant:
        qdrant_cfg = config.get("qdrant", {})
        coll_name = qdrant_cfg.get("collection_name", "sc_judgements")
        try:
            deleted = clear_qdrant_collection(collection_name=coll_name)
            results["qdrant"] = f"Deleted Qdrant collection '{coll_name}'" if deleted else f"Collection '{coll_name}' was not found"
            logger.info("Purged Qdrant collection '%s'", coll_name)
        except Exception as exc:
            results["qdrant"] = f"Skipped or failed (Qdrant unreachable: {exc})"
            logger.warning("Qdrant purge skipped/failed: %s", exc)

    return results
