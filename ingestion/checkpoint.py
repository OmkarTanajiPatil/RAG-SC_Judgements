"""Resumable checkpoint manager for tracking ingested Supreme Court judgement PDFs."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_CHECKPOINT_FILE = "ingestion_checkpoint.json"


class CheckpointManager:
    """Thread-safe persistent checkpoint tracker to resume ingestion without re-processing."""

    def __init__(self, checkpoint_path: str | Path = _DEFAULT_CHECKPOINT_FILE) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._lock = threading.Lock()
        self._completed_hashes: set[str] = set()
        self._completed_paths: set[str] = set()
        self.last_completed_file: str | None = None
        self.last_completed_year: int | None = None
        self.last_updated: str | None = None
        self._load()

    def _normalize_path(self, path: str | Path) -> str:
        return str(Path(path).resolve()).replace("\\", "/")

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            logger.debug("No checkpoint file found at %s; starting clean state", self.checkpoint_path)
            return

        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.last_completed_file = data.get("last_completed_file")
            self.last_completed_year = data.get("last_completed_year")
            self.last_updated = data.get("last_updated")
            self._completed_hashes = set(data.get("completed_hashes", []))
            self._completed_paths = set(data.get("completed_paths", []))
            logger.info(
                "Loaded ingestion checkpoint | completed=%d | last_file=%s | year=%s",
                len(self._completed_paths),
                self.last_completed_file,
                self.last_completed_year,
            )
        except Exception as exc:
            logger.error("Failed to parse checkpoint file %s: %s", self.checkpoint_path, exc)

    def _save_atomic(self) -> None:
        """Write checkpoint to temporary file first, then atomically replace."""
        payload = {
            "last_completed_file": self.last_completed_file,
            "last_completed_year": self.last_completed_year,
            "last_updated": self.last_updated,
            "total_completed": len(self._completed_paths),
            "completed_paths": sorted(list(self._completed_paths)),
            "completed_hashes": sorted(list(self._completed_hashes)),
        }
        tmp_path = self.checkpoint_path.with_suffix(".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp_path.replace(self.checkpoint_path)
        except Exception as exc:
            logger.error("Failed to atomically save checkpoint to %s: %s", self.checkpoint_path, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def is_completed(self, file_path: str | Path, file_hash: str | None = None) -> bool:
        """Return True if the document has already been successfully ingested."""
        normalized = self._normalize_path(file_path)
        with self._lock:
            if normalized in self._completed_paths:
                return True
            if file_hash and file_hash in self._completed_hashes:
                return True
            return False

    def record_completed(
        self,
        file_path: str | Path,
        file_hash: str,
        year: int | None = None,
    ) -> None:
        """Record a document as completed and persist to disk immediately."""
        normalized = self._normalize_path(file_path)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._completed_paths.add(normalized)
            self._completed_hashes.add(file_hash)
            self.last_completed_file = normalized
            self.last_completed_year = year
            self.last_updated = now_iso
            self._save_atomic()

        logger.debug("Recorded completed checkpoint | path=%s | hash=%s", normalized, file_hash[:10])

    def clear(self) -> None:
        """Reset the checkpoint state and delete the persisted file."""
        with self._lock:
            self._completed_paths.clear()
            self._completed_hashes.clear()
            self.last_completed_file = None
            self.last_completed_year = None
            self.last_updated = None
            if self.checkpoint_path.exists():
                try:
                    self.checkpoint_path.unlink()
                except OSError as exc:
                    logger.warning("Could not delete checkpoint file %s: %s", self.checkpoint_path, exc)

    @property
    def total_completed(self) -> int:
        with self._lock:
            return len(self._completed_paths)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "last_completed_file": self.last_completed_file,
                "last_completed_year": self.last_completed_year,
                "total_completed": len(self._completed_paths),
                "last_updated": self.last_updated,
            }
