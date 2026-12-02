"""Unit tests for ingestion.checkpoint (CheckpointManager)."""

from __future__ import annotations

from pathlib import Path

from ingestion.checkpoint import CheckpointManager


def test_checkpoint_lifecycle(tmp_path: Path) -> None:
    ckpt_file = tmp_path / "test_checkpoint.json"
    mgr = CheckpointManager(checkpoint_path=ckpt_file)

    assert mgr.total_completed == 0
    assert not mgr.is_completed("doc1.pdf", "hash1")

    # Record first file
    mgr.record_completed(Path("1950/doc1.pdf"), "hash1", year=1950)
    assert mgr.total_completed == 1
    assert mgr.is_completed(Path("1950/doc1.pdf"))
    assert mgr.is_completed("other_path/doc1.pdf", "hash1")
    assert mgr.last_completed_year == 1950

    # Ensure persisted to disk and reloaded
    mgr2 = CheckpointManager(checkpoint_path=ckpt_file)
    assert mgr2.total_completed == 1
    assert mgr2.is_completed(Path("1950/doc1.pdf"))
    assert mgr2.last_completed_year == 1950

    # Clear checkpoint
    mgr2.clear()
    assert mgr2.total_completed == 0
    assert not ckpt_file.exists()
