"""Unit tests for ingestion.pipeline."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import yaml

from ingestion.checkpoint import CheckpointManager
from ingestion.models import IngestionStatus, JudgementMetadata
from ingestion.pipeline import IngestionPipeline


def _write_test_config(
    path: Path,
    root_dir: Path,
    checkpoint_file: Path | None = None,
    chunks_per_page: int = 1,
) -> Path:
    cfg = {
        "source": {
            "root_dir": str(root_dir),
            "file_extensions": [".pdf", ".PDF"],
            "year_range": [1950, 2025],
        },
        "llm": {"model": "ollama/llama3.1:8b", "extraction_pages": 2, "include_last_page": True, "enable_regex_fallback": False},
        "retry": {"max_attempts": 1, "wait_min": 0, "wait_max": 0},
        "chunking": {
            "chunks_per_page": chunks_per_page,
            "overlap_percentage": 25,
            "document_type": "judgement",
        },
        "postgres": {"host": "127.0.0.1", "port": 5438, "database": "rag_db", "user": "rag_user"},
        "processing": {
            "skip_duplicates": True,
            "resume": True,
            "checkpoint_file": str(checkpoint_file or (path.parent / "ckpt.json")),
            "log_every_n": 1,
        },
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_pipeline_embeds_and_upserts_all_page_chunks(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(
        data_dir / "2025" / "case.pdf",
        ["First page has three chunks here", "Second page has three chunks too"],
    )
    cfg_path = _write_test_config(
        tmp_path / "ingestion_config.yaml",
        data_dir,
        chunks_per_page=3,
    )

    mock_db = MagicMock()
    mock_db.check_duplicate.return_value = False
    mock_db.insert_document.return_value = uuid4()
    mock_embeddings = MagicMock()
    mock_embeddings.embed.return_value = [[0.1] * 768 for _ in range(6)]
    mock_vector_store = MagicMock()

    with (
        patch("ingestion.pipeline.PostgresRepository", return_value=mock_db),
        patch("ingestion.pipeline.EmbeddingClient", return_value=mock_embeddings),
        patch("ingestion.pipeline.QdrantVectorStore", return_value=mock_vector_store),
    ):
        pipeline = IngestionPipeline(config_path=str(cfg_path), max_workers=1)

    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        summary = pipeline.run(limit=1)

    assert summary.processed == 1
    assert summary.total_chunks == 6
    mock_db.insert_document.assert_called_once()
    assert mock_db.insert_document.call_args.kwargs["metadata"] == sample_metadata
    mock_embeddings.embed.assert_called_once()
    texts = mock_embeddings.embed.call_args.args[0]
    assert texts[0] == "First page"
    assert texts[-1] == "chunks too"

    mock_vector_store.upsert_chunks.assert_called_once()
    chunks, vectors = mock_vector_store.upsert_chunks.call_args.args
    assert [chunk.page_number for chunk in chunks] == [1, 1, 1, 2, 2, 2]
    assert [chunk.chunk_index for chunk in chunks] == list(range(6))
    assert vectors == mock_embeddings.embed.return_value
    mock_db.update_status.assert_called_once_with(
        mock_db.insert_document.return_value,
        IngestionStatus.COMPLETED,
    )


def test_pipeline_skips_document_when_metadata_extraction_fails(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "doc_bad_meta.pdf", ["Broken LLM output"])
    create_sample_pdf(data_dir / "2025" / "doc_ok.pdf", ["Good output"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    mock_db = MagicMock()
    mock_db.check_duplicate.return_value = False
    mock_db.insert_document.return_value = uuid4()
    mock_embeddings = MagicMock()
    mock_embeddings.embed.return_value = [[0.1] * 768]
    mock_vector_store = MagicMock()

    with (
        patch("ingestion.pipeline.PostgresRepository", return_value=mock_db),
        patch("ingestion.pipeline.EmbeddingClient", return_value=mock_embeddings),
        patch("ingestion.pipeline.QdrantVectorStore", return_value=mock_vector_store),
    ):
        pipeline = IngestionPipeline(config_path=str(cfg_path), max_workers=1)

    with patch.object(
        pipeline.extractor,
        "extract",
        side_effect=[None, sample_metadata],
    ):
        summary = pipeline.run()

    assert summary.total_discovered == 2
    assert summary.skipped_duplicates == 1
    assert summary.processed == 1
    assert summary.failed == 0
    assert mock_db.insert_document.call_count == 1


def test_pipeline_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError, match="Ingestion config not found"):
        IngestionPipeline(config_path="nonexistent_config_xyz.yaml", dry_run=True)


def test_pipeline_dry_run_processes_with_limit(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "case1.pdf", ["Page 1 text", "Page 2 text"])
    create_sample_pdf(data_dir / "2025" / "case2.pdf", ["Page 1 text"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=True)
    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        summary = pipeline.run(limit=1)

    assert pipeline.db is None
    assert summary.total_discovered == 1
    assert summary.processed == 1
    assert summary.total_chunks == 2
    assert summary.failed == 0


def test_pipeline_skips_duplicates_and_tracks_completed_and_failed(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2024" / "dup.pdf", ["Duplicate content"])
    create_sample_pdf(data_dir / "2025" / "a_ok.pdf", ["Page 1", "Page 2"])
    create_sample_pdf(data_dir / "2025" / "b_fail.pdf", ["Broken extraction"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    mock_db = MagicMock()
    mock_db.check_duplicate.side_effect = [True, False, False]
    mock_db.insert_document.side_effect = [uuid4(), uuid4()]

    with patch("ingestion.pipeline.PostgresRepository", return_value=mock_db):
        pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=False, max_workers=1)

    with patch.object(
        pipeline.extractor,
        "extract",
        side_effect=[sample_metadata, RuntimeError("unexpected failure")],
    ):
        summary = pipeline.run()

    assert summary.total_discovered == 3
    assert summary.skipped_duplicates == 1
    assert summary.processed == 1
    assert summary.failed == 1
    assert summary.total_chunks == 2

    status_calls = [call.args[1] for call in mock_db.update_status.call_args_list]
    assert status_calls == [IngestionStatus.COMPLETED, IngestionStatus.FAILED]


def test_pipeline_parallel_processing(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "doc1.pdf", ["Page 1", "Page 2"])
    create_sample_pdf(data_dir / "2025" / "doc2.pdf", ["Page 1"])
    create_sample_pdf(data_dir / "2025" / "doc3.pdf", ["Page 1", "Page 2", "Page 3"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=True, max_workers=3)
    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        summary = pipeline.run()

    assert summary.total_discovered == 3
    assert summary.processed == 3
    assert summary.failed == 0
    assert summary.skipped_duplicates == 0
    # doc1: 2 chunks, doc2: 1 chunk, doc3: 3 chunks = 6 total chunks
    assert summary.total_chunks == 6


def test_pipeline_parallel_partial_failures(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "good1.pdf", ["Page 1"])
    create_sample_pdf(data_dir / "2025" / "fail.pdf", ["Page 1"])
    create_sample_pdf(data_dir / "2025" / "good2.pdf", ["Page 1"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    def _mock_extract(doc: Any) -> JudgementMetadata:
        if "fail" in doc.filename:
            raise ValueError("Corrupt content")
        return sample_metadata

    pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=True, max_workers=3)
    with patch.object(pipeline.extractor, "extract", side_effect=_mock_extract):
        summary = pipeline.run()

    assert summary.total_discovered == 3
    assert summary.processed == 2
    assert summary.failed == 1
    assert summary.total_chunks == 2


def test_pipeline_parallel_skips_duplicates(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "new.pdf", ["Page 1"])
    create_sample_pdf(data_dir / "2025" / "dup.pdf", ["Page 1"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    mock_db = MagicMock()
    # Let 'dup.pdf' be considered duplicate
    mock_db.check_duplicate.side_effect = lambda h: "dup" in str(h)
    mock_db.insert_document.return_value = uuid4()

    with patch("ingestion.pipeline.PostgresRepository", return_value=mock_db):
        pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=False, max_workers=2)

    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        # We need mock_db.check_duplicate to match file hash for dup.pdf
        with patch("ingestion.pipeline.extract_pdf") as mock_extract_pdf:
            doc1 = MagicMock(filename="new.pdf", file_hash="hash_new", pages=[MagicMock(page_number=1, text="T")], total_pages=1)
            doc2 = MagicMock(filename="dup.pdf", file_hash="hash_dup", pages=[MagicMock(page_number=1, text="T")], total_pages=1)
            mock_extract_pdf.side_effect = lambda path, **kw: doc2 if "dup" in str(path) else doc1
            mock_db.check_duplicate.side_effect = lambda h: h == "hash_dup"

            summary = pipeline.run()

    assert summary.total_discovered == 2
    assert summary.processed == 1
    assert summary.skipped_duplicates == 1
    assert summary.failed == 0


def test_pipeline_resumes_from_checkpoint(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    doc1 = create_sample_pdf(data_dir / "1950" / "doc1.pdf", ["Page 1 text"])
    create_sample_pdf(data_dir / "1950" / "doc2.pdf", ["Page 1 text"])
    ckpt_file = tmp_path / "custom_checkpoint.json"

    # Pre-populate checkpoint with doc1
    ckpt = CheckpointManager(checkpoint_path=ckpt_file)
    ckpt.record_completed(doc1, "hash_doc1", year=1950)

    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir, checkpoint_file=ckpt_file)
    pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=True, max_workers=1)

    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        summary = pipeline.run()

    # doc1 should be skipped because it was in checkpoint; only doc2 should be processed
    assert summary.total_discovered == 2
    assert summary.skipped_duplicates == 1
    assert summary.processed == 1
    assert summary.failed == 0


def test_pipeline_halts_on_stop_event(
    tmp_path: Path,
    create_sample_pdf: Callable[[Path, list[str]], Path],
    sample_metadata: JudgementMetadata,
) -> None:
    data_dir = tmp_path / "data"
    create_sample_pdf(data_dir / "2025" / "doc1.pdf", ["Text 1"])
    create_sample_pdf(data_dir / "2025" / "doc2.pdf", ["Text 2"])
    cfg_path = _write_test_config(tmp_path / "ingestion_config.yaml", data_dir)

    pipeline = IngestionPipeline(config_path=str(cfg_path), dry_run=True, max_workers=1)
    stop_event = threading.Event()
    stop_event.set()  # Already signaled stop

    with patch.object(pipeline.extractor, "extract", return_value=sample_metadata):
        summary = pipeline.run(stop_event=stop_event)

    # Since stop_event was already set before loop processing, 0 processed
    assert summary.processed == 0


