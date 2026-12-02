"""Unit tests for ingestion.models."""

from __future__ import annotations

from datetime import date, datetime, timezone
from uuid import uuid4

from ingestion.models import (
    DocumentChunk,
    DocumentRecord,
    IngestionStatus,
    JudgementMetadata,
)


def test_judgement_metadata_defaults_and_list_coercion() -> None:
    meta = JudgementMetadata(
        petitioner=None,
        respondent="State of UP",
        bench=["  Judge A  ", ""],
        date_of_judgement="",
    )

    assert meta.court == "Supreme Court of India"
    assert meta.petitioner == []
    assert meta.respondent == ["State of UP"]
    assert meta.bench == ["Judge A"]
    assert meta.date_of_judgement is None
    assert meta.citations == []


def test_judgement_metadata_parses_iso_date() -> None:
    meta = JudgementMetadata(year=2025, date_of_judgement="2025-03-24")
    assert meta.date_of_judgement == date(2025, 3, 24)


def test_judgement_metadata_parses_dd_mm_yyyy_date() -> None:
    meta = JudgementMetadata(year=1950, date_of_judgement="14-03-1950")
    assert meta.date_of_judgement == date(1950, 3, 14)


def test_document_chunk_and_record_creation(sample_metadata: JudgementMetadata) -> None:
    doc_id = uuid4()
    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=0,
        text="Page 1 content",
        page_number=1,
        metadata={"year": 2025},
    )
    assert chunk.document_type == "judgement"
    assert chunk.document_id == doc_id

    now = datetime.now(timezone.utc)
    record = DocumentRecord(
        id=doc_id,
        filename="case.pdf",
        file_path="/tmp/case.pdf",
        file_hash="b" * 64,
        file_type="PDF",
        file_size=512,
        metadata=sample_metadata,
        status=IngestionStatus.COMPLETED,
        total_pages=10,
        created_at=now,
        updated_at=now,
    )
    assert record.status == IngestionStatus.COMPLETED
    assert record.metadata.year == 2025
