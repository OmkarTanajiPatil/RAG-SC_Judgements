"""Pydantic schemas and data structures for the document ingestion pipeline."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class IngestionStatus(str, Enum):
    """Lifecycle status of an ingested document."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JudgementMetadata(BaseModel):
    """Validated metadata extracted from a Supreme Court judgement.

    Fields mirror ``DOCUMENT_STRUCTURE.md`` across Header, Body, and Conclusion.
    """

    # First Page: Header & Case Metadata
    year: int | None = None
    petitioner: list[str] = Field(default_factory=list)
    respondent: list[str] = Field(default_factory=list)
    date_of_judgement: date | None = None
    bench: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    citator_info: list[str] = Field(default_factory=list)

    # Judgment Body: Substantive Content
    acts: list[str] = Field(default_factory=list)
    headnote: str | None = None
    case_number: str | None = None

    # Last Page: Conclusion & Representation (optional)
    outcome: str | None = None
    advocates_petitioner: list[str] = Field(default_factory=list)
    advocates_respondent: list[str] = Field(default_factory=list)

    # Derived / Pipeline-added fields
    court: str = "Supreme Court of India"
    jurisdiction: str | None = None

    @field_validator(
        "petitioner",
        "respondent",
        "bench",
        "citations",
        "citator_info",
        "acts",
        "advocates_petitioner",
        "advocates_respondent",
        mode="before",
    )
    @classmethod
    def _coerce_none_to_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("date_of_judgement", mode="before")
    @classmethod
    def _parse_empty_date(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            trimmed = value.strip()
            if not trimmed:
                return None
            for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
                try:
                    return datetime.strptime(trimmed.replace(",", ""), fmt).date()
                except ValueError:
                    continue
        return value


class PageContent(BaseModel):
    """Text extracted from a single PDF page."""

    page_number: int
    text: str


class ExtractedDocument(BaseModel):
    """In-memory representation of a parsed PDF document."""

    filename: str
    file_path: Path
    file_hash: str
    file_type: str = "PDF"
    file_size: int
    year_from_path: int | None = None
    total_pages: int
    pages: list[PageContent]


class DocumentChunk(BaseModel):
    """A single chunk ready for vector-store indexing."""

    document_id: UUID
    chunk_index: int
    text: str
    page_number: int
    document_type: str = "judgement"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """API/service representation of a PostgreSQL document row."""

    id: UUID
    filename: str
    file_path: str
    file_hash: str
    file_type: str
    file_size: int
    metadata: JudgementMetadata | None = None
    status: IngestionStatus
    total_pages: int
    created_at: datetime
    updated_at: datetime
