"""Configurable per-page document chunking with percentage overlap."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from core.logger import get_logger
from ingestion.models import DocumentChunk, JudgementMetadata, PageContent

logger = get_logger(__name__)


def _tail_overlap(text: str, overlap_percentage: float) -> str:
    """Return the trailing ``overlap_percentage``% of ``text`` snapped to word boundaries."""
    if not text or overlap_percentage <= 0:
        return ""

    ratio = min(max(overlap_percentage, 0.0), 100.0) / 100.0
    char_count = int(len(text) * ratio)
    if char_count <= 0:
        return ""
    if char_count >= len(text):
        return text

    start_idx = len(text) - char_count
    # Snap forward to the next whitespace so we don't slice a word in half.
    space_idx = text.find(" ", start_idx)
    if space_idx != -1 and space_idx + 1 < len(text):
        return text[space_idx + 1 :].strip()
    return text[start_idx:].strip()


def _split_page_text(text: str, chunks_per_page: int) -> list[str]:
    """Split page text into approximately equal word-count chunks."""
    words = list(re.finditer(r"\S+", text))
    chunk_count = min(chunks_per_page, len(words))
    if chunk_count == 0:
        return []

    words_per_chunk, extra_words = divmod(len(words), chunk_count)
    chunks: list[str] = []
    start_word = 0

    for chunk_index in range(chunk_count):
        word_count = words_per_chunk + (1 if chunk_index < extra_words else 0)
        end_word = start_word + word_count
        chunks.append(text[words[start_word].start() : words[end_word - 1].end()])
        start_word = end_word

    return chunks


def _build_chunk_metadata(metadata: JudgementMetadata | None) -> dict[str, Any]:
    """Flatten ``JudgementMetadata`` into a Qdrant-friendly payload dict."""
    if metadata is None:
        return {}
    return {
        "year": metadata.year,
        "petitioner": metadata.petitioner,
        "respondent": metadata.respondent,
        "bench": metadata.bench,
        "citations": metadata.citations,
        "acts": metadata.acts,
        "case_number": metadata.case_number,
        "outcome": metadata.outcome,
        "date_of_judgement": (
            metadata.date_of_judgement.isoformat() if metadata.date_of_judgement else None
        ),
        "jurisdiction": metadata.jurisdiction,
    }


def chunk_pages(
    document_id: UUID,
    pages: list[PageContent],
    overlap_percentage: float = 25.0,
    chunks_per_page: int = 3,
    document_type: str = "judgement",
    metadata: JudgementMetadata | None = None,
) -> list[DocumentChunk]:
    """Split non-empty pages into chunks, prepending previous-page overlap to each first chunk."""
    if not (0.0 <= overlap_percentage < 100.0):
        raise ValueError(
            f"overlap_percentage must be in [0, 100), got {overlap_percentage}"
        )
    if chunks_per_page < 1:
        raise ValueError(f"chunks_per_page must be at least 1, got {chunks_per_page}")

    chunk_meta = _build_chunk_metadata(metadata)
    chunks: list[DocumentChunk] = []
    previous_text = ""

    for page in pages:
        current_text = page.text.strip()
        if not current_text:
            continue

        overlap = _tail_overlap(previous_text, overlap_percentage) if previous_text else ""
        page_chunks = _split_page_text(current_text, chunks_per_page)

        for page_chunk_index, page_chunk in enumerate(page_chunks):
            combined_text = (
                f"{overlap}\n{page_chunk}".strip()
                if page_chunk_index == 0 and overlap
                else page_chunk
            )
            chunk_index = len(chunks)
            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk_index,
                    text=combined_text,
                    page_number=page.page_number,
                    document_type=document_type,
                    metadata=chunk_meta,
                )
            )
            logger.debug(
                "Chunk created | doc_id=%s | chunk_index=%d | page=%d | chars=%d (overlap=%d)",
                document_id,
                chunk_index,
                page.page_number,
                len(combined_text),
                len(overlap) if page_chunk_index == 0 else 0,
            )
        previous_text = current_text

    return chunks
