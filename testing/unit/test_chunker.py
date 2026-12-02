"""Unit tests for ingestion.chunker."""

from __future__ import annotations

from uuid import uuid4

import pytest

from ingestion.chunker import chunk_pages
from ingestion.models import JudgementMetadata, PageContent


def test_chunk_pages_applies_25_percent_overlap_and_word_boundary(
    sample_metadata: JudgementMetadata,
) -> None:
    doc_id = uuid4()
    pages = [
        PageContent(page_number=1, text="alpha bravo charlie delta echo foxtrot golf hotel"),
        PageContent(page_number=2, text="india juliet kilo lima"),
    ]

    chunks = chunk_pages(
        document_id=doc_id,
        pages=pages,
        overlap_percentage=25.0,
        chunks_per_page=1,
        metadata=sample_metadata,
    )

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].text == pages[0].text

    # Page 2 should start with trailing words from Page 1 followed by Page 2 text
    assert chunks[1].chunk_index == 1
    assert chunks[1].page_number == 2
    assert chunks[1].text.endswith(pages[1].text)
    assert len(chunks[1].text) > len(pages[1].text)
    assert chunks[1].metadata["year"] == 2025
    assert chunks[1].metadata["date_of_judgement"] == "2025-03-24"


def test_chunk_pages_skips_empty_pages_with_sequential_indices() -> None:
    pages = [
        PageContent(page_number=1, text="Page one"),
        PageContent(page_number=2, text="   \n  "),
        PageContent(page_number=3, text="Page three"),
    ]

    chunks = chunk_pages(uuid4(), pages, overlap_percentage=25.0, chunks_per_page=1)

    assert [c.page_number for c in chunks] == [1, 3]
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_chunk_pages_splits_each_page_into_configured_number_of_chunks() -> None:
    pages = [
        PageContent(page_number=1, text="alpha bravo charlie delta echo foxtrot"),
        PageContent(page_number=2, text="india juliet kilo lima mike november"),
    ]

    chunks = chunk_pages(uuid4(), pages, chunks_per_page=3, overlap_percentage=0)

    assert len(chunks) == 6
    assert [chunk.page_number for chunk in chunks] == [1, 1, 1, 2, 2, 2]
    assert [chunk.chunk_index for chunk in chunks] == list(range(6))
    assert [chunk.text for chunk in chunks] == [
        "alpha bravo",
        "charlie delta",
        "echo foxtrot",
        "india juliet",
        "kilo lima",
        "mike november",
    ]


@pytest.mark.parametrize("bad_overlap", [-1.0, 100.0, 150.0])
def test_chunk_pages_invalid_overlap_raises(bad_overlap: float) -> None:
    with pytest.raises(ValueError, match="overlap_percentage"):
        chunk_pages(uuid4(), [PageContent(page_number=1, text="hi")], overlap_percentage=bad_overlap)


@pytest.mark.parametrize("bad_chunks_per_page", [0, -1])
def test_chunk_pages_invalid_chunks_per_page_raises(bad_chunks_per_page: int) -> None:
    with pytest.raises(ValueError, match="chunks_per_page"):
        chunk_pages(
            uuid4(),
            [PageContent(page_number=1, text="alpha bravo")],
            chunks_per_page=bad_chunks_per_page,
        )
