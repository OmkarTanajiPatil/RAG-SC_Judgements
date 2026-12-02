"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Callable

import pymupdf
import pytest

from ingestion.models import ExtractedDocument, JudgementMetadata, PageContent


@pytest.fixture
def create_sample_pdf(tmp_path: Path) -> Callable[[Path, list[str]], Path]:
    """Factory fixture that writes a multi-page PDF with PyMuPDF."""

    def _create(target_path: Path, page_texts: list[str]) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open()
        for text in page_texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        doc.save(target_path)
        doc.close()
        return target_path

    return _create


@pytest.fixture
def sample_metadata() -> JudgementMetadata:
    """Return a populated ``JudgementMetadata`` instance."""
    return JudgementMetadata(
        year=2025,
        petitioner=["A. John Kennedy"],
        respondent=["State of Tamil Nadu"],
        date_of_judgement=date(2025, 3, 24),
        bench=["Vikram Nath, J.", "Sandeep Mehta, J."],
        citations=["2025 INSC 443"],
        citator_info=[],
        acts=["Wild Life (Protection) Act, 1972"],
        headnote="Preservation of Reserve Forests and Tiger Reserves.",
        case_number="SLP(CIVIL) NO(S). 999-1001 OF 2025",
        outcome="Directions Issued",
        advocates_petitioner=["K. Parameshwar"],
        advocates_respondent=["P.S. Raman"],
        court="Supreme Court of India",
        jurisdiction="Civil Appellate",
    )


@pytest.fixture
def sample_extracted_doc(tmp_path: Path) -> ExtractedDocument:
    """Return an ``ExtractedDocument`` with 3 pages."""
    pdf_path = tmp_path / "2025" / "Sample_vs_State_on_24_March_2025_1.PDF"
    return ExtractedDocument(
        filename=pdf_path.name,
        file_path=pdf_path,
        file_hash="a" * 64,
        file_type="PDF",
        file_size=1024,
        year_from_path=2025,
        total_pages=3,
        pages=[
            PageContent(
                page_number=1,
                text="2025 INSC 443 IN THE SUPREME COURT OF INDIA SLP(CIVIL) NO. 999 OF 2025",
            ),
            PageContent(
                page_number=2,
                text="Judgment body discussing Wild Life (Protection) Act, 1972.",
            ),
            PageContent(
                page_number=3,
                text="Appeal Allowed. New Delhi, March 24, 2025.",
            ),
        ],
    )
