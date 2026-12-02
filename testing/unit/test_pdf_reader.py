"""Unit tests for ingestion.pdf_reader."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from core.exception import CustomException
from ingestion.pdf_reader import compute_file_hash, discover_pdfs, extract_pdf


def test_compute_file_hash_is_deterministic(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(b"supreme court judgement bytes")

    first = compute_file_hash(file_path)
    second = compute_file_hash(file_path)

    assert len(first) == 64
    assert first == second


def test_discover_pdfs_year_folders_and_range_filter(
    tmp_path: Path, create_sample_pdf: Callable[[Path, list[str]], Path]
) -> None:
    create_sample_pdf(tmp_path / "1950" / "case_1950.PDF", ["page 1"])
    create_sample_pdf(tmp_path / "2020" / "case_2020.pdf", ["page 1"])
    create_sample_pdf(tmp_path / "2025" / "case_2025.PDF", ["page 1"])
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "ignored.pdf").write_bytes(b"not in year dir")

    discovered = list(discover_pdfs(tmp_path, year_range=(1950, 2020)))

    assert [(y, p.name) for y, p in discovered] == [
        (1950, "case_1950.PDF"),
        (2020, "case_2020.pdf"),
    ]


def test_discover_pdfs_flat_directory_fallback(
    tmp_path: Path, create_sample_pdf: Callable[[Path, list[str]], Path]
) -> None:
    create_sample_pdf(tmp_path / "nested" / "flat_case.pdf", ["hello"])

    discovered = list(discover_pdfs(tmp_path))
    assert [(y, p.name) for y, p in discovered] == [(None, "flat_case.pdf")]


def test_discover_pdfs_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(discover_pdfs(tmp_path / "missing"))


def test_extract_pdf_reads_pages_and_infers_year(
    tmp_path: Path, create_sample_pdf: Callable[[Path, list[str]], Path]
) -> None:
    pdf_path = create_sample_pdf(
        tmp_path / "1992" / "Test_Case.PDF",
        ["First page text", "Second page text"],
    )

    extracted = extract_pdf(pdf_path)

    assert extracted.filename == "Test_Case.PDF"
    assert extracted.total_pages == 2
    assert extracted.year_from_path == 1992
    assert extracted.pages[0].page_number == 1
    assert "First page text" in extracted.pages[0].text
    assert "Second page text" in extracted.pages[1].text


def test_extract_pdf_missing_and_corrupt_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "nonexistent.pdf")

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a valid pdf")
    with pytest.raises(CustomException, match="Failed to extract PDF"):
        extract_pdf(corrupt)
