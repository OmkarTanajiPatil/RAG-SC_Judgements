"""PDF discovery, hashing, and per-page text extraction using PyMuPDF."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import pymupdf

from core.exception import from_current_exception
from core.logger import get_logger
from ingestion.models import ExtractedDocument, PageContent

logger = get_logger(__name__)

_HASH_CHUNK_SIZE = 65536


def compute_file_hash(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of ``file_path``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_pdfs(
    root_dir: str | Path,
    extensions: tuple[str, ...] = (".pdf", ".PDF"),
    year_range: tuple[int, int] | None = None,
) -> Iterator[tuple[int | None, Path]]:
    """Yield ``(year, pdf_path)`` pairs from year-named subdirectories.

    Expects ``root_dir/<year>/*.pdf`` layout. Non-numeric folders are skipped
    when ``year_range`` is provided; if no year subdirectories exist, yields
    PDFs directly under ``root_dir`` with ``year=None``.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Source root directory not found: {root}")

    ext_lower = {ext.lower() for ext in extensions}
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    year_dirs = [d for d in subdirs if d.name.isdigit()]

    if year_dirs:
        for year_dir in year_dirs:
            year = int(year_dir.name)
            if year_range and not (year_range[0] <= year <= year_range[1]):
                continue
            files = sorted(
                f for f in year_dir.iterdir()
                if f.is_file() and f.suffix.lower() in ext_lower
            )
            logger.debug("Discovered %d PDF(s) in year folder %d", len(files), year)
            for pdf_path in files:
                yield year, pdf_path
    else:
        for pdf_path in sorted(root.rglob("*")):
            if pdf_path.is_file() and pdf_path.suffix.lower() in ext_lower:
                yield None, pdf_path


def extract_pdf(pdf_path: str | Path, year_from_path: int | None = None) -> ExtractedDocument:
    """Read a PDF file and extract text page-by-page using PyMuPDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    try:
        file_hash = compute_file_hash(path)
        file_size = path.stat().st_size
        pages: list[PageContent] = []

        with pymupdf.open(path) as doc:
            total_pages = len(doc)
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                pages.append(PageContent(page_number=page_num, text=text.strip()))

        if year_from_path is None and path.parent.name.isdigit():
            year_from_path = int(path.parent.name)

        logger.debug(
            "Extracted %d page(s) from %s (size=%d bytes, hash=%s)",
            total_pages,
            path.name,
            file_size,
            file_hash[:12],
        )
        return ExtractedDocument(
            filename=path.name,
            file_path=path.resolve(),
            file_hash=file_hash,
            file_type=path.suffix.lstrip(".").upper() or "PDF",
            file_size=file_size,
            year_from_path=year_from_path,
            total_pages=total_pages,
            pages=pages,
        )
    except Exception as exc:
        logger.error("Failed to extract PDF %s: %s", path, exc)
        raise from_current_exception(f"Failed to extract PDF '{path.name}'") from exc
