"""Main document ingestion pipeline orchestrator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from core.exception import from_current_exception
from core.logger import get_logger
from core.utils import read_yaml_config
from ingestion.chunker import chunk_pages
from ingestion.db import PostgresRepository
from ingestion.embedding import EmbeddingClient
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.models import DocumentChunk, IngestionStatus
from ingestion.pdf_reader import discover_pdfs, extract_pdf
from vector_store.vector_db import QdrantSettings, QdrantVectorStore

logger = get_logger(__name__)

_DEFAULT_CONFIG_FILE = "ingestion_config.yaml"


@dataclass
class IngestionSummary:
    """Counts summarizing a completed ingestion run."""

    total_discovered: int = 0
    processed: int = 0
    skipped_duplicates: int = 0
    failed: int = 0
    total_chunks: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record_discovered(self) -> None:
        with self._lock:
            self.total_discovered += 1

    def record_processed(self, chunk_count: int) -> None:
        with self._lock:
            self.processed += 1
            self.total_chunks += chunk_count

    def record_skipped(self) -> None:
        with self._lock:
            self.skipped_duplicates += 1

    def record_failed(self) -> None:
        with self._lock:
            self.failed += 1


class IngestionPipeline:
    """Config-driven ingestion pipeline: PDF -> Metadata -> PostgreSQL -> Qdrant."""

    def __init__(
        self,
        config_path: str = _DEFAULT_CONFIG_FILE,
        max_workers: int | None = None,
    ) -> None:
        self.config: dict[str, Any] = read_yaml_config(config_path)
        if not self.config:
            raise FileNotFoundError(f"Ingestion config not found or empty: {config_path}")

        self.source_cfg: dict[str, Any] = self.config.get("source", {})
        self.chunk_cfg: dict[str, Any] = self.config.get("chunking", {})
        self.proc_cfg: dict[str, Any] = self.config.get("processing", {})
        self.max_workers = (
            max_workers
            if max_workers is not None
            else int(self.proc_cfg.get("max_workers", 4))
        )

        self.extractor = MetadataExtractor(
            llm_config=self.config.get("llm", {}),
            retry_config=self.config.get("retry", {}),
        )
        self.embedding_client = EmbeddingClient(self.config.get("embedding", {}))
        qdrant_cfg = self.config.get("qdrant", {})
        qdrant_settings = replace(
            QdrantSettings.from_environment(),
            collection_name=str(qdrant_cfg.get("collection_name", "sc_judgements")),
            vector_size=int(qdrant_cfg.get("vector_size", 768)),
            distance=str(qdrant_cfg.get("distance", "Cosine")),
        )
        self.vector_store = QdrantVectorStore(qdrant_settings)
        self.db = PostgresRepository(self.config.get("postgres", {}))
        self.db.create_tables()

    def _process_single(self, year: int | None, pdf_path: Path) -> tuple[bool, list[DocumentChunk]]:
        """Process one PDF document; returns ``(was_processed, chunks)``."""
        extracted = extract_pdf(pdf_path, year_from_path=year)

        if (
            self.proc_cfg.get("skip_duplicates", True)
            and self.db.check_duplicate(extracted.file_hash)
        ):
            logger.warning(
                "Skipping duplicate document | filename=%s | hash=%s",
                extracted.filename,
                extracted.file_hash[:12],
            )
            return False, []

        metadata = self.extractor.extract(extracted)
        if metadata is None:
            logger.warning(
                "Skipping document due to metadata extraction failure | filename=%s",
                extracted.filename,
            )
            return False, []

        doc_id = self.db.insert_document(
            extracted,
            status=IngestionStatus.PROCESSING,
            metadata=metadata,
        )
        logger.info("Document status -> processing | id=%s | filename=%s", doc_id, extracted.filename)

        try:
            overlap_pct = float(self.chunk_cfg.get("overlap_percentage", 25))
            doc_type = str(self.chunk_cfg.get("document_type", "judgement"))
            chunks = chunk_pages(
                document_id=doc_id,
                pages=extracted.pages,
                overlap_percentage=overlap_pct,
                chunks_per_page=int(self.chunk_cfg.get("chunks_per_page", 3)),
                document_type=doc_type,
                metadata=metadata,
            )
            vectors = self.embedding_client.embed([chunk.text for chunk in chunks])
            self.vector_store.upsert_chunks(chunks, vectors)

            self.db.update_status(doc_id, IngestionStatus.COMPLETED)
            logger.info(
                "Document status -> completed | id=%s | pages=%d | chunks=%d",
                doc_id,
                extracted.total_pages,
                len(chunks),
            )
            return True, chunks
        except Exception as exc:
            self.db.update_status(doc_id, IngestionStatus.FAILED)
            logger.error("Document status -> failed | id=%s | error=%s", doc_id, exc)
            raise from_current_exception(f"Ingestion failed for '{extracted.filename}'") from exc

    def run(
        self,
        root_dir: str | Path | None = None,
        limit: int | None = None,
        max_workers: int | None = None,
    ) -> IngestionSummary:
        """Run the ingestion pipeline over all discovered PDFs under ``root_dir``."""
        resolved_root = Path(root_dir or self.source_cfg["root_dir"])
        extensions = tuple(self.source_cfg.get("file_extensions", [".pdf", ".PDF"]))
        raw_range = self.source_cfg.get("year_range")
        year_range = (int(raw_range[0]), int(raw_range[1])) if raw_range and len(raw_range) == 2 else None
        log_every_n = max(1, int(self.proc_cfg.get("log_every_n", 5)))
        workers = max_workers if max_workers is not None else self.max_workers
        effective_workers = max(1, workers)

        logger.info(
            "Starting ingestion pipeline | root_dir=%s | limit=%s | workers=%d",
            resolved_root,
            limit,
            effective_workers,
        )

        summary = IngestionSummary()
        discovered: list[tuple[int | None, Path]] = []
        for year, pdf_path in discover_pdfs(resolved_root, extensions=extensions, year_range=year_range):
            if limit is not None and len(discovered) >= limit:
                break
            summary.record_discovered()
            discovered.append((year, pdf_path))

        logger.info("Discovered %d document(s) to process", len(discovered))

        if effective_workers == 1:
            for idx, (year, pdf_path) in enumerate(discovered, start=1):
                logger.info(
                    "Processing [%d/%d] | year=%s | file=%s",
                    idx,
                    len(discovered),
                    year,
                    pdf_path.name,
                )
                try:
                    was_processed, chunks = self._process_single(year, pdf_path)
                    if was_processed:
                        summary.record_processed(len(chunks))
                    else:
                        summary.record_skipped()
                except Exception:
                    summary.record_failed()
                    logger.exception("Error ingesting %s", pdf_path.name)

                if idx % log_every_n == 0:
                    logger.info(
                        "Batch progress | completed=%d/%d | processed=%d | skipped=%d | failed=%d | chunks=%d",
                        idx,
                        summary.total_discovered,
                        summary.processed,
                        summary.skipped_duplicates,
                        summary.failed,
                        summary.total_chunks,
                    )
        else:
            completed_count = 0
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                future_to_doc = {
                    executor.submit(self._process_single, year, pdf_path): (year, pdf_path)
                    for year, pdf_path in discovered
                }

                for future in as_completed(future_to_doc):
                    year, pdf_path = future_to_doc[future]
                    completed_count += 1
                    try:
                        was_processed, chunks = future.result()
                        if was_processed:
                            summary.record_processed(len(chunks))
                        else:
                            summary.record_skipped()
                    except Exception:
                        summary.record_failed()
                        logger.exception("Error ingesting %s", pdf_path.name)

                    if completed_count % log_every_n == 0:
                        logger.info(
                            "Batch progress | completed=%d/%d | processed=%d | skipped=%d | failed=%d | chunks=%d",
                            completed_count,
                            summary.total_discovered,
                            summary.processed,
                            summary.skipped_duplicates,
                            summary.failed,
                            summary.total_chunks,
                        )

        logger.info(
            "Ingestion pipeline finished | discovered=%d | processed=%d | skipped=%d | failed=%d | chunks=%d",
            summary.total_discovered,
            summary.processed,
            summary.skipped_duplicates,
            summary.failed,
            summary.total_chunks,
        )
        return summary


def main() -> None:
    """CLI entry point for running the ingestion pipeline."""
    parser = argparse.ArgumentParser(description="Run the Supreme Court Judgements ingestion pipeline.")
    parser.add_argument("--root-dir", type=str, default=None, help="Override source root directory.")
    parser.add_argument("--config", type=str, default=_DEFAULT_CONFIG_FILE, help="Config YAML filename or path.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of PDFs to process.")
    parser.add_argument("--workers", type=int, default=None, help="Number of concurrent worker threads.")
    args = parser.parse_args()

    pipeline = IngestionPipeline(
        config_path=args.config,
        max_workers=args.workers,
    )
    pipeline.run(root_dir=args.root_dir, limit=args.limit, max_workers=args.workers)


if __name__ == "__main__":
    main()
