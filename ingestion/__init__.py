"""Document ingestion package for Supreme Court judgements."""

from ingestion.checkpoint import CheckpointManager
from ingestion.chunker import chunk_pages
from ingestion.db import PostgresRepository
from ingestion.llm_client import LLMClient
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.models import (
    DocumentChunk,
    DocumentRecord,
    ExtractedDocument,
    IngestionStatus,
    JudgementMetadata,
    PageContent,
)
from ingestion.pdf_reader import compute_file_hash, discover_pdfs, extract_pdf
from ingestion.pipeline import IngestionPipeline, IngestionSummary
from ingestion.purge import purge_system_data

__all__ = [
    "CheckpointManager",
    "DocumentChunk",
    "DocumentRecord",
    "ExtractedDocument",
    "IngestionPipeline",
    "IngestionStatus",
    "IngestionSummary",
    "JudgementMetadata",
    "LLMClient",
    "MetadataExtractor",
    "PageContent",
    "PostgresRepository",
    "RobustGroqClient",
    "chunk_pages",
    "compute_file_hash",
    "discover_pdfs",
    "extract_pdf",
    "purge_system_data",
]
