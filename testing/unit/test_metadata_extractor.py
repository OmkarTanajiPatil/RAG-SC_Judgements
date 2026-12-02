"""Unit tests for ingestion.metadata_extractor."""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from ingestion.metadata_extractor import MetadataExtractor
from ingestion.models import ExtractedDocument


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _llm_client_complete_returning(text: str):
    """Return a mock that replaces LLMClient.complete with a fixed response."""
    return MagicMock(return_value=text)


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------

def test_build_context_text_includes_first_pages_and_last_page(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor({"extraction_pages": 1, "include_last_page": True})
    context = extractor._build_context_text(sample_extracted_doc)

    assert "--- Page 1 ---" in context
    assert "--- Page 2 ---" not in context
    assert "--- Page 3 ---" in context


def test_build_context_text_no_last_page_when_disabled(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor({"extraction_pages": 2, "include_last_page": False})
    context = extractor._build_context_text(sample_extracted_doc)

    assert "--- Page 1 ---" in context
    assert "--- Page 2 ---" in context
    assert "--- Page 3 ---" not in context


def test_build_context_text_empty_doc() -> None:
    from ingestion.models import ExtractedDocument
    from pathlib import Path
    doc = ExtractedDocument(
        filename="empty.pdf",
        file_path=Path("empty.pdf"),
        file_hash="b" * 64,
        file_type="PDF",
        file_size=0,
        year_from_path=None,
        total_pages=0,
        pages=[],
    )
    extractor = MetadataExtractor({})
    assert extractor._build_context_text(doc) == ""


# ---------------------------------------------------------------------------
# Successful extraction
# ---------------------------------------------------------------------------

def test_extract_strips_markdown_fences_and_validates(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    payload = {
        "year": None,
        "petitioner": ["A. John Kennedy"],
        "respondent": ["State of Tamil Nadu"],
        "date_of_judgement": "2025-03-24",
        "bench": ["Vikram Nath, J."],
        "citations": ["2025 INSC 443"],
        "citator_info": [],
        "acts": ["Wild Life (Protection) Act, 1972"],
        "headnote": "Forest conservation.",
        "case_number": "SLP(CIVIL) NO. 999 OF 2025",
        "outcome": "Appeal Allowed",
        "advocates_petitioner": [],
        "advocates_respondent": [],
        "court": "Supreme Court of India",
        "jurisdiction": "Civil Appellate",
    }
    fenced = f"```json\n{json.dumps(payload)}\n```"

    extractor = MetadataExtractor({"model": "ollama/llama3.1:8b"}, {"max_attempts": 1})
    extractor._llm_client.complete = _llm_client_complete_returning(fenced)

    meta = extractor.extract(sample_extracted_doc)

    # year=None from LLM should fall back to year_from_path (2025)
    assert meta.year == 2025
    assert meta.petitioner == ["A. John Kennedy"]
    assert meta.date_of_judgement == date(2025, 3, 24)
    assert meta.outcome == "Appeal Allowed"


def test_extract_ollama_model_wires_llm_client(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    """LLMClient is always used regardless of model prefix."""
    payload = json.dumps({"year": 2025, "petitioner": ["Test Party"]})

    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b", "api_base": "http://localhost:11434"},
        {"max_attempts": 1},
    )
    assert extractor._llm_client is not None
    assert extractor._llm_client.model == "ollama/llama3.1:8b"
    assert extractor._llm_client.api_base == "http://localhost:11434"

    extractor._llm_client.complete = _llm_client_complete_returning(payload)
    meta = extractor.extract(sample_extracted_doc)
    assert meta.petitioner == ["Test Party"]


def test_extract_groq_model_wires_llm_client(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    """Groq model also goes through LLMClient (no special groq_client anymore)."""
    payload = {
        "year": 1950,
        "petitioner": ["Abdulla Ahmed"],
        "respondent": ["Animendra Kissen Mitter"],
        "date_of_judgement": "14-03-1950",
        "bench": ["Kania, Hiralal J. (CJ)"],
        "citations": ["1950 AIR 15"],
        "citator_info": [],
        "acts": ["Contract Act"],
        "headnote": "Estate broker commission.",
        "case_number": None,
        "outcome": None,
        "advocates_petitioner": [],
        "advocates_respondent": [],
        "court": "Supreme Court of India",
        "jurisdiction": "Civil Appellate",
    }
    extractor = MetadataExtractor(
        {"model": "groq/openai/gpt-oss-20b"},
        {"max_attempts": 1},
    )
    assert extractor._llm_client.model == "groq/openai/gpt-oss-20b"

    extractor._llm_client.complete = _llm_client_complete_returning(json.dumps(payload))
    meta = extractor.extract(sample_extracted_doc)

    assert meta.year == 1950
    assert meta.petitioner == ["Abdulla Ahmed"]
    assert meta.respondent == ["Animendra Kissen Mitter"]
    assert meta.date_of_judgement == date(1950, 3, 14)
    assert meta.bench == ["Kania, Hiralal J. (CJ)"]


# ---------------------------------------------------------------------------
# Retry behaviour (delegated to LLMClient — test at extractor level)
# ---------------------------------------------------------------------------

def test_extract_retries_and_succeeds(sample_extracted_doc: ExtractedDocument) -> None:
    """Retry lives inside LLMClient; here we verify that when LLMClient ultimately
    succeeds (after internal retries) the extractor parses the result correctly.
    We test this by patching litellm so that LLMClient's real retry loop is exercised."""
    valid_json = json.dumps({"year": 2025, "petitioner": ["Petitioner A"]})

    # Use real LLMClient with max_retries=2 and no sleep
    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b"},
        {"max_attempts": 2, "wait_min": 0},
    )
    extractor._llm_client.retry_wait_seconds = 0  # no actual sleep in tests

    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content=valid_json))]

    with patch(
        "ingestion.llm_client.litellm.completion",
        side_effect=[RuntimeError("transient timeout"), mock_resp],
    ) as mock_comp:
        meta = extractor.extract(sample_extracted_doc)

    assert mock_comp.call_count == 2
    assert meta.petitioner == ["Petitioner A"]


# ---------------------------------------------------------------------------
# JSON / validation error paths and retries
# ---------------------------------------------------------------------------

def test_extract_retries_on_invalid_json_then_succeeds(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    valid_payload = json.dumps({"year": 2025, "petitioner": ["Party B"]})
    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b", "enable_regex_fallback": False},
        {"max_attempts": 3, "wait_min": 0},
    )
    mock_complete = MagicMock(side_effect=["Not JSON", "Still {bad json", valid_payload])
    extractor._llm_client.complete = mock_complete

    meta = extractor.extract(sample_extracted_doc)

    assert meta is not None
    assert meta.petitioner == ["Party B"]
    assert mock_complete.call_count == 3


def test_extract_returns_none_when_regex_fallback_disabled_bad_json(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b", "enable_regex_fallback": False},
        {"max_attempts": 3, "wait_min": 0},
    )
    mock_complete = MagicMock(return_value="not valid json")
    extractor._llm_client.complete = mock_complete

    meta = extractor.extract(sample_extracted_doc)

    assert meta is None
    assert mock_complete.call_count == 3


def test_extract_returns_none_on_llm_error_when_regex_fallback_disabled(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b", "enable_regex_fallback": False},
        {"max_attempts": 3, "wait_min": 0},
    )
    mock_complete = MagicMock(side_effect=RuntimeError("model unavailable"))
    extractor._llm_client.complete = mock_complete

    meta = extractor.extract(sample_extracted_doc)

    assert meta is None
    assert mock_complete.call_count == 3


def test_extract_falls_back_to_regex_when_enabled(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor(
        {"model": "ollama/llama3.1:8b", "enable_regex_fallback": True},
        {"max_attempts": 3, "wait_min": 0},
    )
    mock_complete = MagicMock(return_value="not valid json")
    extractor._llm_client.complete = mock_complete

    meta = extractor.extract(sample_extracted_doc)

    assert meta is not None
    assert meta.year == 2025
    assert "2025 INSC 443" in meta.citations
    assert meta.petitioner == ["Sample"]
    assert meta.respondent == ["State"]
    assert meta.date_of_judgement == date(2025, 3, 24)
    assert mock_complete.call_count == 3


# ---------------------------------------------------------------------------
# last_provider_used
# ---------------------------------------------------------------------------

def test_last_provider_used_delegates_to_llm_client(
    sample_extracted_doc: ExtractedDocument,
) -> None:
    extractor = MetadataExtractor({"model": "groq/openai/gpt-oss-20b"}, {"max_attempts": 1})
    extractor._llm_client.complete = _llm_client_complete_returning('{"year": 2025}')
    extractor._llm_client.last_provider_used = "groq"

    assert extractor.last_provider_used == "groq"
