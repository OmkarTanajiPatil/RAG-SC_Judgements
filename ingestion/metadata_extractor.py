"""LLM-powered metadata extraction using LiteLLM, Jinja2, Pydantic, and Tenacity."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from pydantic import ValidationError

from core.logger import get_logger
from ingestion.llm_client import LLMClient
from ingestion.models import ExtractedDocument, JudgementMetadata

logger = get_logger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_DEFAULT_TEMPLATE = "extract_metadata.j2"

_DATE_PATTERNS = (
    re.compile(r"\bon\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})", re.IGNORECASE),
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"),
)
_CITATION_PATTERN = re.compile(
    r"\b(?:\d{4}\s+INSC\s+\d+|\(\d{4}\)\s+\d+\s+SCC\s+\d+|AIR\s+\d{4}\s+SC\s+\d+|\d{4}\s+SCR\s+(?:\(\d+\)\s+)?\d+)\b"
)
_CASE_NO_PATTERN = re.compile(
    r"\b((?:SLP|WRIT PETITION|CRIMINAL APPEAL|CIVIL APPEAL|REVIEW PETITION)[^\n]{0,80}?OF\s+\d{4})",
    re.IGNORECASE,
)


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around an LLM JSON response and extract JSON content."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1].strip()

    return cleaned


def _parse_date_string(raw_date: str) -> Any:
    """Try common Indian judgement date formats and return a ``date`` or ``None``."""
    normalized = raw_date.replace(",", "").strip()
    for fmt in ("%d %B %Y", "%d %b %Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(normalized, fmt).date()
        except ValueError:
            continue
    return None



class MetadataExtractor:
    """Extract structured ``JudgementMetadata`` from PDF pages via LiteLLM."""

    def __init__(self, llm_config: dict[str, Any], retry_config: dict[str, Any] | None = None) -> None:
        self.model: str = llm_config.get("model", "ollama/llama3.1:8b")
        self.api_base: str | None = llm_config.get("api_base", None)
        self.temperature: float = float(llm_config.get("temperature", 0.1))
        self.max_tokens: int = int(llm_config.get("max_tokens", 2048))
        self.timeout: int = int(llm_config.get("timeout", 120))
        self.extraction_pages: int = int(llm_config.get("extraction_pages", 2))
        self.include_last_page: bool = bool(llm_config.get("include_last_page", True))
        self.enable_regex_fallback: bool = bool(llm_config.get("enable_regex_fallback", False))

        retry_cfg = retry_config or {}
        max_retries: int = int(retry_cfg.get("max_attempts", 3))
        retry_wait: float = float(retry_cfg.get("wait_min", 2))

        self.max_retries: int = max(1, max_retries)
        self.retry_wait_seconds: float = retry_wait

        self._llm_client = LLMClient(
            model=self.model,
            api_base=self.api_base,
            max_retries=self.max_retries,
            retry_wait_seconds=self.retry_wait_seconds,
        )

        env = Environment(
            loader=FileSystemLoader(str(_PROMPTS_DIR)),
            autoescape=False,
        )
        self._template = env.get_template(_DEFAULT_TEMPLATE)

    def _build_context_text(self, document: ExtractedDocument) -> str:
        """Select leading pages plus optional last page for prompt context."""
        if not document.pages:
            return ""

        selected = list(document.pages[: self.extraction_pages])
        if self.include_last_page and len(document.pages) > self.extraction_pages:
            selected.append(document.pages[-1])

        sections = [f"--- Page {page.page_number} ---\n{page.text}" for page in selected]
        return "\n\n".join(sections)

    def _call_llm(self, prompt: str) -> str:
        """Invoke LLMClient (handles retries internally)."""
        return self._llm_client.complete(
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )

    def _regex_fallback(self, document: ExtractedDocument) -> JudgementMetadata:
        """Extract basic metadata with regex when the LLM is unavailable or fails."""
        logger.warning("Falling back to regex metadata extraction for %s", document.filename)
        sample_text = self._build_context_text(document)

        parsed_date = None
        for pattern in _DATE_PATTERNS:
            match = pattern.search(sample_text) or pattern.search(document.filename.replace("_", " "))
            if match:
                parsed_date = _parse_date_string(match.group(1))
                if parsed_date is not None:
                    break

        citations = sorted(set(_CITATION_PATTERN.findall(sample_text)))
        case_match = _CASE_NO_PATTERN.search(sample_text)
        case_number = case_match.group(1).strip() if case_match else None

        petitioner: list[str] = []
        respondent: list[str] = []
        stem = Path(document.filename).stem.replace("_", " ")
        if " vs " in stem.lower():
            parts = re.split(r"\s+vs\.?\s+", stem, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                petitioner = [parts[0].strip()]
                resp_part = re.split(r"\s+on\s+\d", parts[1], maxsplit=1, flags=re.IGNORECASE)[0]
                respondent = [resp_part.strip()]

        return JudgementMetadata(
            year=document.year_from_path or (parsed_date.year if parsed_date else None),
            petitioner=petitioner,
            respondent=respondent,
            date_of_judgement=parsed_date,
            citations=citations,
            case_number=case_number,
        )

    def extract(self, document: ExtractedDocument) -> JudgementMetadata | None:
        """Extract and validate ``JudgementMetadata`` for ``document``.

        Retries LLM generation up to ``max_retries`` times if the model returns
        a response that does not follow valid JSON structure or schema.
        If all retries fail and regex fallback is disabled, returns ``None``
        so the caller can skip the document.
        """
        context_text = self._build_context_text(document)
        prompt = self._template.render(
            num_pages=min(self.extraction_pages, document.total_pages),
            include_last_page=self.include_last_page,
            document_text=context_text,
        )

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                raw_response = self._call_llm(prompt)
                cleaned_json = _strip_json_fences(raw_response)
                payload = json.loads(cleaned_json)
                print(payload)
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected a JSON object (dict), got {type(payload).__name__}")
                metadata = JudgementMetadata.model_validate(payload)

                if metadata.year is None and document.year_from_path is not None:
                    metadata.year = document.year_from_path

                return metadata

            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Attempt %d/%d: Invalid JSON structure/metadata returned for '%s': %s",
                    attempt,
                    self.max_retries,
                    document.filename,
                    exc,
                )
                if attempt < self.max_retries and self.retry_wait_seconds > 0:
                    time.sleep(self.retry_wait_seconds)

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Attempt %d/%d: LLM extraction call failed for '%s': %s",
                    attempt,
                    self.max_retries,
                    document.filename,
                    exc,
                )
                if attempt < self.max_retries and self.retry_wait_seconds > 0:
                    time.sleep(self.retry_wait_seconds)

        logger.error(
            "Failed to extract valid JSON metadata for '%s' after %d attempts: %s",
            document.filename,
            self.max_retries,
            last_error,
        )

        if self.enable_regex_fallback:
            return self._regex_fallback(document)

        return None

    @property
    def last_provider_used(self) -> str:
        return self._llm_client.last_provider_used
