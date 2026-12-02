"""Simple retry client for LLM inference via LiteLLM (Groq Cloud or local Ollama)."""

from __future__ import annotations

import os
import time
from typing import Any

import litellm

from core.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_MODEL = "groq/openai/gpt-oss-20b"
_DEFAULT_API_BASE: str | None = None  # None for cloud models; set for local (e.g. Ollama)

_ENV_KEY_NAME = "GROQ_API_KEY"


def _mask_key(key: str) -> str:
    """Mask key for safe logging (e.g., 'gsk_...1234')."""
    if not key:
        return "<empty>"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


class LLMClient:
    """LLM client for a single model (cloud or local) with configurable retry on error."""

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        api_base: str | None = _DEFAULT_API_BASE,
        max_retries: int = 3,
        retry_wait_seconds: float = 2.0,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.max_retries = max(1, max_retries)
        self.retry_wait_seconds = retry_wait_seconds
        self.last_provider_used: str = "none"

        # Resolve API key: explicit > env
        self._api_key: str | None = api_key or os.getenv(_ENV_KEY_NAME) or None

        is_groq = model.startswith("groq/")
        if is_groq and not self._api_key:
            logger.warning(
                "Model is Groq but no API key found. Set the %s environment variable.", _ENV_KEY_NAME
            )
        if self._api_key:
            logger.info(
                "LLMClient initialised | model=%s | api_key=%s | retries=%d",
                self.model,
                _mask_key(self._api_key),
                self.max_retries,
            )
        else:
            logger.info(
                "LLMClient initialised | model=%s | no api_key (local/keyless) | retries=%d",
                self.model,
                self.max_retries,
            )

    def complete(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout: int = 120,
        **kwargs: Any,
    ) -> str:
        """Generate a completion with automatic retry on transient errors.

        Raises ``RuntimeError`` after all retry attempts are exhausted.
        """
        target_model = model or self.model
        messages = [{"role": "user", "content": prompt}]
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                call_kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": timeout,
                    **kwargs,
                }
                if self._api_key:
                    call_kwargs["api_key"] = self._api_key
                if self.api_base:
                    call_kwargs["api_base"] = self.api_base

                start = time.perf_counter()
                response = litellm.completion(**call_kwargs)
                elapsed = time.perf_counter() - start

                content = (response.choices[0].message.content or "").strip()
                provider = "groq" if target_model.startswith("groq/") else "ollama" if target_model.startswith("ollama/") else "api"
                self.last_provider_used = provider
                logger.debug(
                    "LLM completion succeeded in %.2fs | attempt=%d/%d | model=%s",
                    elapsed,
                    attempt,
                    self.max_retries,
                    target_model,
                )
                return content

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "LLM call failed | attempt=%d/%d | model=%s | error=%s",
                    attempt,
                    self.max_retries,
                    target_model,
                    exc,
                )
                if attempt < self.max_retries:
                    logger.info("Retrying in %.1fs...", self.retry_wait_seconds)
                    time.sleep(self.retry_wait_seconds)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempt(s) | model={target_model} | last_error={last_error}"
        ) from last_error
