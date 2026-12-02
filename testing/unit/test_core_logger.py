"""Unit tests for core.logger."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from core import logger as core_logger


def _reset_app_logger() -> None:
    app_logger = logging.getLogger(core_logger._LOGGER_NAME)
    for handler in list(app_logger.handlers):
        app_logger.removeHandler(handler)
        handler.close()


def test_configure_logging_is_idempotent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _reset_app_logger()
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("LOG_CONSOLE", "true")

    first = core_logger.configure_logging()
    handler_count = len(first.handlers)
    second = core_logger.configure_logging()

    assert first is second
    assert len(second.handlers) == handler_count == 2
    assert (tmp_path / "application.log").exists()
    _reset_app_logger()


def test_configure_logging_disables_console_when_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_app_logger()
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_CONSOLE", "false")

    configured = core_logger.configure_logging()
    assert len(configured.handlers) == 1
    assert isinstance(configured.handlers[0], logging.handlers.RotatingFileHandler)
    _reset_app_logger()


def test_configure_logging_invalid_level_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_app_logger()
    monkeypatch.setenv("LOG_LEVEL", "NOT_A_REAL_LEVEL")

    with pytest.raises(TypeError, match="LOG_LEVEL must be a valid logging level"):
        core_logger.configure_logging()


def test_get_logger_returns_base_and_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _reset_app_logger()
    monkeypatch.setenv("LOG_DIR", str(tmp_path))

    base = core_logger.get_logger()
    child = core_logger.get_logger("ingestion.test")

    assert base.name == core_logger._LOGGER_NAME
    assert child.name == f"{core_logger._LOGGER_NAME}.ingestion.test"
    _reset_app_logger()
