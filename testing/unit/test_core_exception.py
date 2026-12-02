"""Unit tests for core.exception."""

from __future__ import annotations

from core.exception import CustomException, from_current_exception


def test_custom_exception_without_error_detail() -> None:
    exc = CustomException("Simple failure")

    assert exc.message == "Simple failure"
    assert exc.file_name is None
    assert exc.line_number is None
    assert exc.original_exception is None
    assert str(exc) == "Simple failure"


def test_from_current_exception_captures_traceback_location() -> None:
    try:
        1 / 0
    except ZeroDivisionError:
        wrapped = from_current_exception("Division failed")

    assert isinstance(wrapped, CustomException)
    assert wrapped.message == "Division failed"
    assert wrapped.file_name is not None
    assert wrapped.file_name.endswith("test_core_exception.py")
    assert wrapped.line_number is not None
    assert isinstance(wrapped.original_exception, ZeroDivisionError)
    assert "Division failed (" in str(wrapped)
