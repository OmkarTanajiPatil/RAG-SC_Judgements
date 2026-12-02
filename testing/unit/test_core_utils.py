"""Unit tests for core.utils."""

from __future__ import annotations

from pathlib import Path

from core.utils import read_yaml_config, read_yaml_file


def test_read_yaml_config_loads_existing_config() -> None:
    cfg = read_yaml_config("ingestion_config.yaml")

    assert isinstance(cfg, dict)
    assert cfg["chunking"]["overlap_percentage"] == 25
    assert cfg["chunking"]["chunks_per_page"] == 3


def test_read_yaml_config_accepts_config_prefix_and_absolute_path(tmp_path: Path) -> None:
    prefixed = read_yaml_config("config/db_urls.yaml")
    assert "pg_url" in prefixed

    custom_file = tmp_path / "sample.yaml"
    custom_file.write_text("key: value\n", encoding="utf-8")
    assert read_yaml_config(str(custom_file)) == {"key": "value"}


def test_read_yaml_config_missing_and_empty_return_empty_dict(tmp_path: Path) -> None:
    assert read_yaml_config(str(tmp_path / "does_not_exist.yaml")) == {}

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    assert read_yaml_config(str(empty_file)) == {}


def test_read_yaml_file_alias_matches_read_yaml_config() -> None:
    assert read_yaml_file is read_yaml_config
