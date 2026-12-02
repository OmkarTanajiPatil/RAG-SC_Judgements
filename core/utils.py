from pathlib import Path
from typing import Any

import yaml


def read_yaml_config(filename: str) -> dict[str, Any]:
	"""Read and return a YAML configuration from the project's config folder or path."""
	path = Path(filename)
	if not path.is_absolute():
		project_root = Path(__file__).resolve().parent.parent
		if path.parts and path.parts[0] == "config":
			config_path = project_root / path
		else:
			config_path = project_root / "config" / path
	else:
		config_path = path

	if not config_path.exists():
		return {}

	with config_path.open("r", encoding="utf-8") as file:
		config = yaml.safe_load(file)

	return config or {}


# Alias for backwards compatibility
read_yaml_file = read_yaml_config
