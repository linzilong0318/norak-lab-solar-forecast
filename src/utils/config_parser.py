from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(config_path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
