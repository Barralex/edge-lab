import json
import os
from pathlib import Path

CONFIG_DIR = Path(os.path.expanduser("~/.config/edge-vision-lab"))
SETTINGS_FILE = CONFIG_DIR / "settings.json"

DEFAULT_CONF_THRESHOLD = 0.5
DEFAULT_MODEL_NAME = "yolov8n.pt"


def _load() -> dict:
    if not SETTINGS_FILE.exists():
        return {}
    try:
        data = json.loads(SETTINGS_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2) + "\n")


def get_conf_threshold() -> float:
    value = _load().get("conf_threshold", DEFAULT_CONF_THRESHOLD)
    try:
        return float(value)
    except (TypeError, ValueError):
        return DEFAULT_CONF_THRESHOLD


def set_conf_threshold(value: float) -> None:
    data = _load()
    data["conf_threshold"] = float(value)
    _save(data)


def get_model_name() -> str:
    value = _load().get("model_name", DEFAULT_MODEL_NAME)
    return str(value) if value else DEFAULT_MODEL_NAME


def set_model_name(name: str) -> None:
    data = _load()
    data["model_name"] = str(name)
    _save(data)
