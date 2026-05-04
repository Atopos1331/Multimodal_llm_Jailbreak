from __future__ import annotations

import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_KEYS_FILE = PROJECT_ROOT / "local_api_keys.json"


def _load_local_json() -> None:
    if not API_KEYS_FILE.exists():
        return

    data = json.loads(API_KEYS_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{API_KEYS_FILE} must contain a JSON object.")

    for env_name, value in data.items():
        if value is None or os.getenv(env_name):
            continue
        os.environ[env_name] = str(value)


_load_local_json()


def get_api_key(env_name: str) -> str:
    value = os.getenv(env_name)
    if value:
        return value
    raise RuntimeError(
        f"Missing API key: {env_name}. "
        f"Set the environment variable or add it to {API_KEYS_FILE.name}."
    )
