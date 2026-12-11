import json
from pathlib import Path


def load_config(path: str | Path = "config.json") -> dict:
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)