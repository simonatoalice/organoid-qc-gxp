import json
from pathlib import Path

IMAGE_FEATURES = ("area_fraction", "mean_intensity", "contrast")
ACTIVITY_FEATURES = ("firing_rate_hz", "burst_rate_min", "calcium_events_min")
FEATURES = IMAGE_FEATURES + ACTIVITY_FEATURES


def load_config(path: str | Path = "config.json") -> dict:
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)
