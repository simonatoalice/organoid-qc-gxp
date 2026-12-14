"""Serve the synthetic fusion classifier from already extracted features."""

import os
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .common import FEATURES, load_config
from .modeling import load_fusion
from .qc import qc_reasons


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Imaging(InputModel):
    area_fraction: FiniteFloat
    mean_intensity: FiniteFloat
    contrast: FiniteFloat


class Activity(InputModel):
    firing_rate_hz: FiniteFloat
    burst_rate_min: FiniteFloat
    calcium_events_min: FiniteFloat


class SampleIn(InputModel):
    organoid_id: str = Field(min_length=1, max_length=64)
    donor_id: str = Field(min_length=1, max_length=64)
    imaging: Imaging | None = None
    activity: Activity | None = None


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="Organoid Portfolio | Synthetic Demo")
    model_dir = root / "artifacts/models/AB_fusion"

    @lru_cache(maxsize=1)
    def get_model():
        model, metadata = load_fusion(model_dir)
        if tuple(metadata["features"]) != FEATURES or metadata["threshold"] != 0.5:
            raise ValueError("Invalid fusion checkpoint contract")
        mean = torch.tensor(metadata["mean"], dtype=torch.float32)
        std = torch.tensor(metadata["std"], dtype=torch.float32)
        shape = (len(FEATURES),)
        if (mean.shape != shape or std.shape != shape or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or not (std > 0).all()):
            raise ValueError("Invalid fusion preprocessing statistics")
        return model, mean, std

    def require_model():
        try:
            return get_model()
        except (OSError, EOFError, ValueError, RuntimeError, TypeError, KeyError, UnpicklingError) as exc:
            raise HTTPException(503, "Fusion model unavailable") from exc

    @app.get("/health")
    def health() -> dict:
        try:
            require_model()
        except HTTPException:
            return {"status": "model_unavailable", "model_ready": False, "synthetic_demo_only": True}
        return {"status": "ok", "model_ready": True, "synthetic_demo_only": True}

    @app.post("/predict")
    def predict(sample: SampleIn) -> dict:
        response = {"organoid_id": sample.organoid_id, "synthetic_demo_only": True}
        if sample.imaging is None or sample.activity is None:
            reasons = ["missing_modality"]
        else:
            features = sample.imaging.model_dump() | sample.activity.model_dump()
            row = features | {
                "organoid_id": sample.organoid_id, "donor_id": sample.donor_id,
                "image_id": sample.organoid_id, "synthetic_label": "0", "image_error": "",
                "duplicate_id": False, "activity_missing": False,
            }
            reasons = qc_reasons(row, load_config(root / "config.json")["qc"])
        if reasons:
            return response | {"status": "rejected", "qc_pass": False, "qc_issues": reasons, "prediction": None}

        model, mean, std = require_model()
        x = torch.tensor([[features[name] for name in FEATURES]], dtype=torch.float32)
        with torch.inference_mode():
            probability = model((x - mean) / std).sigmoid().item()
        return response | {
            "status": "accepted", "qc_pass": True, "qc_issues": [],
            "prediction": {"synthetic_label": int(probability >= 0.5), "probability": probability},
        }

    return app


app = create_app(Path(os.environ.get("ORGANOID_ROOT", ".")).resolve())
