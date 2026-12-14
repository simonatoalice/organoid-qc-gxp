import asyncio
import csv
import json
from pathlib import Path

import httpx
import pytest

from organoid_portfolio.api import create_app
from organoid_portfolio.common import ACTIVITY_FEATURES, IMAGE_FEATURES


ROOT = Path(__file__).resolve().parents[1]


def request(app, method, path, **kwargs):
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


@pytest.fixture
def sample():
    with (ROOT / "data/processed/quality_checked.csv").open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    return {
        "organoid_id": row["organoid_id"], "donor_id": row["donor_id"],
        "imaging": {name: float(row[name]) for name in IMAGE_FEATURES},
        "activity": {name: float(row[name]) for name in ACTIVITY_FEATURES},
    }


def test_health_and_prediction(sample):
    app = create_app(ROOT)
    assert request(app, "GET", "/health").json() == {
        "status": "ok", "model_ready": True, "synthetic_demo_only": True,
    }
    response = request(app, "POST", "/predict", json=sample)
    assert response.status_code == 200
    result = response.json()
    assert result["organoid_id"] == sample["organoid_id"]
    assert result["synthetic_demo_only"] and result["qc_pass"] and not result["qc_issues"]
    prediction = result["prediction"]
    assert 0.0 <= prediction["probability"] <= 1.0
    assert prediction["synthetic_label"] == int(prediction["probability"] >= 0.5)


def test_missing_activity_is_rejected_without_model(tmp_path, sample):
    del sample["activity"]
    response = request(create_app(tmp_path), "POST", "/predict", json=sample)
    assert response.status_code == 200
    assert response.json()["qc_issues"] == ["missing_modality"]
    assert response.json()["prediction"] is None


def test_out_of_range_activity_is_rejected(sample):
    sample["activity"]["firing_rate_hz"] = -2.0
    response = request(create_app(ROOT), "POST", "/predict", json=sample)
    assert response.status_code == 200
    assert response.json()["qc_issues"] == ["out_of_range_firing_rate_hz"]
    assert response.json()["prediction"] is None


def test_invalid_schema_returns_422(sample):
    sample["imaging"]["area_fraction"] = "NaN"
    response = request(create_app(ROOT), "POST", "/predict", json=sample)
    assert response.status_code == 422


@pytest.mark.parametrize("corrupt", [False, True])
def test_unavailable_checkpoint_returns_503(tmp_path, sample, corrupt):
    (tmp_path / "config.json").write_bytes((ROOT / "config.json").read_bytes())
    if corrupt:
        model_dir = tmp_path / "artifacts/models/AB_fusion"
        model_dir.mkdir(parents=True)
        (model_dir / "preprocess.json").write_text(json.dumps({
            "features": [*IMAGE_FEATURES, *ACTIVITY_FEATURES], "hidden_dim": 16,
        }))
        (model_dir / "weights.pt").write_bytes(b"corrupt checkpoint")
    app = create_app(tmp_path)
    assert request(app, "GET", "/health").json()["model_ready"] is False
    assert request(app, "POST", "/predict", json=sample).status_code == 503
