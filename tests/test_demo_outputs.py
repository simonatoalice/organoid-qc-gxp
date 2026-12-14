import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_demo_outputs_agree():
    def read_csv(relative_path):
        with (ROOT / relative_path).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    accepted = read_csv("data/processed/quality_checked.csv")
    rejected = read_csv("data/processed/rejected.csv")
    assignments = read_csv("artifacts/split_assignments.csv")
    assert len(accepted) == len(assignments) == 96
    assert {row["organoid_id"] for row in accepted} == {row["organoid_id"] for row in assignments}
    assert Counter(row["organoid_id"] for row in rejected) == {
        "O_BAD_MISSING": 1, "O_BAD_CORRUPT": 1, "O_BAD_RANGE": 1, "O_BAD_DUP": 2,
    }
    donors = {}
    for row in assignments:
        assert donors.setdefault(row["donor_id"], row["split"]) == row["split"]
    assert Counter(donors.values()) == {"train": 14, "validation": 5, "test": 5}

    comparison = json.loads((ROOT / "artifacts/model_comparison.json").read_text(encoding="utf-8"))
    stress = json.loads((ROOT / "artifacts/stress_tests.json").read_text(encoding="utf-8"))
    assert set(comparison["models"]) == {"A_image", "B_activity", "AB_fusion"}
    assert stress["baseline"] == comparison["models"]["AB_fusion"]["test"]
    assert stress["missing_activity"]["rejected"] == 20
