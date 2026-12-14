"""Explain and stress-test the saved fusion model on synthetic held-out inputs."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

import torch

from .common import ACTIVITY_FEATURES, FEATURES, load_config
from .modeling import TinyMLP, _metrics, _write_json, load_partitions, plt
from .qc import qc_reasons


def load_fusion(model_dir: Path) -> tuple[TinyMLP, dict]:
    preprocessing = json.loads((model_dir / "preprocess.json").read_text(encoding="utf-8"))
    model = TinyMLP(len(preprocessing["features"]), preprocessing["hidden_dim"])
    model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval(), preprocessing


def permutation_importance(model, inputs, labels, features, baseline_f1, seed, repeats=30) -> list[dict]:
    rng = torch.Generator().manual_seed(seed)
    orders = [torch.randperm(len(inputs), generator=rng) for _ in range(repeats)]
    rows = []
    for column, feature in enumerate(features):
        drops = []
        for order in orders:
            perturbed = inputs.clone()
            perturbed[:, column] = inputs[order, column]
            drops.append(baseline_f1 - _metrics(model, perturbed, labels)["f1"])
        rows.append({"feature": feature, "delta_f1_mean": mean(drops), "delta_f1_std": pstdev(drops)})
    return sorted(rows, key=lambda row: row["delta_f1_mean"], reverse=True)


def _missing_activity(test_rows, qc_config) -> dict:
    reasons = []
    for row in test_rows:
        request = row._asdict() | dict.fromkeys(ACTIVITY_FEATURES, None) | {
            "activity_missing": True, "duplicate_id": False, "image_error": "",
            "synthetic_label": str(row.synthetic_label),
        }
        reasons.append(qc_reasons(request, qc_config))
    if any("missing_modality" not in issues for issues in reasons):
        raise RuntimeError("QC did not reject missing activity")
    return {"decision": "reject_without_prediction", "reason": "missing_modality", "rejected": len(reasons)}


def main() -> None:
    torch.set_num_threads(1)
    config = load_config()
    artifacts = Path("artifacts")
    model_dir = artifacts / "models" / "AB_fusion"
    accepted = Path("data/processed/quality_checked.csv")
    assignments = artifacts / "split_assignments.csv"
    comparison = artifacts / "model_comparison.json"
    inputs_to_hash = {
        "accepted_sha256": accepted, "split_sha256": assignments,
        "weights_sha256": model_dir / "weights.pt", "preprocess_sha256": model_dir / "preprocess.json",
        "comparison_sha256": comparison,
    }
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in inputs_to_hash.items()}
    training = json.loads(comparison.read_text(encoding="utf-8"))
    if any(hashes[key] != training[key] for key in ("accepted_sha256", "split_sha256")):
        raise ValueError("Training inputs changed since S05. Re-run modeling before evaluation")

    test_rows = load_partitions(accepted, assignments)["test"]
    model, metadata = load_fusion(model_dir)
    features = tuple(metadata["features"])
    if features != FEATURES or metadata["threshold"] != 0.5 or metadata["seed"] != training["seed"]:
        raise ValueError("Unexpected fusion preprocessing contract")
    x = torch.tensor([[getattr(row, name) for name in features] for row in test_rows], dtype=torch.float32)
    x = (x - torch.tensor(metadata["mean"])) / torch.tensor(metadata["std"])
    y = torch.tensor([row.synthetic_label for row in test_rows])
    baseline = _metrics(model, x, y)
    if baseline != training["models"]["AB_fusion"]["test"]:
        raise ValueError("Reloaded fusion checkpoint does not match the S05 test report")

    seed = training["seed"]
    repeats = 30
    importance = permutation_importance(model, x, y, features, baseline["f1"], seed, repeats)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed + 77)) * 0.35
    shifted = x.clone()
    shifted[:, features.index("mean_intensity")] += 0.8
    stress = {
        "baseline": baseline,
        "noise_0_35_sd": _metrics(model, x + noise, y),
        "intensity_shift_0_8_sd": _metrics(model, shifted, y),
        "missing_activity": _missing_activity(test_rows, config["qc"]),
        "scope": "Synthetic held-out test inputs",
    }
    with (artifacts / "feature_importance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "delta_f1_mean", "delta_f1_std"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(importance)
    fig, axis = plt.subplots()
    axis.barh([row["feature"] for row in importance], [row["delta_f1_mean"] for row in importance],
              xerr=[row["delta_f1_std"] for row in importance])
    axis.invert_yaxis()
    axis.set_xlabel("Baseline F1 − permuted F1 (mean ± SD)")
    fig.savefig(artifacts / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    _write_json(artifacts / "stress_tests.json", stress)
    _write_json(artifacts / "evaluation_manifest.json", {
        "model": "AB_fusion", "split": "test", "samples": len(test_rows), "seed": seed,
        "permutation_repeats": repeats, "noise_seed": seed + 77, "noise_sd": 0.35,
        "intensity_shift_sd": 0.8, "torch_version": str(torch.__version__), **hashes,
    })
    print(f"Evaluated AB_fusion on {len(test_rows)} synthetic test organoids")
    print(f"F1: {baseline['f1']:.3f} baseline, {stress['noise_0_35_sd']['f1']:.3f} noise, "
          f"{stress['intensity_shift_0_8_sd']['f1']:.3f} intensity shift")
    print(f"Missing activity: {stress['missing_activity']['rejected']} rejected by QC")


if __name__ == "__main__":
    main()
