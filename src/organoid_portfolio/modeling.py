"""Compare three classifiers on the frozen synthetic donor split."""

import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import ACTIVITY_FEATURES, FEATURES, IMAGE_FEATURES, load_config
from .pipeline import AcceptedOrganoid, read_accepted

matplotlib.use("Agg")
from matplotlib import pyplot as plt


VARIANTS = {"A_image": IMAGE_FEATURES, "B_activity": ACTIVITY_FEATURES, "AB_fusion": FEATURES}
SPLITS = ("train", "validation", "test")


class TinyMLP(nn.Sequential):
    def __init__(self, feature_count: int, hidden_dim: int):
        super().__init__(nn.Linear(feature_count, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs).squeeze(-1)


def load_fusion(model_dir: Path) -> tuple[TinyMLP, dict]:
    preprocessing = json.loads((model_dir / "preprocess.json").read_text(encoding="utf-8"))
    model = TinyMLP(len(preprocessing["features"]), preprocessing["hidden_dim"])
    model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval(), preprocessing


def load_partitions(accepted_path: Path, assignments_path: Path) -> dict[str, list[AcceptedOrganoid]]:
    rows = read_accepted(accepted_path)
    accepted = {row.organoid_id: row for row in rows}
    if len(accepted) != len(rows):
        raise ValueError("Accepted data contains duplicate organoid IDs")
    with assignments_path.open(encoding="utf-8", newline="") as handle:
        assignments = list(csv.DictReader(handle))
    ids = {row["organoid_id"] for row in assignments}
    if ids != accepted.keys() or len(ids) != len(assignments):
        raise ValueError("Split assignments must cover every accepted organoid exactly once")

    partitions = {name: [] for name in SPLITS}
    donor_splits = defaultdict(set)
    for assignment in assignments:
        row = accepted[assignment["organoid_id"]]
        split = assignment["split"]
        if (split not in partitions or assignment["donor_id"] != row.donor_id
                or assignment["synthetic_label"] != str(row.synthetic_label)):
            raise ValueError(f"Invalid or stale split assignment for {row.organoid_id}")
        partitions[split].append(row)
        donor_splits[row.donor_id].add(split)

    if any(len(splits) != 1 for splits in donor_splits.values()):
        raise ValueError("Donor leakage across splits")
    for name, rows in partitions.items():
        if {row.synthetic_label for row in rows} != {0, 1}:
            raise ValueError(f"The {name} split must contain both classes")
    return partitions


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _metrics(model: TinyMLP, inputs: torch.Tensor, labels: torch.Tensor) -> dict:
    with torch.inference_mode():
        probabilities = model(inputs).sigmoid().tolist()
    truth = labels.int().tolist()
    predicted = [int(value >= 0.5) for value in probabilities]
    return {
        "samples": len(truth),
        "accuracy": accuracy_score(truth, predicted),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "auroc": roc_auc_score(truth, probabilities),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
    }


def train_one(partitions: dict, features: tuple[str, ...], output: Path, seed: int, options: dict) -> dict:
    torch.manual_seed(seed)
    tensors = {
        name: (
            torch.tensor([[getattr(row, feature) for feature in features] for row in rows], dtype=torch.float32),
            torch.tensor([row.synthetic_label for row in rows], dtype=torch.float32),
        )
        for name, rows in partitions.items()
    }
    inputs, labels = tensors["train"]
    mean = inputs.mean(dim=0)
    std = inputs.std(dim=0, correction=0)
    std = torch.where(std < 1e-7, 1.0, std)
    tensors = {name: ((x - mean) / std, y) for name, (x, y) in tensors.items()}
    train_x, train_y = tensors["train"]
    val_x, val_y = tensors["validation"]

    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=options["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    model = TinyMLP(len(features), options["hidden_dim"])
    positives = labels.sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(labels) - positives) / positives)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"])
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        training_loss = 0.0
        for batch, target in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), target)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(batch)

        model.eval()
        with torch.inference_mode():
            validation_loss = criterion(model(val_x), val_y).item()
        history.append((epoch, training_loss / len(train_x), validation_loss))
        if validation_loss + 1e-7 < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= options["patience"]:
            break

    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint")
    model.load_state_dict(best_state)
    reports = {name: _metrics(model, *tensors[name]) for name in ("validation", "test")}
    reports["best_epoch"] = best_epoch
    output.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output / "weights.pt")
    _write_json(output / "preprocess.json", {
        "features": list(features), "mean": mean.tolist(), "std": std.tolist(),
        "hidden_dim": options["hidden_dim"], "threshold": 0.5, "seed": seed,
    })
    _write_json(output / "metrics.json", reports)
    with (output / "curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("epoch", "train_loss", "validation_loss"))
        writer.writerows(history)
    epochs, train_loss, validation_loss = zip(*history)
    fig, axis = plt.subplots()
    axis.plot(epochs, train_loss, label="Train")
    axis.plot(epochs, validation_loss, label="Validation")
    axis.set(xlabel="Epoch", ylabel="Weighted BCE loss")
    axis.legend()
    fig.savefig(output / "curves.png", bbox_inches="tight")
    plt.close(fig)
    matrix = torch.tensor(reports["test"]["confusion_matrix"]).numpy()
    display = ConfusionMatrixDisplay(matrix).plot()
    display.figure_.savefig(output / "confusion_matrix.png", bbox_inches="tight")
    plt.close(display.figure_)
    return reports


def main() -> None:
    config = load_config()
    assignments = Path("artifacts/split_assignments.csv")
    accepted = Path("data/processed/quality_checked.csv")
    partitions = load_partitions(accepted, assignments)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = {
        "seed": config["seed"], "training": config["training"],
        "split_sha256": hashlib.sha256(assignments.read_bytes()).hexdigest(),
        "accepted_sha256": hashlib.sha256(accepted.read_bytes()).hexdigest(),
        "models": {},
    }
    for name, features in VARIANTS.items():
        result = train_one(partitions, features, Path("artifacts/models") / name,
                           config["seed"], config["training"])
        report["models"][name] = result
        print(f"{name}: validation F1={result['validation']['f1']:.3f}, test F1={result['test']['f1']:.3f}")
    _write_json(Path("artifacts/model_comparison.json"), report)


if __name__ == "__main__":
    main()
