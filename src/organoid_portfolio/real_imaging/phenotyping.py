"""Compare held-out U-Net area trajectories with reference masks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .analysis import longitudinal
from .data import digest


def report(source: Path, output: Path) -> None:
    manifest = json.loads((source / "run.json").read_text(encoding="utf-8"))
    splits_path = source / "splits.csv"
    metrics_path = source / "metrics_per_image.csv"
    if manifest["status"] != "complete" or digest(splits_path) != manifest["split_sha256"]:
        raise ValueError("Expected a complete source run with a verified split")
    splits = pd.read_csv(splits_path)
    held_out = splits[splits.split == "test"]
    metrics = pd.read_csv(metrics_path)
    unet = metrics[metrics.model == "unet"].copy()
    identity = ["img_id", "organoid_id", "lab", "day"]
    if (not unet.img_id.is_unique or
            set(unet[identity].itertuples(index=False, name=None)) !=
            set(held_out[identity].itertuples(index=False, name=None))):
        raise ValueError("U-Net metrics do not match the held-out acquisitions")
    if unet.empty or not (unet.gt_area_fraction > 0).all():
        raise ValueError("Expected positive reference areas for held-out acquisitions")

    unet["signed_relative_area_error"] = (
        unet.pred_area_fraction - unet.gt_area_fraction
    ) / unet.gt_area_fraction
    trajectories = longitudinal(unet)
    trajectories["area_fraction_abs_error"] = (
        trajectories.pred_area_fraction - trajectories.gt_area_fraction
    ).abs()
    trajectories["relative_growth_abs_error"] = (
        trajectories.pred_area_fraction_relative - trajectories.gt_area_fraction_relative
    ).abs()
    trajectories["area_fraction_rate_abs_error"] = (
        trajectories.pred_area_fraction_rate - trajectories.gt_area_fraction_rate
    ).abs()

    per_organoid = trajectories.groupby(["lab", "organoid_id"], as_index=False).agg(
        acquisitions=("img_id", "size"),
        mean_abs_relative_area_error=("area_rel_error", "mean"),
        mean_signed_relative_area_error=("signed_relative_area_error", "mean"),
        mean_abs_area_fraction_error=("area_fraction_abs_error", "mean"),
        mean_abs_relative_growth_error=("relative_growth_abs_error", "mean"),
        mean_abs_area_fraction_rate_error=("area_fraction_rate_abs_error", "mean"),
        relative_growth_points=("relative_growth_abs_error", "count"),
    )
    summary = per_organoid.groupby("lab").agg(
        organoids=("organoid_id", "size"),
        acquisitions=("acquisitions", "sum"),
        mean_abs_relative_area_error=("mean_abs_relative_area_error", "mean"),
        mean_signed_relative_area_error=("mean_signed_relative_area_error", "mean"),
        mean_abs_area_fraction_error=("mean_abs_area_fraction_error", "mean"),
        mean_abs_relative_growth_error=("mean_abs_relative_growth_error", "mean"),
        mean_abs_area_fraction_rate_error=("mean_abs_area_fraction_rate_error", "mean"),
        organoids_with_relative_growth=("relative_growth_points", lambda count: (count > 0).sum()),
    )
    output.mkdir(parents=True, exist_ok=False)
    trajectories.to_csv(output / "trajectories.csv", index=False)
    per_organoid.to_csv(output / "per_organoid.csv", index=False)
    summary.to_csv(output / "summary.csv")
    unet.sort_values(["lab", "area_rel_error"], ascending=[True, False]).to_csv(
        output / "area_errors_ranked.csv", index=False)

    for lab, lab_rows in trajectories.groupby("lab"):
        groups = list(lab_rows.groupby("organoid_id"))
        fig, axes = plt.subplots((len(groups) + 2) // 3, 3, squeeze=False, figsize=(11, 2.4 * ((len(groups) + 2) // 3)),
                                 sharex=True, sharey=True, layout="constrained")
        panels = axes.ravel()
        for axis, (organoid, rows) in zip(panels, groups):
            axis.plot(rows.day, rows.gt_area_fraction, "o-", label="Reference", markersize=3)
            axis.plot(rows.day, rows.pred_area_fraction, "s--", label="U-Net", markersize=3)
            axis.set_title(organoid)
        for axis in panels[len(groups):]:
            axis.set_visible(False)
        panels[0].legend(fontsize="small")
        fig.suptitle(f"{lab} · Held-out organoid area trajectories")
        fig.supxlabel("Day")
        fig.supylabel("Fraction of image occupied by the mask")
        fig.savefig(output / f"trajectories_{lab}.png", dpi=150)
        plt.close(fig)

    metadata = {
        "source_run": str(source),
        "split_sha256": manifest["split_sha256"],
        "metrics_sha256": digest(metrics_path),
        "excluded_longitudinal_days": [12],
        "relative_growth_reference": "first observed area per organoid, lab and mask source",
        "ranked_area_errors_include_day_12": True,
        "trajectory_acquisitions": len(trajectories),
        "status": "complete",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.out)


if __name__ == "__main__":
    main()
