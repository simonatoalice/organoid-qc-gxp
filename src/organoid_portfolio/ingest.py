"""Join synthetic records and extract grayscale image features."""

import csv
from collections import Counter
from itertools import chain
from pathlib import Path
from statistics import mean, pstdev

from PIL import Image

from .common import ACTIVITY_FEATURES, IMAGE_FEATURES, load_config
from .qc import qc_reasons


def _read_csv(path: Path, required: tuple[str, ...]) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"Invalid header in {path}. Missing fields: {sorted(missing)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Unexpected number of columns in {path}")
    return fields, rows


def extract_image_features(image_dir: Path, filename: str) -> dict:
    path = image_dir / filename
    error = "unsafe_path"
    if filename and Path(filename).name == filename and path.resolve().parent == image_dir.resolve():
        try:
            with Image.open(path, formats=["PNG"]) as image:
                image.verify()
            with Image.open(path, formats=["PNG"]) as image:
                pixels = image.convert("L").get_flattened_data()
            return {
                "area_fraction": sum(pixel > 80 for pixel in pixels) / len(pixels),
                "mean_intensity": mean(pixels),
                "contrast": pstdev(pixels),
                "image_error": "",
            }
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            error = type(exc).__name__
    return dict.fromkeys(IMAGE_FEATURES, None) | {"image_error": error}


def ingest(raw_dir: Path) -> tuple[list[str], list[dict]]:
    fields, metadata = _read_csv(
        raw_dir / "metadata.csv",
        ("organoid_id", "donor_id", "image_id", "image_file", "synthetic_label"),
    )
    _, activity = _read_csv(raw_dir / "activity.csv", ("organoid_id", *ACTIVITY_FEATURES))
    metadata_counts = Counter(row["organoid_id"].strip() for row in metadata)
    activity_counts = Counter(row["organoid_id"].strip() for row in activity)
    activity_by_id = {row["organoid_id"].strip(): row for row in activity}

    rows = []
    for row in metadata:
        organoid_id = row["organoid_id"].strip()
        activity_row = activity_by_id.get(organoid_id, {}) if activity_counts[organoid_id] == 1 else {}
        rows.append({
            **row,
            "organoid_id": organoid_id,
            **{name: activity_row.get(name) for name in ACTIVITY_FEATURES},
            **extract_image_features(raw_dir / "images", row["image_file"]),
            "duplicate_id": metadata_counts[organoid_id] > 1 or activity_counts[organoid_id] > 1,
            "activity_missing": activity_counts[organoid_id] == 0,
        })
    return fields, rows


def main() -> None:
    config = load_config()
    fields, rows = ingest(Path("data/raw"))
    processed = Path("data/processed")
    processed.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(chain(fields, IMAGE_FEATURES, ACTIVITY_FEATURES, (
        "image_error", "duplicate_id", "activity_missing", "qc_issues", "qc_pass",
    ))))
    accepted, rejected = [], []
    for row in rows:
        reasons = qc_reasons(row, config["qc"])
        row["qc_issues"] = ";".join(reasons)
        row["qc_pass"] = not reasons
        (rejected if reasons else accepted).append(row)

    for filename, records in (("quality_checked.csv", accepted), ("rejected.csv", rejected)):
        with (processed / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(f"Read {len(rows)} rows: {len(accepted)} accepted, {len(rejected)} rejected")


if __name__ == "__main__":
    main()
