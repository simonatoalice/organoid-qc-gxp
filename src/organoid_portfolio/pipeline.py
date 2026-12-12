"""Persist the accepted synthetic dataset and export its grouped split."""

import csv
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from .common import FEATURES, load_config
from .splitting import group_split


class AcceptedOrganoid(NamedTuple):
    organoid_id: str
    donor_id: str
    image_id: str
    image_file: str
    synthetic_label: int
    area_fraction: float
    mean_intensity: float
    contrast: float
    firing_rate_hz: float
    burst_rate_min: float
    calcium_events_min: float


def read_accepted(path: Path) -> list[AcceptedOrganoid]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {*AcceptedOrganoid._fields, "qc_pass"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = []
        for row in reader:
            if row["qc_pass"] != "True":
                continue
            features = tuple(float(row[name]) for name in FEATURES)
            if not all(map(math.isfinite, features)):
                raise ValueError(f"Non-finite features at {path}:{reader.line_num}")
            rows.append(AcceptedOrganoid(
                row["organoid_id"], row["donor_id"], row["image_id"], row["image_file"],
                int(row["synthetic_label"]), *features,
            ))
    return rows


def persist_sqlite(rows: list[AcceptedOrganoid], db_path: Path) -> None:
    """Replace the accepted snapshot in one transaction."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS accepted_organoids (
                organoid_id TEXT NOT NULL PRIMARY KEY,
                donor_id TEXT NOT NULL,
                image_id TEXT NOT NULL,
                image_file TEXT NOT NULL,
                synthetic_label INTEGER NOT NULL CHECK (synthetic_label IN (0, 1)),
                area_fraction REAL NOT NULL,
                mean_intensity REAL NOT NULL,
                contrast REAL NOT NULL,
                firing_rate_hz REAL NOT NULL,
                burst_rate_min REAL NOT NULL,
                calcium_events_min REAL NOT NULL
            )
        """)
        conn.execute("DELETE FROM accepted_organoids")
        conn.executemany("""
            INSERT INTO accepted_organoids (
                organoid_id, donor_id, image_id, image_file, synthetic_label,
                area_fraction, mean_intensity, contrast, firing_rate_hz,
                burst_rate_min, calcium_events_min
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)


def write_splits(path: Path, rows: list[AcceptedOrganoid], splits: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete_on_close=False,
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("organoid_id", "donor_id", "synthetic_label", "split"))
        writer.writerows(
            (row.organoid_id, row.donor_id, row.synthetic_label, splits[row.donor_id])
            for row in rows
        )
        handle.close()
        Path(handle.name).replace(path)


def main() -> None:
    config = load_config()
    processed = Path("data/processed")
    rows = read_accepted(processed / "quality_checked.csv")
    splits = group_split(
        (row.donor_id for row in rows),
        config["seed"],
        config["splits"]["test_size"],
        config["splits"]["validation_size_from_dev"],
    )
    persist_sqlite(rows, processed / "samples.sqlite")
    write_splits(Path("artifacts/split_assignments.csv"), rows, splits)
    donors = Counter(splits.values())
    print(f"Persisted {len(rows)} accepted organoids")
    print(f"Donors by split: {donors['train']} train, {donors['validation']} validation, {donors['test']} test")


if __name__ == "__main__":
    main()
