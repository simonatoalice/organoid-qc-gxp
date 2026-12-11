import csv
import random
from collections.abc import Iterable, Mapping
from pathlib import Path

from .common import load_config


def build_metadata(donors: int, organoids_per_donor: int) -> list[dict[str, str]]:
    """Builds a list of metadata dictionaries for organoids.

    Args:
        donors (int): The number of donors.
        organoids_per_donor (int): The number of organoids per donor.

    Returns:
        list[dict[str, str]]: A list of metadata dictionaries.
    """
    metadata = []
    for donor_id in range(1, donors + 1):
        for organoid_id in range(1, organoids_per_donor + 1):
            metadata.append({
                "donor_id": f"donor_{donor_id}",
                "organoid_id": f"donor_{donor_id}_organoid_{organoid_id}",
            })
    return metadata


def build_activity(
    metadata: list[dict[str, str]], seed: int
) -> list[dict[str, str | float]]:
    """Simulate one activity record per organoid in metadata order."""
    rng = random.Random(seed)
    activity = []
    for row in metadata:
        latent = rng.gauss(0, 1)
        activity.append({
            "organoid_id": row["organoid_id"],
            "firing_rate_hz": round(max(0.0, 9 + 3.8 * latent + rng.gauss(0, 2)), 3),
            "burst_rate_min": round(max(0.0, 3 + 1.1 * latent + rng.gauss(0, 1)), 3),
            "calcium_events_min": round(max(0.0, 7 + 2.4 * latent + rng.gauss(0, 2)), 3),
        })
    return activity


def _write_csv(
    rows: Iterable[Mapping[str, str | float]],
    path: str | Path,
    fieldnames: tuple[str, ...],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(rows: list[dict[str, str]], path: str | Path) -> None:
    """Write synthetic donor and organoid identifiers to a CSV file."""
    _write_csv(rows, path, ("donor_id", "organoid_id"))


def main() -> None:
    config = load_config()
    dataset = config["dataset"]
    rows = build_metadata(dataset["donors"], dataset["organoids_per_donor"])
    activity = build_activity(rows, config["seed"])
    raw_dir = Path("data/raw")
    write_metadata(rows, raw_dir / "metadata.csv")
    _write_csv(
        activity,
        raw_dir / "activity.csv",
        ("organoid_id", "firing_rate_hz", "burst_rate_min", "calcium_events_min"),
    )
    print(f"Wrote {len(rows)} rows to {raw_dir / 'metadata.csv'}")
    print(f"Wrote {len(activity)} rows to {raw_dir / 'activity.csv'}")


if __name__ == "__main__":
    main()
