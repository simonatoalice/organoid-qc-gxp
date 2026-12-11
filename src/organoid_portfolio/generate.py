import csv
import random
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from PIL import Image, ImageDraw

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
    return [activity for _, activity in _simulate_activity(metadata, seed)]


def _simulate_activity(
    metadata: list[dict[str, str]], seed: int
) -> Iterator[tuple[float, dict[str, str | float]]]:
    rng = random.Random(seed)
    for row in metadata:
        latent = rng.gauss(0, 1)
        yield latent, {
            "organoid_id": row["organoid_id"],
            "firing_rate_hz": round(max(0.0, 9 + 3.8 * latent + rng.gauss(0, 2)), 3),
            "burst_rate_min": round(max(0.0, 3 + 1.1 * latent + rng.gauss(0, 1)), 3),
            "calcium_events_min": round(max(0.0, 7 + 2.4 * latent + rng.gauss(0, 2)), 3),
        }


def _make_image(side: int, latent: float, rng: random.Random) -> Image.Image:
    """Draw a noisy grayscale disk whose size and intensity encode the latent signal."""
    radius = side * min(0.38, max(0.12, 0.23 + 0.05 * latent))
    center_x = side / 2 + rng.gauss(0, side * 0.02)
    center_y = side / 2 + rng.gauss(0, side * 0.02)
    intensity = round(min(220, max(50, 118 + 13 * latent)))
    image = Image.new("L", (side, side), 28)
    ImageDraw.Draw(image).ellipse(
        (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
        fill=intensity,
    )
    image.putdata([
        min(255, max(0, round(pixel + rng.gauss(0, 5))))
        for pixel in image.get_flattened_data()
    ])
    return image


def _write_csv(
    rows: Iterable[Mapping[str, str | int | float]],
    path: str | Path,
    fieldnames: tuple[str, ...],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(rows: list[dict[str, str]], path: str | Path) -> None:
    """Write synthetic donor and organoid identifiers to a CSV file."""
    _write_csv(rows, path, ("donor_id", "organoid_id"))


def main() -> None:
    config = load_config()
    dataset = config["dataset"]
    rows = build_metadata(dataset["donors"], dataset["organoids_per_donor"])
    side = dataset["image_side"]
    if type(side) is not int or side < 1:
        raise ValueError("dataset.image_side must be a positive integer")

    raw_dir = Path("data/raw")
    image_dir = raw_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_rng = random.Random(f"images:{config['seed']}")
    label_rng = random.Random(f"labels:{config['seed']}")
    metadata = []
    activity = []
    for row, (latent, activity_row) in zip(
        rows, _simulate_activity(rows, config["seed"]), strict=True
    ):
        image_id = f"IMG_{row['organoid_id']}"
        image_file = f"{image_id}.png"
        _make_image(side, latent, image_rng).save(image_dir / image_file)
        metadata.append({
            **row,
            "image_id": image_id,
            "image_file": image_file,
            "synthetic_label": int(latent + label_rng.gauss(0, 0.4) > 0),
        })
        activity.append(activity_row)

    # Keep the nominal samples intact and add explicit QC fixtures.
    fixture_kinds = ("MISSING", "CORRUPT", "RANGE", "DUP")
    for kind in fixture_kinds:
        organoid_id = f"O_BAD_{kind}"
        image_id = f"IMG_{organoid_id}"
        image_path = image_dir / f"{image_id}.png"
        if kind == "CORRUPT":
            image_path.write_bytes(b"broken synthetic png")
        else:
            _make_image(side, 0.0, image_rng).save(image_path)

        fixture = {
            "donor_id": "D_ERR",
            "organoid_id": organoid_id,
            "image_id": image_id,
            "image_file": image_path.name,
            "synthetic_label": 0,
        }
        metadata.append(fixture)
        if kind == "DUP":
            metadata.append(fixture.copy())
        if kind != "MISSING":
            activity.append({
                "organoid_id": organoid_id,
                "firing_rate_hz": -2.0 if kind == "RANGE" else 10.0,
                "burst_rate_min": 2.0,
                "calcium_events_min": 5.0,
            })

    _write_csv(
        metadata,
        raw_dir / "metadata.csv",
        ("donor_id", "organoid_id", "image_id", "image_file", "synthetic_label"),
    )
    _write_csv(
        activity,
        raw_dir / "activity.csv",
        ("organoid_id", "firing_rate_hz", "burst_rate_min", "calcium_events_min"),
    )
    print(f"Wrote {len(metadata)} rows to {raw_dir / 'metadata.csv'}")
    print(f"Wrote {len(activity)} rows to {raw_dir / 'activity.csv'}")
    print(f"Wrote {len(rows) + len(fixture_kinds)} image files to {image_dir}")


if __name__ == "__main__":
    main()
