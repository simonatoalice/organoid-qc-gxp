import csv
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


def write_metadata(rows: list[dict[str, str]], path: str | Path) -> None:
    """Write synthetic donor and organoid identifiers to a CSV file."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("donor_id", "organoid_id"))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    dataset = load_config()["dataset"]
    rows = build_metadata(dataset["donors"], dataset["organoids_per_donor"])
    output = Path("data/raw/metadata.csv")
    write_metadata(rows, output)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
