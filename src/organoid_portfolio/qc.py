"""Technical quality checks for the synthetic benchmark."""

from .common import ACTIVITY_FEATURES


def qc_reasons(row: dict, config: dict) -> list[str]:
    """Return the technical reasons that prevent a row from being accepted."""
    reasons = []
    if row["duplicate_id"]:
        reasons.append("duplicate_id")
    if row["activity_missing"]:
        reasons.append("missing_modality")
    if row["image_error"]:
        reasons.append("image_corrupt_or_unsafe")
    for key in ("organoid_id", "donor_id", "image_id"):
        if not row[key].strip():
            reasons.append(f"missing_{key}")
    if row["synthetic_label"] not in ("0", "1"):
        reasons.append("invalid_synthetic_label")

    limits = {
        "area_fraction": 1.0,
        "mean_intensity": 255.0,
        "contrast": 128.0,
        **{name: config[f"{name}_max"] for name in ACTIVITY_FEATURES},
    }
    for name, upper in limits.items():
        try:
            value = float(row[name])
        except (ValueError, TypeError):
            reasons.append(f"missing_or_invalid_{name}")
            continue
        if not 0 <= value <= upper:
            reasons.append(f"out_of_range_{name}")
    return reasons
