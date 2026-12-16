# V2 real imaging setup

The imaging extension lives in `src/organoid_portfolio/real_imaging/`. It uses image segmentation and 2D morphology on paired images and reference masks. V1 continues to use its original synthetic benchmark and Poetry environment.

## Separate environment

From the repository root, use Python 3.12 on macOS. The reference environment used Python 3.13 on Linux CPU. The requirements file pins direct dependencies from that reference.

```bash
python3.12 -m venv .venv-real
.venv-real/bin/python -m pip install -r requirements-phase2.txt
PYTHONPATH="$PWD/src" MPLBACKEND=Agg .venv-real/bin/python -m pytest -q tests_phase2
```

These tests use generated fixtures. They cover archive parsing, grouped splitting, classical segmentation, the API, a small training run and report generation, malformed masks, duplicate detection across splits, and mapped worksheet data. Run the V1 suite independently with `poetry run pytest -q`.

R01 verification on macOS arm64 with Python 3.12.8 and PyTorch 2.10.0 passed all seven V2 fixture tests. The seven V1 tests also passed in the existing Poetry environment.

## Official archive audit

R02 verified the [official Zenodo archive](https://doi.org/10.5281/zenodo.10301912) against MD5 `53e6b41af957ac33c03b927e0fbe69aa`. The ZIP contains 1,407 image–mask pairs for 64 organoids across four clones, with 703 Lab A acquisitions and 704 Lab B acquisitions. All pairs passed structural checks. Organoid, clone, day, and lab parsed from the image IDs matched the original CSV. The local report is `reports/real_imaging/audit01/audit.csv`.

One SHA-256 group contains 16 byte-identical TIFFs, `org01_wt2D_d05_LabB` through `org16_wt2D_d05_LabB`, paired with masks that differ. The raw archive and audit retain all rows. The seed-42 split check rejects the full dataset because identical bytes would cross splits. Resolve and document this group before freezing R03 assignments or training. The optional assay code requires a separate workbook and documented sample mapping before it can support descriptive contrasts.

The overlay and fixture tests derive from the AI-assisted Part II reference accompanying the FREScI portfolio.
