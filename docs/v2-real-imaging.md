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

## Next milestone

R02 starts with the official dataset archive. The audit checks its published checksum, builds an image–mask manifest, and checks whether the documented formats and identities match the archive. Training on the official data follows the audit and grouped split. The optional assay code requires a separate workbook and documented sample mapping before it can support descriptive contrasts.

The overlay and fixture tests derive from the AI-assisted Part II reference accompanying the FREScI portfolio.
