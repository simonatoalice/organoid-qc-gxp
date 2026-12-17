# V2 real imaging setup

The imaging extension lives in `src/organoid_portfolio/real_imaging/`. It uses image segmentation and 2D morphology on paired images and reference masks. V1 continues to use its original synthetic benchmark and Poetry environment.

## Set up V2 and download the images

Start in the [repository root after cloning develop](../README.md#set-up-a-new-computer). Use Python 3.12 and a separate virtual environment for V2. Poetry is only needed for V1. Allow about 1 GB for the archive plus space for dependencies.

### macOS or Linux

```bash
python3.12 -m venv .venv-real
.venv-real/bin/python -m pip install -r requirements-phase2.txt
export PYTHONPATH="$PWD/src" MPLBACKEND=Agg
.venv-real/bin/python -m pytest -q tests_phase2
.venv-real/bin/python -m organoid_portfolio.real_imaging.run download
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv-real
.\.venv-real\Scripts\python.exe -m pip install -r requirements-phase2.txt
$env:PYTHONPATH = Join-Path $PWD "src"
$env:MPLBACKEND = "Agg"
.\.venv-real\Scripts\python.exe -m pytest -q tests_phase2
.\.venv-real\Scripts\python.exe -m organoid_portfolio.real_imaging.run download
```

### Verify the download

The last command creates `data/real/brain_organoids/`, downloads the [Zenodo ZIP](https://zenodo.org/records/10301912/files/data.zip?download=1) and checks its published MD5 before saving it as `data.zip`. Success is silent. Leave the ZIP compressed. Git ignores it, so run this step once on each computer.

In a new terminal, repeat the environment variable lines for your shell before running V2 commands. Run the same `download` command to verify an existing ZIP without downloading it again. If the transfer stops, rerun it to restart. If an existing ZIP fails verification, move it aside and retry. You can also copy the ZIP from another computer to the same path and verify it this way.

### Test coverage

The pytest commands above use generated fixtures. They cover archive parsing, grouped splitting, classical segmentation, the API, a small training run and report generation, malformed masks, duplicate detection across splits, and mapped worksheet data. Run the V1 suite independently with `poetry run pytest -q`.

R01 verification on macOS arm64 with Python 3.12.8 and PyTorch 2.10.0 passed all seven V2 fixture tests. The seven V1 tests also passed in the existing Poetry environment.

## Official archive audit

R02 verified the [official Zenodo archive](https://doi.org/10.5281/zenodo.10301912) against MD5 `53e6b41af957ac33c03b927e0fbe69aa`. The ZIP contains 1,407 image–mask pairs for 64 organoids across four clones, with 703 Lab A acquisitions and 704 Lab B acquisitions. All pairs passed structural checks. Organoid, clone, day, and lab parsed from the image IDs matched the original CSV. The local report is `reports/real_imaging/audit01/audit.csv`.

One SHA-256 group contains 16 byte-identical TIFFs, `org01_wt2D_d05_LabB` through `org16_wt2D_d05_LabB`, paired with masks that differ. The raw archive and audit retain all rows. The seed-42 split check rejects the full dataset because identical bytes would cross splits. Resolve and document this group before freezing R03 assignments or training. The optional assay code requires a separate workbook and documented sample mapping before it can support descriptive contrasts.

The overlay and fixture tests derive from the AI-assisted Part II reference accompanying the FREScI portfolio.
