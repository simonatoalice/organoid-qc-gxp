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

One SHA-256 group contains 16 byte-identical TIFFs, `org01_wt2D_d05_LabB` through `org16_wt2D_d05_LabB`, paired with masks that differ. The raw archive and audit retain all rows. The R03 analysis excludes all 16 ambiguous acquisitions and records them in `excluded_acquisitions.csv`. The remaining 1,391 acquisitions cover all 64 organoids. The optional assay code requires a separate workbook and documented sample mapping before it can support descriptive contrasts.

## R03 split and baselines

The seed-42 split assigns 40 organoids to train, 12 to validation, and 12 to test. No organoid ID or image hash crosses splits. The held-out test contains 132 Lab A and 129 Lab B acquisitions. The baseline command scores Otsu and Otsu with closing on the same held-out pairs and writes the split, exclusions, per-image metrics and summaries. Dice is averaged by organoid within each lab.

Run this from the repository root with a fresh output directory:

```bash
PYTHONPATH="$PWD/src" MPLBACKEND=Agg .venv-real/bin/python -m organoid_portfolio.real_imaging.run baselines --out reports/real_imaging/r03-baselines --seed 42
```

The run manifest records the split CSV hash. Use the same archive, exclusions, and seed for the U-Net comparison, then check its split hash against this reference.

The verified R03 split SHA-256 is `d14377a7a9d92d82f78bbc3a4cbac1334f974c6f106c24333059cd36c059478c`.

| Baseline | Lab A mean Dice | Lab B mean Dice |
|---|---:|---:|
| Otsu | 0.751 | 0.504 |
| Otsu with closing | 0.745 | 0.511 |

Both baselines scored lower on Lab B. Closing had a small effect on mean Dice in either lab. These results describe the held-out organoids in this split. [Scores and bootstrap intervals](../reports/real_imaging/r03-baselines/summary.csv)

## R04 U-Net comparison

The U-Net uses 439 Lab A training acquisitions and 132 Lab A validation acquisitions. The run selects the checkpoint with the lowest validation loss over eight epochs. The evaluation uses the same 261 held-out acquisitions as R03. The command checks the regenerated split hash before training:

```bash
PYTHONPATH="$PWD/src" MPLBACKEND=Agg .venv-real/bin/python -m organoid_portfolio.real_imaging.run run --out reports/real_imaging/r04-unet --epochs 8 --seed 42 --expected-split-sha256 d14377a7a9d92d82f78bbc3a4cbac1334f974c6f106c24333059cd36c059478c
```

The verified run matched the R03 split byte for byte and reproduced both sets of Otsu scores. Epoch 8 had the lowest validation loss of 0.1607.

| Method | Lab A mean Dice | Lab B mean Dice |
|---|---:|---:|
| Otsu | 0.751 | 0.504 |
| Otsu with closing | 0.745 | 0.511 |
| U-Net | 0.933 | 0.705 |

The U-Net had the highest mean Dice in both labs. On Lab B, its mean relative area error was 1.236 (124% when expressed as a percentage). Area measurements on those acquisitions therefore need further error analysis before interpreting growth. [Metrics and bootstrap intervals](../reports/real_imaging/r04-unet/summary.csv)

## R05 longitudinal phenotyping

The report compares the saved U-Net predictions with the reference masks for each held-out organoid and lab. Area is expressed as a fraction of the image. Each trajectory is also divided by its own first observed area when that area is positive. Day 12 is excluded from trajectories because that day has acquisitions before and after embedding. The ranked error table includes day 12.

```bash
PYTHONPATH="$PWD/src" MPLBACKEND=Agg .venv-real/bin/python -m organoid_portfolio.real_imaging.phenotyping --source reports/real_imaging/r04-unet --out reports/real_imaging/r05-phenotyping
```

Across 12 test organoids per lab, the mean absolute relative area error after excluding day 12 was 11.2% on 108 Lab A acquisitions and 127.7% on 105 Lab B acquisitions. Lab B had a positive mean signed relative area error of 126.7%. The largest all-day Lab B error was 1,403% for `org05_wt2D_d12_LabB_after_embedding`. Two of the next largest errors occurred on day 2. Because the first acquisition sets the normalization reference, large early area errors can distort the entire relative trajectory. The measurements describe projected image area and depend on segmentation and acquisition.

[Per-organoid summaries](../reports/real_imaging/r05-phenotyping/per_organoid.csv) · [Ranked errors](../reports/real_imaging/r05-phenotyping/area_errors_ranked.csv) · [Lab A trajectories](../reports/real_imaging/r05-phenotyping/trajectories_LabA.png) · [Lab B trajectories](../reports/real_imaging/r05-phenotyping/trajectories_LabB.png)

## R06 imaging API

Start the local server from the repository root with the R04 checkpoint:

```bash
PYTHONPATH="$PWD/src" ORGANOID_IMAGING_CHECKPOINT="$PWD/reports/real_imaging/r04-unet/unet.pt" \
  .venv-real/bin/python -m uvicorn organoid_portfolio.real_imaging.api:app --host 127.0.0.1 --port 8001
```

In another terminal, pass a supported image file as the raw request body:

```bash
curl -sS -H 'Content-Type: application/octet-stream' --data-binary @sample.tif \
  'http://127.0.0.1:8001/imaging/analyze?method=unet'
```

The endpoint accepts `otsu`, `otsu_closed`, and `unet` and returns technical image checks and 2D morphology. Invalid images return HTTP 422, bodies above 20 MiB return 413, and an unavailable or unreadable U-Net checkpoint returns 503.

The local integration check used held-out acquisitions `org05_wt2D_d02_LabA` and `org05_wt2D_d02_LabB` from the official ZIP. All three methods reproduced the pixel area and area fraction in the R04 per-image report for both acquisitions. The R04 checkpoint and split hashes matched the run manifest, and the R05 manifest matched the R04 metrics hash.

The overlay and fixture tests derive from the AI-assisted Part II reference accompanying the FREScI portfolio.
