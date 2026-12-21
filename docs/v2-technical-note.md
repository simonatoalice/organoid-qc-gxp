# V2 technical note · Real organoid imaging

V2 evaluates 2D segmentation on annotated brightfield acquisitions and tests how segmentation errors affect measurements over time. The experiment uses fixed acquisition-level exclusions and a held-out split grouped by organoid.

## Data and provenance

The source is the cross-laboratory brain organoid imaging dataset by Julian Schröter, Luca Deininger, Petra Richter, Steffen Syrbe, Blaz Lupse, Ralf Mikut and Sabine Jung-Klawitter. It contains 1,407 image–mask pairs for 64 tracked organoids across four clones, with 703 acquisitions from Lab A and 704 from Lab B. The study treats the organoid as the unit for grouping repeated observations. [Zenodo deposit](https://doi.org/10.5281/zenodo.10301912) · [Scientific Data article](https://doi.org/10.1038/s41597-024-03330-z)

| Archive identifier | Verified value |
|---|---|
| File | `data.zip`, 973,563,674 bytes |
| Published MD5 | `53e6b41af957ac33c03b927e0fbe69aa` |
| Local SHA-256 | `bc2ed56717a65ccd49e27bac92c3b714ca4bb245299698b68baa599c9d510a26` |

The dataset is licensed under Creative Commons Attribution 4.0 International. The example panels reproduce source acquisitions and reference masks alongside project predictions. [DataCite rights metadata](https://api.datacite.org/dois/10.5281/zenodo.10301912) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The audit verified one image and one binary reference mask per acquisition, compatible shapes, and agreement between parsed IDs and the original metadata. Sixteen Lab B day-5 TIFFs for clone `wt2D` were byte-identical while their masks differed. All 16 were excluded from the benchmark, yielding 1,391 acquisitions across all 64 organoids. [Audit](../reports/real_imaging/audit01/audit.csv) · [Exclusion register](../reports/real_imaging/r03-baselines/excluded_acquisitions.csv)

## Protocol and recorded results

The seed-42 split assigns 40 organoids to training, 12 to validation, and 12 to test. No organoid ID or image hash crosses splits. Training and validation use only Lab A, with 439 and 132 acquisitions respectively. Checkpoint selection uses the lowest validation loss over eight epochs. Epoch 8 was selected at loss 0.1607. All three methods were evaluated on the same 261 images, with 132 from Lab A and 129 from Lab B. Metrics are averaged across acquisitions within each organoid and then across organoids within each lab. [Frozen split](../reports/real_imaging/r03-baselines/splits.csv) · [Run manifest](../reports/real_imaging/r04-unet/run.json)

| Method | Lab A Dice | Lab B Dice |
|---|---:|---:|
| Otsu | 0.751 | 0.504 |
| Otsu with closing | 0.745 | 0.511 |
| U-Net | 0.933 | 0.705 |

The U-Net had the highest mean Dice in both labs. Its 95% organoid bootstrap intervals were 0.907–0.949 in Lab A and 0.649–0.761 in Lab B. Mean relative area error was 11.3% in Lab A and 123.6% in Lab B across the test set. [Summary and intervals](../reports/real_imaging/r04-unet/summary.csv)

## Longitudinal interpretation and limits

R05 compares the predicted and reference fractions of the image occupied by each mask. Day 12 is excluded from trajectories because it includes acquisitions before and after embedding. On the remaining 213 acquisitions, the mean absolute relative area error was 11.2% in Lab A and 127.7% in Lab B. Lab B showed a mean signed relative area error of +126.7%. Large errors early in a trajectory can affect every value normalized to the first acquisition. These are projected image measurements, and interpretation is limited to the held-out organoids and the two acquisition settings in this dataset. [Longitudinal summary](../reports/real_imaging/r05-phenotyping/summary.csv) · [Ranked acquisition errors](../reports/real_imaging/r05-phenotyping/area_errors_ranked.csv)

## Reproduction and serving

The experiment was run on macOS arm64 with Python 3.12.8 and PyTorch 2.10.0. The local API smoke test reproduced the recorded area and area fraction for one held-out acquisition per lab using each of the three methods. The V2 API returns technical image QC and projected 2D morphology. [Setup, commands and API](v2-real-imaging.md)

AI assistance was used for development, analysis and documentation.
