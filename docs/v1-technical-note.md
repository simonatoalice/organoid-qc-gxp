# V1 technical note

## Purpose and scope

This FREScI portfolio prototype demonstrates an auditable workflow from synthetic organoid records to a local prediction API. V1 is an experiment in data quality, reproducibility, and multimodal model comparison. Its binary label represents a simulated signal. The experiment establishes no biological, clinical, or regulatory validity.

## Data and quality control

The simulator uses seed 42 to generate 96 nominal samples from 24 simulated donors. Each nominal sample has a grayscale PNG, three pseudo-activity measurements, and a binary label. Image appearance, activity, and label share an artificial latent signal. Four deliberately defective sample IDs cover missing activity, an unreadable PNG, an out-of-range firing rate, and duplicate metadata. The duplicate contributes two rejected rows. In total, 96 of 101 metadata rows pass QC.

Ingest associates tables by organoid ID while preserving the number of metadata rows. It derives area fraction, mean intensity, and contrast from the image. QC records each rejection reason. SQLite holds the latest accepted snapshot, with organoid ID as its primary key. [Accepted rows](../data/processed/quality_checked.csv) · [Rejected rows](../data/processed/rejected.csv)

## Evaluation protocol

The split assigns 14 donors to training, five to validation, and five to test, yielding 56, 20, and 20 organoids. Assignments operate at donor level, so related samples stay together. The same assignments are used for each model.

Three PyTorch MLPs take imaging features, activity features, or their concatenation. Standardization is fitted on training samples. Validation loss selects each checkpoint, and a fixed probability threshold of 0.5 converts its score to a binary label. The held-out test is shared by the three models. [Split assignments](../artifacts/split_assignments.csv)

## Observed results

| Model | Validation F1 | Test F1 | Test AUROC |
| --- | ---: | ---: | ---: |
| Image features | 0.952 | 0.880 | 1.000 |
| Simulated activity | 0.800 | 0.880 | 0.988 |
| Combined features | 0.900 | 0.880 | 1.000 |

At threshold 0.5, all models classified 17 of 20 test samples correctly. The combined model matched the individual modalities on test F1. AUROC measures ranking across thresholds, which explains how a model can achieve AUROC 1.000 while producing three classification errors at the fixed threshold. [Model comparison](../artifacts/model_comparison.json)

For the combined model, F1 was 0.880 at baseline, 0.923 with Gaussian noise of 0.35 standard deviations, and 1.000 with a positive mean-intensity shift of 0.8 standard deviations. All 20 samples with simulated missing activity were rejected by QC before inference. All six features showed negative mean F1 drop over 30 permutations each, meaning F1 increased on average after each feature was permuted in this test. These results reflect a small synthetic holdout and specific perturbations. They establish neither a causal feature ranking nor robustness on unseen domains. [Stress tests](../artifacts/stress_tests.json) · [Permutation results](../artifacts/feature_importance.csv) · [Evaluation manifest](../artifacts/evaluation_manifest.json)

## Serving and reproducibility

FastAPI serves the saved fusion checkpoint. It receives six numeric features and returns a synthetic prediction or a QC decision with the reason for rejection. Docker packages the checkpoint and serving environment. GitHub Actions is configured to rebuild the synthetic benchmark and run the test suite. The workflow outcome for a release revision should be recorded against its commit. [Setup and API examples](../README.md) · [Workflow](../.github/workflows/tests.yml)

On 14 December 2026, the pipeline was rebuilt from a clean export of commit `613bbbc` on macOS with Python 3.12.8 and dependencies freshly installed from `poetry.lock`. The run reproduced the reported QC counts, donor split, model F1 scores, and stress-test F1 scores. All seven tests passed.

V2 evaluated segmentation and longitudinal 2D morphology using real brightfield images and reference masks from two laboratories. The V2 technical note describes the protocol, results, and limitations. AI assistance was used for development, review, and documentation. [V2 technical note](v2-technical-note.md)
