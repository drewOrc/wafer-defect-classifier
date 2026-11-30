# Methodology

## Data split

WM-811K has 811,457 wafer maps, of which 172,950 carry one of 9 labels:
none, Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch.
Classification uses the labeled maps and the dataset's own Training / Test
split. A stratified 10 % of Training, drawn with the run's seed, is the
validation set. Model selection (best epoch, imbalance setting) uses
validation only; the test set is scored once per run.

`make prepare` checks the total and labeled counts and writes the per-class
counts for each split to `results/data_summary.json`.

## Input

Each map is resized to 64 x 64 by nearest neighbour, so every pixel stays
one of 0 (off wafer), 1 (pass die) or 2 (fail die).

## Models

| Model | Input | Notes |
|---|---|---|
| Majority class | none | always predicts the most frequent training class |
| Logistic regression | map downsampled to 32 x 32, flattened | scikit-learn, default L2 |
| WaferCNN | 64 x 64 map | 3 conv blocks (16, 32, 64 channels), global average pooling; about 24k parameters; Adam |

## Class imbalance

"none" is the large majority of labeled maps. Two settings are trained
with the same seeds: plain cross entropy, and cross entropy weighted by
the inverse square root of class frequency. The setting is chosen on
validation macro-F1.

## Metrics

- Macro-F1 over all 9 classes, and over the 8 defect classes (excluding
  none).
- Per-class precision, recall, F1 and support.
- 9 x 9 confusion matrix, as counts and row-normalized.

Each run writes a JSON file to `results/runs/` and a confusion matrix PNG to
`results/figures/`.

## Seeds and determinism

Seeds 42, 43 and 44. Training runs on CPU with deterministic algorithms and
a fixed thread count, so a rerun with the same seed writes the same JSON;
`tests/test_pipeline.py` checks this on synthetic data.

## SPC

For each lot, n is the number of dies on its wafers and d the number of
fail dies, over all 811,457 maps (labels not needed).

- p-chart: p-bar +/- 3 sqrt(p-bar (1 - p-bar) / n_i).
- Laney p' chart: the same limits scaled by sigma_z, the moving range of
  the lot z-scores divided by 1.128. It widens the limits when lots vary
  more than a binomial model allows, which large n makes likely.

WM-811K has no timestamps, so lots are ordered by lot number. `results/spc.json`
reports how many lots each chart flags and the labeled defect patterns on
the flagged lots.
