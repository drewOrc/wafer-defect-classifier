# Methodology

## Data

WM-811K has 811,457 wafer maps from about 46,000 lots; 172,950 of them
carry a label. `make prepare` checks both counts and writes the per-class
counts for each split to `results/data_summary.json`.

Fields read by `src/wm811k/data.py`:

| Field | Meaning |
|---|---|
| `waferMap` | 2-D array per wafer: 0 off wafer, 1 pass die, 2 fail die; size varies by product |
| `lotName` | lot the wafer belongs to |
| `failureType` | pattern label, empty for unlabeled wafers |
| `trianTestLabel` | Training or Test (the column name is misspelled in the file) |

## Classes

Definitions follow Wu, Jang and Chen (2015).

| Class | Pattern |
|---|---|
| none | no spatial pattern |
| Center | fail dies clustered at the wafer center |
| Donut | a ring of fail dies with a passing center |
| Edge-Loc | fail dies clustered on one part of the edge |
| Edge-Ring | fail dies around the whole edge |
| Loc | a local cluster away from the center and the edge |
| Near-full | fail dies over almost the whole wafer |
| Random | fail dies scattered with no spatial structure |
| Scratch | a narrow line or arc of fail dies |

## Split

The dataset's own Training / Test split, which shares no lot between the
two sides (5,809 Training lots, 4,953 Test lots) and has a different
product mix. Validation follows the same rule: about 10 % of Training,
chosen as whole lots (`StratifiedGroupKFold`, seeded), so no lot is in both
training and validation. Model selection (best epoch, imbalance setting, input)
uses validation only; the test set is scored once per run.

## Preprocessing

Each map is resized to 64 x 64 by nearest neighbour, so every pixel keeps
one of the values 0, 1, 2, then scaled to [0, 1] as one input channel.

## Models

| Model | Input | Notes |
|---|---|---|
| Majority class | none | always predicts the most frequent training class |
| Logistic regression | 32 x 32 map, flattened | scikit-learn, L2, `max_iter=1000` |
| WaferCNN | 64 x 64 map | 3 conv blocks (16, 32, 64 channels) with batch norm and max pooling, global average pooling, linear head; 24,105 parameters; Adam |

## Input

Three inputs, chosen on validation like the imbalance setting: the raw map;
fail dies only, cropped to the wafer's extent and resized back to 64 x 64
(`canonical_fail_maps`), which removes the outline and pass-die grid; and
the same plus a radius channel added inside the model, identical for every
wafer, so position is available without the outline. `make inputs` trains
the two fail-die inputs with the plain loss.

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

## Experiment settings

`configs/baseline.yaml`: 10 epochs, batch size 256, learning rate 0.001,
seeds 42, 43, 44, both imbalance settings.

## Validation-to-test drop

`make shift` checks two explanations for the plain-loss CNN, using the
per-wafer test predictions that `make train` saves under `data/predictions/`:

- Class mix: rows of each test confusion matrix are rescaled so the class
  shares match Training, and 9-class macro-F1 is recomputed. The model and
  its predictions are unchanged; only the mix it is scored on changes.
- Product coverage: die count per wafer stands in for the product's die
  layout. Test wafers are grouped by how Training saw their product: not
  at all, as defect wafers only, with 1 to 999 'none' wafers, or with 1,000
  or more. Each group reports the share of true 'none' wafers flagged as a
  defect and the share of defect wafers given the right class.
- Labeling: for each split, the share of each lot's wafers that carry a
  label, and how many lots have every wafer labeled or no 'none' label.
  Validation wafers are split by whether their lot is fully labeled.
- Pattern strength: for Center, the fail rate inside r < 0.3 minus the fail
  rate between r = 0.3 and 0.9; for Edge-Ring, the fail rate at r >= 0.8
  minus the fail rate inside r < 0.6 (r = 1 at the map's inscribed
  circle). Medians are compared between Training and Test, and between
  test wafers the CNN finds and misses.

## Intervention on product coverage

If the CNN uses the product as a label shortcut, giving it 'none' examples
on the products Training only shows as defects should cut the false
alarms there. `make intervention` trains the plain-loss CNN on three seeds
with two kinds of extra 'none' wafers, everything else unchanged
(validation split, epochs, model selection on validation):

- Unlabeled: the unlabeled wafers of the lots used for training (never of
  validation lots), labeled 'none'. Training lots were mostly labeled in
  part, so most of these wafers were not picked as defects, but some may
  carry a pattern; this adds label noise.
- Oversample (control): the same number of Training 'none' wafers drawn
  again with replacement. This raises the 'none' share by the same amount
  without covering new products.

The difference between the two isolates product coverage from the change
in class mix.

Extra 'none' wafers also move the decision threshold, which lowers false
alarms everywhere at the cost of missed defects. To separate that from a
real change in ranking, `make train` saves each test wafer's softmax
probability of 'none', and `make shift` also compares the arms at a matched
operating point: one threshold per run on P('none'), set so it flags 80% of
test defect wafers as some defect, then the share of true 'none' wafers
flagged in each product group.

## SPC

For each lot, n is the number of dies on its wafers and d the number of
fail dies, over all wafers (labels not needed).

- p-chart: p-bar +/- 3 sqrt(p-bar (1 - p-bar) / n_i).
- Laney p' chart: the p-chart limits scaled by sigma_z, the average moving
  range of the lot z-scores divided by 1.128.

How to read these charts on this data: [spc-limitations.md](spc-limitations.md).

## Yield loss

Observed and excess fail dies per labeled pattern: definitions, result and
limits are in [yield-loss.md](yield-loss.md).
