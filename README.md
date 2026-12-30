# Semiconductor yield analysis and wafer defect classification

## Engineering summary

Three questions a product or yield engineer would ask, answered on WM-811K:

- **Which failure pattern costs the most dies?** Edge-Loc, with 31% of the
  net excess fail dies on patterned Test wafers. Random and Near-full are
  only 4.5% of those wafers but 29% of the net excess
  ([yield loss by pattern](docs/yield-loss.md)).
- **Which products get the most false alarms?** Those seen in training only
  as defect wafers: 4.5% of their `none` wafers are flagged, against 1.9%
  for products never seen and 0.5% for well-covered ones. Overall, false
  alarms fell from 22.7% to 2.7% at the same 80% defect detection rate.
- **Which lots are unusual?** Across 46,293 lots, a plain p-chart flags
  96.6%, too many to act on. A Laney p' chart, which allows for normal
  lot-to-lot variation, flags 5.1%.

**Before deployment:** check `none`-wafer coverage in training and the
false-alarm rate for each product group.

<a href="docs/yield-loss.md"><img src="results/figures/yield_loss_pareto.png" width="720" alt="Pareto charts of observed and net excess fail dies by pattern on labeled Test wafers; Edge-Loc is first on both"></a>

Among labeled Test wafers, 88% of all failed dies occur on wafers labeled
`none` (no recognized spatial defect pattern). The Pareto covers only the
labeled Test wafers with a pattern; `none` and unlabeled wafers are left out
of it. Products are approximated by die count, and these are associations,
not proven causes.

## Yield from tester files

A die that is tested twice is in the tester's log twice, so a yield depends
on what is counted. This part reads STDF V4, the testers' log format, and
keeps first attempts, retests and records apart. On two public demo files:

- **One file, three yields.** The first file passes 85.1% of its test
  records, 88.9% of its dies on the first attempt and 94.6% on the last.
- **Retest recovers about half of the first failures:** 51% in one file and
  41% in the other. 128 of the 129 recovered dies first failed in hard bin 8
  or 20; in the other bins 1 of 98 recovered.
- **The files do not mark their retests.** Their own retest count is 0, while
  163 and 113 dies are tested twice.

<a href="docs/retest-yield.md"><img src="results/figures/retest_yield.png" width="720" alt="Record pass rate, first-pass yield and last-attempt yield of two STDF demo files; the last-attempt yield is highest in both"></a>

It is not known whether these files came from a real tester, so they show the
method, not a product's yield. Definitions, tables and limits:
[docs/retest-yield.md](docs/retest-yield.md).

## About the project

This project started as a classifier benchmark and became an investigation
into why good validation scores can fail on production-like data. It
compares a small CNN with simple baselines for classifying defect patterns
on WM-811K wafer maps, and explores lot-level fail-rate analysis with
p-charts.

## Results

<!-- BEGIN RESULTS -->
Labeled wafers: 54,355 Training, 118,595 Test; 'none' is 68% of Training and 93% of Test. Mean ± sample std over seeds 42, 43, 44.

| Model | Validation macro-F1 (9) | Test macro-F1 (9) | Test macro-F1 (8 defects) |
|---|---|---|---|
| Majority class | n/a | 0.107 ± 0.000 | 0.000 ± 0.000 |
| Logistic regression | n/a | 0.256 ± 0.002 | 0.187 ± 0.002 |
| WaferCNN, raw map, class-weighted loss | 0.713 ± 0.029 | 0.416 ± 0.032 | 0.354 ± 0.045 |
| WaferCNN, raw map, plain loss | 0.719 ± 0.035 | 0.406 ± 0.023 | 0.347 ± 0.028 |
| WaferCNN, fail dies only, plain loss | 0.681 ± 0.033 | 0.398 ± 0.016 | 0.326 ± 0.018 |
| WaferCNN, fail dies + radius, plain loss (selected on validation) | 0.731 ± 0.032 | 0.496 ± 0.036 | 0.436 ± 0.040 |

Per-class test results of the selected CNN (WaferCNN, fail dies + radius, plain loss):

| Class | Test wafers | F1, raw map, plain loss | F1 | Precision | Recall |
|---|---|---|---|---|---|
| none | 110,701 | 0.880 ± 0.019 | 0.977 ± 0.001 | 0.963 ± 0.009 | 0.991 ± 0.009 |
| Center | 832 | 0.045 ± 0.012 | 0.288 ± 0.107 | 0.581 ± 0.254 | 0.234 ± 0.167 |
| Donut | 146 | 0.247 ± 0.119 | 0.431 ± 0.046 | 0.604 ± 0.079 | 0.345 ± 0.073 |
| Edge-Loc | 2,772 | 0.214 ± 0.082 | 0.450 ± 0.068 | 0.614 ± 0.163 | 0.402 ± 0.168 |
| Edge-Ring | 1,126 | 0.625 ± 0.126 | 0.679 ± 0.052 | 0.883 ± 0.114 | 0.570 ± 0.132 |
| Loc | 1,973 | 0.111 ± 0.009 | 0.282 ± 0.105 | 0.506 ± 0.108 | 0.220 ± 0.118 |
| Near-full | 95 | 0.866 ± 0.012 | 0.689 ± 0.217 | 0.909 ± 0.036 | 0.600 ± 0.314 |
| Random | 257 | 0.667 ± 0.048 | 0.667 ± 0.058 | 0.648 ± 0.029 | 0.702 ± 0.145 |
| Scratch | 693 | 0.000 ± 0.000 | 0.001 ± 0.002 | 0.005 ± 0.009 | 0.000 ± 0.001 |

SPC over 46,293 lots: the p-chart flags 96.6% of lots, the Laney p' chart 5.1% (sigma_z = 31.3, lot-to-lot spread about 31 times binomial). Of the labeled wafers on Laney-flagged lots, 24% are 'none'.
<!-- END RESULTS -->

### Final model on Test, scored once

The model frozen on the development split ([docs/model-selection.md](docs/model-selection.md)):
residual CNN on fail dies plus radius, inverse-square-root class weights,
dihedral augmentation, 30 epochs with a cosine learning rate. Trained on
Training minus a 10% lot-grouped inner validation used only to pick the
epoch, then scored on Test once per seed (`make final-test` refuses a rerun).

<!-- BEGIN FINAL TEST -->
| | Development split | Test, WaferCNN, fail dies + radius, plain loss (selected on validation) | Test, final model |
|---|---|---|---|
| Macro-F1 (8 defects) | 0.879 ± 0.018 | 0.436 ± 0.040 | 0.668 ± 0.002 |
| Macro-F1 (9) | 0.891 ± 0.016 | 0.496 ± 0.036 | 0.703 ± 0.002 |
| 'none' flagged at 80% defect detection | 0.000 ± 0.000 | 0.227 ± 0.053 | 0.027 ± 0.001 |
| 'none' flagged at 80% defect detection, product not in Training | n/a | 0.249 ± 0.117 | 0.019 ± 0.001 |
| 'none' flagged at 80% defect detection, in Training as defect wafers only | n/a | 0.254 ± 0.032 | 0.045 ± 0.001 |
| 'none' flagged at 80% defect detection, in Training with 1 to 999 'none' wafers | n/a | 0.295 ± 0.052 | 0.024 ± 0.003 |
| 'none' flagged at 80% defect detection, in Training with 1,000 or more 'none' wafers | n/a | 0.009 ± 0.002 | 0.005 ± 0.000 |

| Class | Test wafers | F1, selected on validation | F1 | Precision | Recall |
|---|---|---|---|---|---|
| none | 110,701 | 0.977 ± 0.001 | 0.981 ± 0.001 | 0.984 ± 0.001 | 0.977 ± 0.003 |
| Center | 832 | 0.288 ± 0.107 | 0.563 ± 0.009 | 0.492 ± 0.017 | 0.659 ± 0.035 |
| Donut | 146 | 0.431 ± 0.046 | 0.669 ± 0.022 | 0.692 ± 0.076 | 0.664 ± 0.110 |
| Edge-Loc | 2,772 | 0.450 ± 0.068 | 0.631 ± 0.004 | 0.590 ± 0.010 | 0.679 ± 0.013 |
| Edge-Ring | 1,126 | 0.679 ± 0.052 | 0.766 ± 0.018 | 0.938 ± 0.022 | 0.649 ± 0.036 |
| Loc | 1,973 | 0.282 ± 0.105 | 0.528 ± 0.024 | 0.495 ± 0.060 | 0.571 ± 0.029 |
| Near-full | 95 | 0.689 ± 0.217 | 0.926 ± 0.009 | 0.896 ± 0.024 | 0.958 ± 0.011 |
| Random | 257 | 0.667 ± 0.058 | 0.717 ± 0.014 | 0.763 ± 0.037 | 0.677 ± 0.026 |
| Scratch | 693 | 0.001 ± 0.002 | 0.543 ± 0.009 | 0.518 ± 0.032 | 0.573 ± 0.019 |
<!-- END FINAL TEST -->

- Defect macro-F1 rises from 0.44 to 0.67 and false alarms at matched
  detection fall from 23% to 3%; the seed spread shrinks about twentyfold.
- Scratch goes from 0.00 to 0.54 F1. Center and Loc are the weakest classes
  now, near 0.55.
- Holding out the latest Training lots still does not reproduce the Test
  gap for Center and Loc ([details](docs/model-selection.md#drift-check-latest-training-lots-held-out)).
- Still far below the development split's 0.879: the shift between
  Training and Test is reduced, not gone.
- Products seen in Training only as defect wafers are still flagged most
  (4.5%), nine times the rate for well-covered products.
- Test was scored for earlier variants before the development split
  existed, so it is not a clean holdout for the project as a whole; this
  final model was chosen without looking at Test.

**Practical takeaway:** a model can look strong on validation while its
false alarms on production-like data vary sharply by product. Before using a
wafer-map classifier operationally, evaluate false alarms by product proxy
and make sure normal wafers cover every product group in training.

<a href="https://dreworc.github.io/wafer-defect-classifier/"><img src="results/figures/none_coverage_vs_false_alarm.png" width="420" alt="Test false-alarm rate per die-count product proxy against its 'none' count in Training"></a>

Each point is a die-count product proxy. Proxies with many normal wafers in
Training are almost never falsely flagged; proxies with none range from 0 to
0.9, so missing coverage is a risk signal, not a sufficient cause.

**[Read the case study](https://dreworc.github.io/wafer-defect-classifier/)**: the story in one page, from the problem to the limits.

The model outperforms simple baselines, but its test performance drops
sharply. Error analysis suggests that incomplete coverage of normal wafers
across product proxies contributes to false alarms; the available data
cannot establish causality.

- Finding: test 'none' wafers are flagged far more often when their
  die-count product proxy had few or no 'none' wafers in Training. Most
  Training lots were labeled only in part, and 70% of Training's defect
  wafers come from proxies with no 'none' example.
- Experiment: retrain with the unlabeled wafers of Training lots added as
  'none', against a control that adds the same number of existing 'none'
  wafers; three seeds each, compared at the same defect detection rate.
- Result: false alarms on test 'none' wafers drop from 31% to 20%, lower in
  every seed.
- Not causal yet: the change mixes proxy coverage, class mix and label
  noise, and the gain is about the same on proxies Training never saw.
- Follow-up: removing the wafer outline from the input (fail dies plus a
  fixed radius channel, chosen on validation) raises test macro-F1 from
  0.41 to 0.50 and removes the extra false alarms on proxies Training saw
  only as defects; well-covered proxies are still flagged least. It is
  now the baseline. Its remaining errors are mostly missed defects: 67% of
  Center, 64% of Loc and 85% of Scratch test wafers are called 'none'
  (`results/figures/confusion_cnn_none_input_fail_radius_pooled.png`).

Full tables and reading: [docs/shift-analysis.md](docs/shift-analysis.md).
Open question: [#7](https://github.com/drewOrc/wafer-defect-classifier/issues/7).

## CNN against hand-crafted features

Development split built from Training only (Test sealed), mean F1 over
three folds. CNN: the selected residual CNN, 30 epochs. Classical: 60
hand-crafted features (13 region densities, Radon projection profiles,
geometry of the largest fail region) with a linear SVM or a random forest.

| | 8-defect macro-F1 | Center | Donut | Edge-Loc | Edge-Ring | Loc | Near-full | Random | Scratch |
|---|---|---|---|---|---|---|---|---|---|
| Residual CNN | **0.879** | **0.96** | **0.83** | **0.86** | **0.99** | **0.85** | 0.81 | **0.91** | **0.82** |
| Random forest | 0.819 | 0.92 | 0.74 | 0.80 | 0.95 | 0.73 | **0.93** | 0.87 | 0.60 |
| Linear SVM | 0.754 | 0.93 | 0.72 | 0.76 | 0.97 | 0.69 | 0.78 | 0.71 | 0.48 |

The CNN wins every class but Near-full (9 to 18 wafers per fold), and the
gap is widest on Scratch and Loc. Hand-crafted features are not steadier on
Center, Edge-Ring or Scratch either: the random forest's fold-to-fold
spread is three times the CNN's. Reading: [docs/model-selection.md](docs/model-selection.md).

## From pattern to process step

See [docs/pattern-to-process.md](docs/pattern-to-process.md) for sourced,
non-diagnostic hypotheses.

## Method

- The dataset's own Training / Test split, which shares no lot between
  sides; validation also holds out whole lots and is the only basis for
  model selection.
- Each map resized to 64 x 64 by nearest neighbour, so pixels stay off
  wafer, pass die or fail die.
- WaferCNN: three conv blocks and global average pooling, about 24k
  parameters, trained on CPU.
- Baselines: majority class, and logistic regression on the map
  downsampled to 32 x 32.
- Metrics: macro-F1 over 9 classes and over the 8 defect classes,
  per-class F1, confusion matrix; seeds 42, 43, 44.

Details: [docs/methodology.md](docs/methodology.md).

## Limitations

Validation scores overstate test scores by a wide margin, and the reason
is not yet known. WM-811K has no reliable time order, so the p-chart and Laney p' chart are
an exploratory, lot-level analysis, not real-time process monitoring. See
[docs/spc-limitations.md](docs/spc-limitations.md).

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and about 1 GiB of free disk.
Download the WM-811K zip from Kaggle (see below) and put it at
`data/LSWMD.pkl.zip`; it is read without extracting.

```bash
make setup
make prepare     # checks the file's SHA-256 and counts, writes data/wm811k_64.npz
make train-all   # baselines and CNN, 2 settings x 3 seeds; about 45 min on a 10-core CPU
make inputs      # CNN on the fail-die inputs, 2 inputs x 3 seeds; about 45 min
make spc
make yield-loss
make report      # regenerates the results block above
```

The tester-file part needs two small public files instead; see
[docs/retest-yield.md](docs/retest-yield.md#reproduce).

## Demo

[demo/index.html](demo/index.html) shows nine Test wafers, one at a time:
the map, the predicted class, the probability of every class and the true
label. They are the first labeled Test wafer of each class in dataset
order, a rule fixed before their predictions were computed, and wrong
predictions stay in. They are examples, not a measure of accuracy.

**View it.** Needs only git and a browser; the predictions are precomputed.
GitHub shows the file as source, so clone and open it:

```bash
git clone https://github.com/drewOrc/wafer-defect-classifier.git
cd wafer-defect-classifier
open demo/index.html     # Linux: xdg-open demo/index.html
```

**Regenerate the examples.** A clean clone has neither the dataset nor the
model weights. Download the dataset and run `make setup` and `make prepare`
as in [Reproduce](#reproduce), then:

```bash
make demo-retrain  # only without weights: retrains, then scores Test once to compare; about 2 h 20 min on a 10-core Apple CPU
make demo          # writes demo/examples.js from verified weights; never trains or scores all of Test
make demo-check    # compares the committed examples with the dataset and the weights
```

The model is the final model above, seed 42
(`augment_inv_sqrt_residual_long_seed42.pt`, SHA-256
`7ad42b5a374a4cd706d3ba3b1cfd8f81324a9970ccc90fd40a92225fc32793a0`).
Its weights were not kept from the published run, so they were retrained
from the same configuration, and they are not in git. `make demo-retrain`
keeps new weights only if the training history equals the published one
(`results/final/`), then compares the Test confusion matrix. Test was run
again only for that comparison; nothing was tuned or selected on it.

`make demo` accepts weights with the SHA-256 above, or weights that
`make demo-retrain` matched on this machine with the same dataset and
split. The second case covers an equal model whose file hash differs, for
example after a PyTorch update. `demo/examples.js` then names the new hash;
to commit it, also update `CHECKPOINT_SHA256` in `src/wm811k/demo.py` and
the hash above, or `make test` fails. Another machine may round differently
in training and not match at all; the demo can still be viewed.

The example maps come from WM-811K and are not covered by this
repository's MIT license.

## Data and license

The data is not included. WM-811K is available on Kaggle as
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map);
cite Wu, Jang and Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets", IEEE Transactions on
Semiconductor Manufacturing 28(1), 2015. Users are responsible for
confirming their own right to use the data.

Code: MIT. See [docs/data-handling.md](docs/data-handling.md).
