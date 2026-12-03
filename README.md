# wafer-defect-classifier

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
| WaferCNN, class-weighted loss | 0.713 ± 0.029 | 0.416 ± 0.032 | 0.354 ± 0.045 |
| WaferCNN, plain loss (selected on validation) | 0.719 ± 0.035 | 0.406 ± 0.023 | 0.347 ± 0.028 |

Per-class test F1 of the selected CNN:

| Class | Test wafers | F1 |
|---|---|---|
| none | 110,701 | 0.880 ± 0.019 |
| Center | 832 | 0.045 ± 0.012 |
| Donut | 146 | 0.247 ± 0.119 |
| Edge-Loc | 2,772 | 0.214 ± 0.082 |
| Edge-Ring | 1,126 | 0.625 ± 0.126 |
| Loc | 1,973 | 0.111 ± 0.009 |
| Near-full | 95 | 0.866 ± 0.012 |
| Random | 257 | 0.667 ± 0.048 |
| Scratch | 693 | 0.000 ± 0.000 |

SPC over 46,293 lots: the p-chart flags 96.6% of lots, the Laney p' chart 5.1% (sigma_z = 31.3, lot-to-lot spread about 31 times binomial). Of the labeled wafers on Laney-flagged lots, 24% are 'none'.
<!-- END RESULTS -->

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
  only as defects; well-covered proxies are still flagged least.

Full tables and reading: [docs/shift-analysis.md](docs/shift-analysis.md).
Open question: [#7](https://github.com/drewOrc/wafer-defect-classifier/issues/7).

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
make spc
make report      # regenerates the results block above
```

## Data and license

The data is not included. WM-811K is available on Kaggle as
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map);
cite Wu, Jang and Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets", IEEE Transactions on
Semiconductor Manufacturing 28(1), 2015. Users are responsible for
confirming their own right to use the data.

Code: MIT. See [docs/data-handling.md](docs/data-handling.md).
