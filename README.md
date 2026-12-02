# wafer-defect-classifier

Compares a small CNN with simple baselines for classifying defect patterns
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

Checks on the validation-to-test drop (WaferCNN, plain loss):

| Scored on | Macro-F1 (9) |
|---|---|
| Validation | 0.719 ± 0.035 |
| Test | 0.406 ± 0.023 |
| Test, rescored as if it had Training's class mix | 0.411 ± 0.041 |

Error rates by group ('none' flagged: share of true 'none' wafers predicted as a defect; defects right: share of defect wafers given the right class). Product is approximated by dies per wafer.

| Wafers | Count | 'none' flagged | Defects right |
|---|---|---|---|
| Validation, lots labeled in part | 3,813 | 0.014 ± 0.012 | 0.751 ± 0.036 |
| Validation, lots labeled in full | 1,620 | 0.014 ± 0.009 | 0.972 ± 0.006 |
| Test, all | 118,595 | 0.199 ± 0.032 | 0.415 ± 0.061 |
| Test, product not in Training | 28,541 | 0.142 ± 0.057 | 0.372 ± 0.076 |
| Test, in Training as defect wafers only | 43,037 | 0.270 ± 0.080 | 0.446 ± 0.037 |
| Test, in Training with 1 to 999 'none' wafers | 29,450 | 0.268 ± 0.031 | 0.456 ± 0.127 |
| Test, in Training with 1,000 or more 'none' wafers | 17,567 | 0.004 ± 0.003 | 0.306 ± 0.022 |

Training's 'none' wafers come from 132 products, but 66% of them from just 4; 70% of Training's defect wafers belong to products with no 'none' wafer in Training.

How the lots were labeled:

| | Training lots | Test lots |
|---|---|---|
| Lots | 5,809 | 4,953 |
| Median share of a lot's wafers labeled | 23% | 100% |
| Lots with every wafer labeled | 15% | 77% |
| Lots with no 'none' label | 71.5% | 0.3% |

Pattern strength (median score; higher means a clearer pattern):

| Pattern | Score | Training | Test | Test, found by CNN | Test, missed |
|---|---|---|---|---|---|
| Center | center (r < 0.3) minus outer (0.3 to 0.9) fail rate | 0.415 | 0.144 | 0.333 ± 0.104 | 0.141 ± 0.000 |
| Edge-Ring | edge (r >= 0.8) minus inner (r < 0.6) fail rate | 0.262 | 0.232 | 0.294 ± 0.026 | 0.176 ± 0.018 |

Intervention on product coverage (WaferCNN, plain loss; 'none' flagged and defects right as above):

| Training data | Extra 'none' (mean) | Validation macro-F1 | Test macro-F1 | 'none' flagged | 'none' flagged, products seen only as defects | Defects right |
|---|---|---|---|---|---|---|
| Labeled wafers only | 0 | 0.719 ± 0.035 | 0.406 ± 0.023 | 0.199 ± 0.032 | 0.270 ± 0.080 | 0.415 ± 0.061 |
| + unlabeled wafers of Training lots as 'none' | 59,957 | 0.528 ± 0.041 | 0.306 ± 0.019 | 0.004 ± 0.004 | 0.006 ± 0.007 | 0.151 ± 0.031 |
| + the same number of Training 'none' drawn again (control) | 59,957 | 0.720 ± 0.019 | 0.361 ± 0.024 | 0.301 ± 0.343 | 0.411 ± 0.444 | 0.355 ± 0.175 |

Same comparison at a matched operating point: each run's threshold on P('none') is set so it flags 80% of test defect wafers as some defect; cells are the share of true 'none' wafers flagged.

| Training data | Test, all | Test, product not in Training | Test, in Training as defect wafers only | Test, in Training with 1 to 999 'none' wafers | Test, in Training with 1,000 or more 'none' wafers |
|---|---|---|---|---|---|
| Labeled wafers only | 0.310 ± 0.046 | 0.218 ± 0.074 | 0.413 ± 0.092 | 0.433 ± 0.067 | 0.006 ± 0.005 |
| + unlabeled wafers of Training lots as 'none' | 0.204 ± 0.020 | 0.121 ± 0.044 | 0.312 ± 0.055 | 0.190 ± 0.051 | 0.106 ± 0.035 |
| + the same number of Training 'none' drawn again (control) | 0.417 ± 0.114 | 0.302 ± 0.255 | 0.579 ± 0.122 | 0.544 ± 0.100 | 0.006 ± 0.004 |

SPC over 46,293 lots: the p-chart flags 96.6% of lots, the Laney p' chart 5.1% (sigma_z = 31.3, lot-to-lot spread about 31 times binomial). Of the labeled wafers on Laney-flagged lots, 24% are 'none'.
<!-- END RESULTS -->

The CNN beats both baselines, but scores far lower on test than on
validation. The confusion matrices (`results/figures/`) show two kinds of
error on test: many 'none' wafers predicted as a defect, which swamps the
rare classes, and most real Center, Loc and Scratch wafers missed.

What the checks in the results block show:

- Class mix explains little: rescoring test with Training's class mix
  barely moves macro-F1.
- False alarms follow the product. Test 'none' wafers almost never get
  flagged when their product has many 'none' wafers in Training, and are
  flagged at a high rate otherwise. In every seed, products Training saw
  only as defect wafers are flagged more often than products it never
  saw. Training's 'none' wafers come mostly from
  a handful of products, and most of its defect wafers come from products
  with no 'none' wafer at all, so the product itself carries label
  information that the CNN appears to use. On the well-covered products it
  leans the other way and misses more real defects.
- That imbalance comes from how the splits were labeled: most Training
  lots have only some wafers labeled, most Test lots have every wafer
  labeled.
- Missed defects are weak patterns. Test wafers labeled Center have a much
  weaker center signature than Training's Center wafers, and the CNN finds
  the strong ones and misses the weak ones; Edge-Ring shows the same
  direction, less strongly.

The intervention tables test the product explanation by retraining:

- At each run's default threshold, adding the unlabeled wafers of Training
  lots as 'none' removes almost all false alarms and most correct defect
  calls, on every product group alike. Read alone, that is a shift toward
  predicting 'none'.
- At a matched operating point (80% of defect wafers flagged), the same arm
  still flags fewer 'none' wafers than labeled-only training, 0.20 against
  0.31, lower in each of the three seeds. So it also ranks wafers better,
  not only moves the threshold.
- The gap between product groups narrows: products with 1 to 999 Training
  'none' wafers fall from 0.43 to 0.19, the well-covered products rise from
  0.01 to 0.11. That is the direction the product explanation predicts.
  But products Training saw only as defects fall by about 0.10, no more
  than products it never saw, so the gain is not specific to the products
  that lacked 'none' examples.
- The control (the same number of existing 'none' wafers drawn again)
  ranks worse than labeled-only training at the matched point and varies
  widely between seeds; repeating the same wafers this many times is a weak
  control.
- Validation drops in the unlabeled arm, so some of those wafers likely
  carry a pattern; the result mixes more product coverage with label
  noise.

The evidence fits product coverage playing a part in the false alarms, but
does not isolate it
([#3](https://github.com/drewOrc/wafer-defect-classifier/issues/3)).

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
