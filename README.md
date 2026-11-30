# wafer-defect-classifier

Compares a small CNN with simple baselines for classifying defect patterns
on WM-811K wafer maps, and explores lot-level fail-rate analysis with
p-charts.

**Status:** experiments are in progress.

## Method

- The dataset's own Training / Test split; a seeded, stratified 10 % of
  Training is held out for validation and used for model selection only.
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

WM-811K has no reliable time order, so the p-chart and Laney p' chart are
an exploratory, lot-level analysis, not real-time process monitoring. See
[docs/spc-limitations.md](docs/spc-limitations.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
make setup
make test
```

## Data and license

The data is not included. WM-811K is available on Kaggle as
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map);
cite Wu, Jang and Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets", IEEE Transactions on
Semiconductor Manufacturing 28(1), 2015. Users are responsible for
confirming their own right to use the data.

Code: MIT. See [docs/data-handling.md](docs/data-handling.md).
