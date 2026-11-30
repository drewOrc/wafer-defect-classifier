# wafer-defect-classifier

Classifies the spatial defect pattern on a wafer bin map (WM-811K, 9
classes) with a small CNN, and checks lot fail rates with a p-chart and a
Laney p' chart.

**Status:** experiments are in progress.

## What is here

- Data preparation: reads `LSWMD.pkl`, checks wafer counts, writes plain
  arrays.
- Classification: a small CNN trained on CPU, compared with a majority
  class baseline and logistic regression. Metrics are macro-F1, per-class
  precision / recall / F1, and the confusion matrix.
- SPC: p-chart and Laney p' chart of fail-die fraction per lot.

Method details: [docs/methodology.md](docs/methodology.md).

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and about 5 GiB of free disk.
Download `LSWMD.pkl` from Kaggle (see [Data and license](#data-and-license))
and put it at `data/LSWMD.pkl`, then:

```bash
make setup
make prepare
make train-all
make spc
```

## Data and license

Data: WM-811K, available on Kaggle as
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map).
It is not included in this repo. Cite Wu, Jang and Chen, "Wafer Map
Failure Pattern Recognition and Similarity Ranking for Large-Scale Data
Sets", IEEE Transactions on Semiconductor Manufacturing 28(1), 2015.

Code: MIT. Any wafer map images in this repo come from WM-811K and are not
covered by the MIT license. Details: [docs/data-governance.md](docs/data-governance.md).
