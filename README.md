# wafer-defect-classifier

Wafer map defect pattern classification and SPC on WM-811K, from a process
engineer's angle: the pattern on a wafer bin map is the first clue to
which step went wrong.

## Question

1. Can a small CNN, trained from scratch on CPU, name the 9 WM-811K
   defect patterns (macro-F1 on the dataset's own test split, 3 seeds)?
2. Does a standard p-chart on lot fail rates help on this data, or does
   overdispersion make it alarm on almost every lot (compared with a
   Laney p' chart)?

Acceptance criteria were written before any training: [docs/PLAN.md](docs/PLAN.md).

## Results

Not run yet. This section will be generated from `results/*.json` by a
script (PLAN AC7); no number here is typed by hand.

## From pattern to process step

The pattern narrows the search; tool history and failure analysis confirm
it. Sources disagree on several of these, so each row is a list of
candidates, not a diagnosis. Sources and confidence: [docs/PLAN.md section 5](docs/PLAN.md).

| Pattern | Candidate steps to check first |
|---|---|
| Center | CMP pressure or slurry flow; center-fed liquid or gas flow |
| Donut | radial steps (coat, CMP); often confused with Center |
| Edge-Ring | edge effects in etch or deposition; anneal temperature control |
| Edge-Loc | local contamination near the edge |
| Scratch | wafer handling, CMP |
| Random | particles, contamination |
| Near-full | gross excursion (tool or recipe failure) |

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and about 5 GiB of free disk.

1. Download `LSWMD.pkl` yourself from the Kaggle dataset
   [qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
   and put it at `data/LSWMD.pkl`. This repo does not include the data.
2. Run:

```bash
make setup
make pickle-globals   # what the pickle would import; review before loading it
make prepare          # checks counts and writes data/wm811k_64.npz
make train-all        # baselines and the CNN, 2 imbalance settings x 3 seeds
make spc
```

The pickle is untrusted input. `make prepare` opens it with an allowlist
unpickler that refuses any global not on the list in `src/wm811k/data.py`,
and every later step reads a plain `.npz` with `allow_pickle=False`.

## Data and license

Data: WM-811K. Cite Wu, M.-J., Jang, J.-S. R., and Chen, J.-L., "Wafer Map
Failure Pattern Recognition and Similarity Ranking for Large-Scale Data
Sets", IEEE Transactions on Semiconductor Manufacturing 28(1), 1-12, 2015.

Code: MIT ([LICENSE](LICENSE)). The MIT license covers the code only. The
example wafer map images under `results/examples/` are drawn from WM-811K;
they are not covered by the MIT license and their rights stay with the
dataset's rights holders.
