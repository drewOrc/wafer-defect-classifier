# Data handling

## Source and rights

WM-811K was released by the MIR Lab (National Taiwan University) with Wu,
Jang and Chen, IEEE Transactions on Semiconductor Manufacturing 28(1),
2015. The Kaggle copy,
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
(about 2.1 GB zipped), is marked CC0 by its uploader, who is not the
original rights holder. Confirm your own right to use the data before
downloading it.

## What is not in version control

The pickle, the zip, converted `.npz` arrays and anything under `data/`.
`.gitignore` excludes them and a CI step fails if one is tracked anyway.
Any wafer map images added to the repo come from WM-811K and are outside
the MIT license; the nine maps in `demo/examples.js` are the only ones.

No separate licence is stated for the two public STDF demo files used in
[retest-yield.md](retest-yield.md), so they stay out of the repo and CI as
well. Only aggregate counts, the source links and the SHA-256 values are published. The
one STDF file in the repo is an MIT-licensed synthetic test fixture
(`tests/fixtures/stdf/README.md`).

## Why the pickle is untrusted input

Loading a pickle calls whatever functions the file names, so a modified
file can run arbitrary code. `LSWMD.pkl` is handled in three layers:

1. `make pickle-globals` lists every global the file would import by
   parsing its opcodes; nothing in the file runs.
2. `make prepare` opens it with an unpickler that refuses any global not
   on the allowlist in `src/wm811k/data.py`, then writes a plain `.npz`.
3. Every later step reads that `.npz` with `allow_pickle=False`.

## Hash check

`make prepare` records the pickle's SHA-256 in `results/data_summary.json`.
Set `pickle_sha256` in `configs/baseline.yaml` to that value and `make
prepare` refuses any other file.
