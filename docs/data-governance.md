# Data governance

## Source and rights

WM-811K was published by the MIR Lab (National Taiwan University) with
Wu, Jang and Chen, IEEE Transactions on Semiconductor Manufacturing 28(1),
2015. The Kaggle copy,
[qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map),
is marked CC0 by its uploader, who is not the original rights holder.

This repo therefore holds no data: not the pickle, not converted arrays.
CI fails if a `.pkl`, `.zip`, `.npz` or anything under `data/` is
committed. Any wafer map images in the repo come from WM-811K and are
outside the MIT license; their rights stay with the dataset's rights
holders.

## Download

Download the dataset from Kaggle (about 2.1 GB zipped) and place
`LSWMD.pkl` at `data/LSWMD.pkl`.

## Reading the pickle safely

Unpickling runs any callable the file names, so `LSWMD.pkl` is treated as
untrusted input:

- `make pickle-globals` lists every global the file would import, by
  parsing opcodes only; nothing in the file runs.
- `make prepare` opens it with an unpickler that refuses any global not on
  the list in `src/wm811k/data.py`, then writes a plain `.npz`.
- Every later step reads that `.npz` with `allow_pickle=False`.

`results/data_summary.json` records the pickle's SHA-256; set
`pickle_sha256` in `configs/baseline.yaml` to it and `make prepare` refuses
any other file.
