# Engineering notes

## Reproducibility

- Python 3.12; every direct dependency pinned in `pyproject.toml`, the full
  set in `uv.lock`. `make setup` runs `uv sync --locked`.
- Training runs on CPU with `torch.use_deterministic_algorithms(True)`, a
  fixed seed for Python, NumPy and PyTorch, and a fixed thread count
  (`threads` in the config), so float reductions run in the same order.
  `tests/test_pipeline.py` trains twice on synthetic data and requires a
  byte-identical results file.
- Result files carry no timestamps or machine names, so a rerun can be
  compared byte for byte.

## Commands and outputs

| Command | Writes |
|---|---|
| `make prepare` | `data/wm811k_64.npz`; `results/data_summary.json` (SHA-256, counts) |
| `make baselines SEED=n` | `results/runs/baselines_seed{n}.json` |
| `make train SEED=n WEIGHTING=none\|inv_sqrt` | `results/runs/cnn_{weighting}_seed{n}.json`; `results/figures/confusion_cnn_{weighting}_seed{n}.png` |
| `make train-all` | the two above for seeds 42, 43, 44 and both settings |
| `make spc` | `results/spc.json` |

A CNN run file holds the seed, imbalance setting, image size, per-epoch training loss and
validation macro-F1, and full metrics for validation and test (see
`src/wm811k/metrics.py`).

## Tests and CI

CI runs on every push and pull request: a check that no data, arrays,
weights or secrets are tracked, `ruff check`, `ruff format --check`, an em
dash check on text files, and `pytest`. Tests use small synthetic arrays;
none needs the dataset.

## Known limitations

- The pickle allowlist in `src/wm811k/data.py` has not yet been checked
  against the real file; `make pickle-globals` lists what the file needs.
- Training on CPU only; deterministic GPU training is not set up.
- `make prepare` loads the whole pickle into memory.
