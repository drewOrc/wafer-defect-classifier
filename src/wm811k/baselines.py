"""Majority class and logistic regression baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from wm811k.config import load_config
from wm811k.data import labeled_lots, load_arrays
from wm811k.metrics import summarize
from wm811k.train import split_train_val


def downsample(maps: np.ndarray, size: int) -> np.ndarray:
    step = maps.shape[1] // size
    return (maps[:, ::step, ::step][:, :size, :size].reshape(len(maps), -1) / 2.0).astype(
        np.float32
    )


def run(arrays: dict[str, np.ndarray], seed: int, val_fraction: float) -> dict:
    x, y, is_test = arrays["X"], arrays["y"], arrays["is_test"]
    train_idx = np.flatnonzero(~is_test)
    tr, _ = split_train_val(y[train_idx], labeled_lots(arrays)[train_idx], val_fraction, seed)
    tr = train_idx[tr]
    test_idx = np.flatnonzero(is_test)
    majority = int(np.bincount(y[tr]).argmax())
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(downsample(x[tr], 32), y[tr])
    return {
        "seed": seed,
        "majority": summarize(y[test_idx], np.full(len(test_idx), majority)),
        "logreg_32px": summarize(y[test_idx], lr.predict(downsample(x[test_idx], 32))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    result = run(load_arrays(cfg.arrays_path), args.seed, cfg.val_fraction)
    out = cfg.results_dir / "runs" / f"baselines_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"seed {args.seed}: majority {result['majority']['macro_f1_9']:.4f}, "
        f"logreg {result['logreg_32px']['macro_f1_9']:.4f} -> {out}"
    )


if __name__ == "__main__":
    main()
