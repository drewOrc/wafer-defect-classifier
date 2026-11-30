"""How much of the validation-to-test drop comes from class mix and from unseen products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wm811k import CLASSES
from wm811k.config import Config, load_config
from wm811k.data import load_arrays
from wm811k.train import predictions_path

SEEDS = (42, 43, 44)


def f1_from_confusion(confusion: np.ndarray, classes: list[int]) -> float:
    """Macro-F1 over `classes` from a (possibly weighted) confusion matrix, rows = true."""
    f1s = []
    for c in classes:
        tp = confusion[c, c]
        pred, true = confusion[:, c].sum(), confusion[c, :].sum()
        f1s.append(0.0 if tp == 0 else 2 * tp / (pred + true))
    return float(np.mean(f1s))


def prior_reweighted(confusion: list[list[int]], train: np.ndarray, test: np.ndarray) -> float:
    """9-class macro-F1 if each test class had its Training share (rows scaled; model unchanged)."""
    m = np.asarray(confusion, dtype=float)
    if np.any((test > 0) & (train == 0)):
        raise ValueError("a class on test has no Training wafers; its weight is undefined")
    # a class absent from test has an empty row, so its weight does not matter
    w = np.divide(train / train.sum(), test / test.sum(), out=np.zeros(len(test)), where=test > 0)
    return f1_from_confusion(m * w[:, None], list(range(len(CLASSES))))


def group_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    """Metrics that stay comparable across groups with different class sets."""
    if len(y) == 0:
        return {"wafers": 0}
    m = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(m, (y, pred), 1)
    present = [c for c in range(len(CLASSES)) if (y == c).any()]
    none, defect = y == 0, y > 0
    return {
        "wafers": int(len(y)),
        "classes_present": len(present),
        "macro_f1_present_classes": round(f1_from_confusion(m, present), 6),
        # share of true 'none' wafers flagged as some defect
        "none_false_alarm": round(float(np.mean(pred[none] > 0)), 6) if none.any() else 0.0,
        # share of true defect wafers given the right defect class
        "defect_recall": round(float(np.mean(pred[defect] == y[defect])), 6)
        if defect.any()
        else 0.0,
    }


def run(cfg: Config, weighting: str, seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    a = load_arrays(cfg.arrays_path)
    y, is_test = a["y"], a["is_test"]
    dies = a["w_dies"][a["w_label"] >= 0]
    counts = np.bincount
    train_counts = counts(y[~is_test], minlength=len(CLASSES)).astype(float)
    test_counts = counts(y[is_test], minlength=len(CLASSES)).astype(float)
    # die count per wafer stands in for the product (one die layout per product)
    seen = np.isin(dies[is_test], np.unique(dies[~is_test]))
    y_test = y[is_test]
    out: dict[str, Any] = {
        "weighting": weighting,
        "seeds": list(seeds),
        "product_proxy": "dies per wafer",
        "test_wafers_with_seen_product": round(float(seen.mean()), 6),
        "per_seed": [],
    }
    for seed in seeds:
        run_file = cfg.results_dir / "runs" / f"cnn_{weighting}_seed{seed}.json"
        r = json.loads(run_file.read_text(encoding="utf-8"))
        pred = np.load(predictions_path(cfg, weighting, seed), allow_pickle=False).astype(np.int64)
        if len(pred) != len(y_test):
            raise ValueError(f"seed {seed}: {len(pred)} predictions for {len(y_test)} test wafers")
        out["per_seed"].append(
            {
                "seed": seed,
                "validation_macro_f1_9": r["validation"]["macro_f1_9"],
                "test_macro_f1_9": r["test"]["macro_f1_9"],
                "test_macro_f1_9_training_class_mix": round(
                    prior_reweighted(r["test"]["confusion"], train_counts, test_counts), 6
                ),
                "test_seen_product": group_metrics(y_test[seen], pred[seen]),
                "test_unseen_product": group_metrics(y_test[~seen], pred[~seen]),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--weighting", choices=["none", "inv_sqrt"], default="none")
    args = ap.parse_args()
    cfg = load_config(args.config)
    result = run(cfg, args.weighting)
    path = cfg.results_dir / "shift.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
