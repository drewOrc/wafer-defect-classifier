"""Train and score the CNN for one seed and one imbalance setting."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from wm811k import CLASSES
from wm811k.config import Config, load_config
from wm811k.data import labeled_lots, load_arrays
from wm811k.metrics import plot_confusion, summarize
from wm811k.model import WaferCNN, to_tensor


def set_determinism(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def class_weights(y: np.ndarray, mode: str) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    if mode == "none":
        return torch.ones(len(CLASSES))
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    return torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)


def split_train_val(
    y: np.ndarray, lots: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Whole lots go to validation, as the official test split shares no lot with Training."""
    folds = StratifiedGroupKFold(n_splits=round(1 / val_fraction), shuffle=True, random_state=seed)
    return next(folds.split(np.zeros(len(y)), y, groups=lots))


@torch.no_grad()
def predict(model: nn.Module, maps: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    out = [
        model(to_tensor(maps[i : i + batch_size])).argmax(dim=1).numpy()
        for i in range(0, len(maps), batch_size)
    ]
    return np.concatenate(out) if out else np.empty(0, np.int64)


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weighting: str,
    seed: int,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Keeps the epoch with the best validation macro-F1; test is never seen here."""
    torch.manual_seed(seed)
    model = WaferCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train, weighting))
    gen = torch.Generator().manual_seed(seed)
    best_f1, best_state, history = -1.0, copy.deepcopy(model.state_dict()), []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_train), generator=gen).numpy()
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(to_tensor(x_train[batch])), torch.as_tensor(y_train[batch]))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        val_f1 = summarize(y_val, predict(model, x_val, batch_size))["macro_f1_9"]
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(total / len(order), 6),
                "val_macro_f1_9": val_f1,
            }
        )
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


def predictions_path(cfg: Config, weighting: str, seed: int) -> Path:
    return cfg.arrays_path.parent / "predictions" / f"cnn_{weighting}_seed{seed}.npz"


def run(cfg: Config, seed: int, weighting: str) -> dict[str, Any]:
    set_determinism(seed, cfg.threads)
    a = load_arrays(cfg.arrays_path)
    x, y, is_test = a["X"], a["y"], a["is_test"]
    train_idx = np.flatnonzero(~is_test)
    lots = labeled_lots(a)
    tr, va = split_train_val(y[train_idx], lots[train_idx], cfg.val_fraction, seed)
    tr, va = train_idx[tr], train_idx[va]
    model, history = fit(
        x[tr],
        y[tr],
        x[va],
        y[va],
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weighting=weighting,
        seed=seed,
    )
    test_idx = np.flatnonzero(is_test)
    test_pred = predict(model, x[test_idx], cfg.batch_size)
    val_pred = predict(model, x[va], cfg.batch_size)
    result = {
        "model": "WaferCNN",
        "seed": seed,
        "class_weighting": weighting,
        "image_size": cfg.image_size,
        "history": history,
        "validation": summarize(y[va], val_pred),
        "test": summarize(y[test_idx], test_pred),
    }
    out = cfg.results_dir / "runs" / f"cnn_{weighting}_seed{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # Per-wafer predictions for the shift analysis (test in test order; validation with its
    # labeled-wafer indices). Derived from the data, so they stay next to it, outside git.
    pred_path = predictions_path(cfg, weighting, seed)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_path,
        test=test_pred.astype(np.int8),
        val_index=va.astype(np.int64),
        val=val_pred.astype(np.int8),
    )
    plot_confusion(
        result["test"]["confusion"],
        f"CNN ({weighting}), seed {seed}, test",
        cfg.results_dir / "figures" / f"confusion_cnn_{weighting}_seed{seed}.png",
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weighting", choices=["none", "inv_sqrt"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    r = run(cfg, args.seed, args.weighting or cfg.class_weighting)
    print(
        f"seed {args.seed} {r['class_weighting']}: val macro-F1 "
        f"{r['validation']['macro_f1_9']:.4f}, test macro-F1 {r['test']['macro_f1_9']:.4f}"
    )


if __name__ == "__main__":
    main()
