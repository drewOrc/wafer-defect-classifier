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
from wm811k.data import canonical_fail_maps, labeled_lots, load_arrays
from wm811k.metrics import plot_confusion, summarize
from wm811k.model import ResidualCNN, WaferCNN, to_tensor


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
def predict_with_none_prob(
    model: nn.Module, maps: np.ndarray, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class and softmax probability of 'none' per wafer."""
    model.eval()
    logits = [model(to_tensor(maps[i : i + batch_size])) for i in range(0, len(maps), batch_size)]
    if not logits:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    z = torch.cat(logits)
    return z.argmax(dim=1).numpy(), torch.softmax(z, dim=1)[:, 0].numpy()


def predict(model: nn.Module, maps: np.ndarray, batch_size: int) -> np.ndarray:
    return predict_with_none_prob(model, maps, batch_size)[0]


class FocalLoss(nn.Module):
    """Cross entropy scaled by (1 - p_true) ** gamma, so easy wafers (most 'none') count less."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, dim=1).gather(1, target[:, None])[:, 0]
        return (-((1 - logp.exp()) ** self.gamma) * logp).mean()


def dihedral(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Each sample i turned by 90 degrees t[i] % 4 times, then mirrored if t[i] >= 4."""
    out = x.clone()
    for k in range(8):
        sel = t == k
        if sel.any():
            y = torch.rot90(x[sel], k % 4, dims=(2, 3))
            out[sel] = torch.flip(y, dims=(3,)) if k >= 4 else y
    return out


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
    radius_channel: bool = False,
    augment: bool = False,
    residual: bool = False,
    cosine_lr: bool = False,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Keeps the epoch with the best validation macro-F1; test is never seen here."""
    torch.manual_seed(seed)
    model = (ResidualCNN if residual else WaferCNN)(radius_channel=radius_channel)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = (
        FocalLoss()
        if weighting == "focal"
        else nn.CrossEntropyLoss(weight=class_weights(y_train, weighting))
    )
    # cosine: learning rate falls from its start value to near zero over the run, once per epoch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if cosine_lr else None
    gen = torch.Generator().manual_seed(seed)
    best_f1, best_state, history = -1.0, copy.deepcopy(model.state_dict()), []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_train), generator=gen).numpy()
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i : i + batch_size]
            optimizer.zero_grad()
            xb = to_tensor(x_train[batch])
            if augment:
                xb = dihedral(xb, torch.randint(0, 8, (len(batch),), generator=gen))
            loss = loss_fn(model(xb), torch.as_tensor(y_train[batch]))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        if schedule is not None:
            schedule.step()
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


EXTRA_NONE = ("none", "unlabeled", "oversample")
# raw: the 0/1/2 map; fail: canonical_fail_maps; fail_radius: that plus a fixed radius channel
INPUTS = ("raw", "fail", "fail_radius")


def run_name(weighting: str, seed: int, extra_none: str = "none", inputs: str = "raw") -> str:
    suffix = "" if extra_none == "none" else f"_{extra_none}"
    suffix += "" if inputs == "raw" else f"_input_{inputs}"
    return f"cnn_{weighting}{suffix}_seed{seed}"


def predictions_path(
    cfg: Config, weighting: str, seed: int, extra_none: str = "none", inputs: str = "raw"
) -> Path:
    name = run_name(weighting, seed, extra_none, inputs)
    return cfg.arrays_path.parent / "predictions" / f"{name}.npz"


def extra_none_maps(
    a: dict[str, np.ndarray], tr: np.ndarray, extra_none: str, seed: int
) -> np.ndarray:
    """Maps added to training as 'none' (the intervention on product coverage).

    unlabeled: unlabeled wafers from the lots used for training (never validation lots).
    oversample: the same number of Training 'none' wafers drawn again with replacement, a
    control that raises the 'none' share without covering new products.
    """
    if extra_none == "none":
        return np.empty((0, *a["X"].shape[1:]), np.uint8)
    train_lots = np.unique(labeled_lots(a)[tr])
    keep = np.isin(a["w_lot"][a["u_row"]], train_lots)
    if extra_none == "unlabeled":
        return a["U"][keep]
    pool = tr[a["y"][tr] == 0]
    pick = np.random.default_rng(seed).choice(pool, size=int(keep.sum()), replace=True)
    return a["X"][pick]


def run(
    cfg: Config, seed: int, weighting: str, extra_none: str = "none", inputs: str = "raw"
) -> dict[str, Any]:
    set_determinism(seed, cfg.threads)
    a = load_arrays(cfg.arrays_path)
    if inputs != "raw":
        a["X"] = canonical_fail_maps(a["X"])
        if extra_none != "none":
            a["U"] = canonical_fail_maps(a["U"])
    x, y, is_test = a["X"], a["y"], a["is_test"]
    train_idx = np.flatnonzero(~is_test)
    lots = labeled_lots(a)
    tr, va = split_train_val(y[train_idx], lots[train_idx], cfg.val_fraction, seed)
    tr, va = train_idx[tr], train_idx[va]
    extra = extra_none_maps(a, tr, extra_none, seed)
    model, history = fit(
        np.concatenate([x[tr], extra]) if len(extra) else x[tr],
        np.concatenate([y[tr], np.zeros(len(extra), y.dtype)]) if len(extra) else y[tr],
        x[va],
        y[va],
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weighting=weighting,
        seed=seed,
        radius_channel=inputs == "fail_radius",
    )
    test_idx = np.flatnonzero(is_test)
    test_pred, test_p_none = predict_with_none_prob(model, x[test_idx], cfg.batch_size)
    val_pred = predict(model, x[va], cfg.batch_size)
    result = {
        "model": "WaferCNN",
        "seed": seed,
        "class_weighting": weighting,
        # only on intervention runs, so baseline run files stay byte-identical
        **({"extra_none": extra_none, "extra_none_wafers": len(extra)} if len(extra) else {}),
        **({"input": inputs} if inputs != "raw" else {}),
        "image_size": cfg.image_size,
        "history": history,
        "validation": summarize(y[va], val_pred),
        "test": summarize(y[test_idx], test_pred),
    }
    name = run_name(weighting, seed, extra_none, inputs)
    out = cfg.results_dir / "runs" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # Per-wafer predictions for the shift analysis (test in test order; validation with its
    # labeled-wafer indices). Derived from the data, so they stay next to it, outside git.
    pred_path = predictions_path(cfg, weighting, seed, extra_none, inputs)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_path,
        test=test_pred.astype(np.int8),
        test_p_none=test_p_none.astype(np.float32),
        val_index=va.astype(np.int64),
        val=val_pred.astype(np.int8),
    )
    plot_confusion(
        result["test"]["confusion"],
        f"CNN ({weighting}{'' if extra_none == 'none' else ', extra none: ' + extra_none}"
        f"{'' if inputs == 'raw' else ', input: ' + inputs}), "
        f"seed {seed}, test",
        cfg.results_dir / "figures" / f"confusion_{name}.png",
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weighting", choices=["none", "inv_sqrt"])
    ap.add_argument("--extra-none", choices=EXTRA_NONE, default="none")
    ap.add_argument("--input", choices=INPUTS, default="raw")
    args = ap.parse_args()
    cfg = load_config(args.config)
    r = run(cfg, args.seed, args.weighting or cfg.class_weighting, args.extra_none, args.input)
    print(
        f"seed {args.seed} {r['class_weighting']} extra-none={args.extra_none} "
        f"input={args.input}: val macro-F1 "
        f"{r['validation']['macro_f1_9']:.4f}, test macro-F1 {r['test']['macro_f1_9']:.4f}"
    )


if __name__ == "__main__":
    main()
