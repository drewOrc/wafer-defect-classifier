"""Development split for model selection (docs/model-selection.md). Test is never loaded here."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from wm811k import classical
from wm811k.config import Config, load_config
from wm811k.data import canonical_fail_maps, labeled_lots, load_arrays
from wm811k.metrics import summarize
from wm811k.shift import COVERAGE, MATCHED_DETECTION, false_alarm_at_detection, none_coverage
from wm811k.train import fit, predict_with_none_prob, set_determinism, split_train_val

DEV_SPLITS = 5  # five folds of lot-proxy groups; each seed scores on its own fold
DEV_FOLD = {42: 0, 43: 1, 44: 2}
INNER_FRACTION = 0.1
LATE_FROM = 40328  # first lot number in Test; Test lots are all later than most Training lots
FALSE_ALARM_TOLERANCE = 0.02
FOCUS = ("Center", "Loc", "Edge-Loc", "Scratch")
TIE = 0.005
BASELINE = "baseline"
FINAL = "augment_inv_sqrt_residual_long"  # frozen on the development split (step 5)
# Candidates in the order of docs/model-selection.md; each later step adds to the previous winner.
VARIANTS: dict[str, dict[str, Any]] = {
    BASELINE: {"inputs": "fail_radius", "weighting": "none"},
    "augment": {"inputs": "fail_radius", "weighting": "none", "augment": True},
    # step 3: two losses on top of the step-2 winner
    "augment_focal": {"inputs": "fail_radius", "weighting": "focal", "augment": True},
    "augment_inv_sqrt": {"inputs": "fail_radius", "weighting": "inv_sqrt", "augment": True},
    # step 4: a small residual CNN with the step-3 winner's training
    "augment_inv_sqrt_residual": {
        "inputs": "fail_radius",
        "weighting": "inv_sqrt",
        "augment": True,
        "residual": True,
    },
    # step 5: the step-4 winner trained longer, with a cosine learning-rate schedule
    "augment_inv_sqrt_residual_long": {
        "inputs": "fail_radius",
        "weighting": "inv_sqrt",
        "augment": True,
        "residual": True,
        "epochs": 30,
        "cosine_lr": True,
    },
    # #12: hand-crafted features, no neural network; same input as the CNN candidates
    "classical_svm": {"inputs": "fail", "classical": "svm"},
    "classical_rf": {"inputs": "fail", "classical": "rf"},
}


def training_only(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Labeled Training wafers; every Test row is dropped before anything else sees the data."""
    keep = ~a["is_test"]
    dies = a["w_dies"][a["w_label"] >= 0]
    return {"X": a["X"][keep], "y": a["y"][keep], "lots": labeled_lots(a)[keep], "dies": dies[keep]}


def lot_proxy_groups(lots: np.ndarray, dies: np.ndarray) -> np.ndarray:
    """Group id per wafer such that no lot and no die-count proxy is split across groups: lots
    and proxies are joined whenever a lot holds wafers of a proxy (connected components)."""
    lot_ids = np.unique(lots, return_inverse=True)[1]
    proxy_ids = np.unique(dies, return_inverse=True)[1] + lot_ids.max() + 1
    parent = np.arange(proxy_ids.max() + 1)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for a, b in zip(lot_ids, proxy_ids, strict=True):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(a) for a in lot_ids])


def dev_split(
    y: np.ndarray, lots: np.ndarray, dies: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train, inner validation (epoch choice only) and development fold. The fold holds whole
    lot-proxy groups, so its die-count proxies never appear in training; inner validation
    holds whole lots."""
    groups = lot_proxy_groups(lots, dies)
    folds = StratifiedGroupKFold(n_splits=DEV_SPLITS, shuffle=True, random_state=0)
    rest, dev = list(folds.split(np.zeros(len(y)), y, groups))[DEV_FOLD[seed]]
    tr, va = split_train_val(y[rest], lots[rest], INNER_FRACTION, seed)
    return rest[tr], rest[va], dev


def late_split(
    y: np.ndarray, lots: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train, inner validation and a held-out set of every Training lot from LATE_FROM on:
    a check for drift over lot order, not a selection split."""
    late = np.array([int(lot[3:]) >= LATE_FROM for lot in lots])
    rest, held = np.flatnonzero(~late), np.flatnonzero(late)
    tr, va = split_train_val(y[rest], lots[rest], INNER_FRACTION, seed)
    return rest[tr], rest[va], held


def score(
    y: np.ndarray, pred: np.ndarray, p_none: np.ndarray, groups: np.ndarray
) -> dict[str, Any]:
    s = summarize(y, pred)
    none = y == 0
    recall = {c: s["per_class"][c]["recall"] for c in FOCUS}
    return {
        "wafers": int(len(y)),
        "macro_f1_8_defects": s["macro_f1_8_defects"],
        "macro_f1_9": s["macro_f1_9"],
        "none_flagged_matched": false_alarm_at_detection(
            p_none, y, groups, COVERAGE, MATCHED_DETECTION
        ),
        "none_flagged": round(float(np.mean(pred[none] > 0)), 6) if none.any() else None,
        "recall": recall,
        "focus_recall": round(mean(recall.values()), 6),
        "per_class": s["per_class"],
        "confusion": s["confusion"],
    }


def run(cfg: Config, seed: int, variant: str, split: str = "dev") -> dict[str, Any]:
    v = VARIANTS[variant]
    set_determinism(seed, cfg.threads)
    d = training_only(load_arrays(cfg.arrays_path))
    x = d["X"] if v["inputs"] == "raw" else canonical_fail_maps(d["X"])
    y = d["y"]
    if split == "late":
        tr, va, dev = late_split(y, d["lots"], seed)
    else:
        tr, va, dev = dev_split(y, d["lots"], d["dies"], seed)
    if "classical" in v:
        model = classical.classifier(v["classical"], seed)
        model.fit(classical.features(x[tr]), y[tr])
        f_dev = classical.features(x[dev])
        pred, p_none, history = model.predict(f_dev), classical.none_score(model, f_dev), []
    else:
        model, history = fit(
            x[tr],
            y[tr],
            x[va],
            y[va],
            epochs=v.get("epochs", cfg.epochs),
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            weighting=v["weighting"],
            seed=seed,
            radius_channel=v["inputs"] == "fail_radius",
            augment=v.get("augment", False),
            residual=v.get("residual", False),
            cosine_lr=v.get("cosine_lr", False),
        )
        pred, p_none = predict_with_none_prob(model, x[dev], cfg.batch_size)
    # coverage from this fold's training wafers only
    groups = none_coverage(d["dies"][tr], y[tr], d["dies"][dev])
    result = {
        "variant": variant,
        **v,
        "seed": seed,
        "wafers": {"train": int(len(tr)), "inner_validation": int(len(va)), "dev": int(len(dev))},
        "history": history,
        "dev": score(y[dev], pred, p_none, groups),
    }
    # per-wafer predictions for error analysis; under data/ because they index the dataset
    preds = cfg.arrays_path.parent / f"{split}_predictions" / f"{variant}_seed{seed}.npz"
    preds.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(preds, index=dev, y=y[dev], pred=pred, p_none=p_none)
    out = cfg.results_dir / split / f"{variant}_seed{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def train_final(
    cfg: Config, seed: int, a: dict[str, np.ndarray], x: np.ndarray
) -> tuple[nn.Module, list[dict[str, float]], np.ndarray, np.ndarray]:
    """The frozen model trained on Training minus lot-held-out inner validation; also returns
    its history and the train and inner-validation indices. No Test row is read."""
    v = VARIANTS[FINAL]
    set_determinism(seed, cfg.threads)
    y, train_idx = a["y"], np.flatnonzero(~a["is_test"])
    tr, va = split_train_val(y[train_idx], labeled_lots(a)[train_idx], INNER_FRACTION, seed)
    tr, va = train_idx[tr], train_idx[va]
    model, history = fit(
        x[tr],
        y[tr],
        x[va],
        y[va],
        epochs=v["epochs"],
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weighting=v["weighting"],
        seed=seed,
        radius_channel=True,
        augment=True,
        residual=True,
        cosine_lr=True,
    )
    return model, history, tr, va


def final_test(cfg: Config, seed: int) -> dict[str, Any]:
    """The one Test run of the frozen model: trained on Training (minus lot-held-out inner
    validation for epoch choice), scored on Test. Refuses to run twice for a seed."""
    out = cfg.results_dir / "final" / f"{FINAL}_seed{seed}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: Test is scored once per seed; delete it on purpose")
    v = VARIANTS[FINAL]
    a = load_arrays(cfg.arrays_path)
    x, y = canonical_fail_maps(a["X"]), a["y"]
    dies = a["w_dies"][a["w_label"] >= 0]
    test_idx = np.flatnonzero(a["is_test"])
    model, history, tr, va = train_final(cfg, seed, a, x)
    pred, p_none = predict_with_none_prob(model, x[test_idx], cfg.batch_size)
    groups = none_coverage(dies[tr], y[tr], dies[test_idx])
    result = {
        "variant": FINAL,
        **v,
        "seed": seed,
        "wafers": {
            "train": int(len(tr)),
            "inner_validation": int(len(va)),
            "test": int(len(test_idx)),
        },
        "history": history,
        "test": {
            **score(y[test_idx], pred, p_none, groups),
            "confusion": summarize(y[test_idx], pred)["confusion"],
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def summary(runs: list[dict[str, Any]]) -> dict[str, float]:
    devs = [r["dev"] for r in runs]
    return {
        "macro_f1_8_defects": mean(d["macro_f1_8_defects"] for d in devs),
        "none_flagged_matched": mean(d["none_flagged_matched"]["all"] for d in devs),
        "focus_recall": mean(d["focus_recall"] for d in devs),
    }


def select(by_variant: dict[str, list[dict[str, Any]]]) -> str:
    """The selection rule of docs/model-selection.md; the baseline must be among the runs."""
    s = {name: summary(runs) for name, runs in by_variant.items()}
    limit = s[BASELINE]["none_flagged_matched"] + FALSE_ALARM_TOLERANCE
    eligible = [n for n in s if s[n]["none_flagged_matched"] <= limit]
    best = max(s[n]["macro_f1_8_defects"] for n in eligible)
    tied = [n for n in eligible if best - s[n]["macro_f1_8_defects"] < TIE]
    return max(sorted(tied), key=lambda n: s[n]["focus_recall"])


def load_runs(results: Path) -> dict[str, list[dict[str, Any]]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for p in sorted((results / "dev").glob("*_seed*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        by_variant.setdefault(r["variant"], []).append(r)
    return by_variant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default=BASELINE)
    ap.add_argument("--split", choices=["dev", "late"], default="dev")
    ap.add_argument("--final-test", action="store_true", help="the one Test run of FINAL")
    args = ap.parse_args()
    if args.final_test:
        t = final_test(load_config(args.config), args.seed)["test"]
        print(
            f"test {FINAL} seed {args.seed}: macro-F1 (8) {t['macro_f1_8_defects']:.4f}, "
            f"'none' flagged at matched detection {t['none_flagged_matched']['all']:.4f}"
        )
        return
    r = run(load_config(args.config), args.seed, args.variant, args.split)
    d = r["dev"]
    print(
        f"{args.split} {args.variant} seed {args.seed}: "
        f"macro-F1 (8) {d['macro_f1_8_defects']:.4f}, "
        f"'none' flagged at matched detection {d['none_flagged_matched']['all']:.4f}, "
        f"focus recall {d['focus_recall']:.4f}"
    )


if __name__ == "__main__":
    main()
