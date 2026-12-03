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
from wm811k.metrics import plot_confusion
from wm811k.train import EXTRA_NONE, INPUTS, predictions_path, run_name

SEEDS = (42, 43, 44)
MIN_TEST_NONE = 30  # fewer test 'none' wafers per proxy make the rate too noisy to plot
# share of test defect wafers flagged as some defect at which arms are compared
MATCHED_DETECTION = 0.8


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


def false_alarm_at_detection(
    p_none: np.ndarray, y: np.ndarray, groups: np.ndarray, names: tuple[str, ...], detection: float
) -> dict[str, float | None]:
    """Flag a wafer as defect when P(none) is at most the threshold that flags `detection` of the
    true defect wafers; return the share of true 'none' wafers flagged, overall and per group."""
    t = np.quantile(p_none[y > 0], detection)
    flagged = p_none <= t
    none = y == 0
    out: dict[str, float | None] = {"all": _share(int((flagged & none).sum()), int(none.sum()))}
    for i, name in enumerate(names):
        g = none & (groups == i)
        out[name] = _share(int((flagged & g).sum()), int(g.sum()))
    return out


def coverage_points(
    train_dies: np.ndarray,
    train_y: np.ndarray,
    test_dies: np.ndarray,
    test_y: np.ndarray,
    flagged: np.ndarray,
    min_test_none: int,
) -> dict[str, list[int] | list[float]]:
    """One point per die-count proxy with at least `min_test_none` test 'none' wafers: its
    Training 'none' count and the share of its test 'none' wafers flagged (`flagged` per
    test wafer, e.g. averaged over seeds)."""
    none = test_y == 0
    proxies, test_n = np.unique(test_dies[none], return_counts=True)
    keep = test_n >= min_test_none
    proxies, test_n = proxies[keep], test_n[keep]
    train_none = train_dies[train_y == 0]
    return {
        "dies": [int(p) for p in proxies],
        "training_none": [int((train_none == p).sum()) for p in proxies],
        "test_none": [int(n) for n in test_n],
        "false_alarm": [round(float(flagged[none & (test_dies == p)].mean()), 6) for p in proxies],
    }


def plot_coverage(points: dict[str, list[int] | list[float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(
        points["training_none"],
        points["false_alarm"],
        s=[max(8, n / 40) for n in points["test_none"]],
        alpha=0.5,
        edgecolors="none",
    )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=-0.3)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("'none' wafers of this die-count proxy in Training (0, then log scale)")
    ax.set_ylabel("test 'none' wafers flagged as a defect")
    ax.set_title("One point per die-count proxy; size = test 'none' wafers")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fully_labeled_lot(w_lot: np.ndarray, w_label: np.ndarray) -> np.ndarray:
    """Per wafer (all wafers): True if every wafer of its lot carries a label."""
    _, inv = np.unique(w_lot, return_inverse=True)
    full = np.bincount(inv, weights=w_label >= 0) == np.bincount(inv)
    return full[inv]


def labeling_by_split(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, float | int]]:
    """How the lots of each split were labeled: share labeled, fully labeled, without 'none'."""
    w_lot, w_label = arrays["w_lot"], arrays["w_label"]
    labeled = w_label >= 0
    in_test = np.zeros(len(w_lot), bool)
    in_test[np.flatnonzero(labeled)] = arrays["is_test"]
    _, inv = np.unique(w_lot, return_inverse=True)
    wafers = np.bincount(inv)
    n_labeled = np.bincount(inv, weights=labeled)
    n_test = np.bincount(inv, weights=in_test)
    n_none = np.bincount(inv, weights=w_label == 0)
    out = {}
    for name, lots in (("training", (n_labeled > 0) & (n_test == 0)), ("test", n_test > 0)):
        if not lots.any():
            out[name] = {"lots": 0}
            continue
        share = n_labeled[lots] / wafers[lots]
        out[name] = {
            "lots": int(lots.sum()),
            "median_share_of_wafers_labeled": round(float(np.median(share)), 6),
            "fully_labeled_lots": round(float(np.mean(share == 1)), 6),
            "lots_without_none_label": round(float(np.mean(n_none[lots] == 0)), 6),
        }
    return out


# How Training saw each test wafer's product; 'none' coverage, not mere presence, is what matters.
COVERAGE = (
    "product not in Training",
    "in Training as defect wafers only",
    "in Training with 1 to 999 'none' wafers",
    "in Training with 1,000 or more 'none' wafers",
)


def none_coverage(train_dies: np.ndarray, train_y: np.ndarray, dies: np.ndarray) -> np.ndarray:
    """Index into COVERAGE for each wafer in `dies` (die count stands in for the product)."""
    prods, n_none = np.unique(train_dies[train_y == 0], return_counts=True)
    cat = np.zeros(len(dies), np.int64)
    cat[np.isin(dies, train_dies)] = 1
    cat[np.isin(dies, prods[n_none < 1000])] = 2
    cat[np.isin(dies, prods[n_none >= 1000])] = 3
    return cat


def band_fail_rate(maps: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Fail-die share per map inside the ring lo <= r < hi (r = 1 at the map's inscribed circle)."""
    n = maps.shape[1]
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - (n - 1) / 2, xx - (n - 1) / 2) / (n / 2)
    ring = (r >= lo) & (r < hi)
    dies = ((maps > 0) & ring).sum(axis=(1, 2))
    return ((maps == 2) & ring).sum(axis=(1, 2)) / np.maximum(dies, 1)


# Simple strength scores for the two radial patterns: how much more the pattern's region fails.
STRENGTH = {
    "Center": ("center (r < 0.3) minus outer (0.3 to 0.9) fail rate", (0.0, 0.3), (0.3, 0.9)),
    "Edge-Ring": ("edge (r >= 0.8) minus inner (r < 0.6) fail rate", (0.8, 1.01), (0.0, 0.6)),
}


def pattern_strength(maps: np.ndarray, pattern: str) -> np.ndarray:
    _, region, rest = STRENGTH[pattern]
    return band_fail_rate(maps, *region) - band_fail_rate(maps, *rest)


def _share(part: int, total: int) -> float | None:
    return round(float(part / total), 6) if total else None


def _median(values: np.ndarray) -> float | None:
    return round(float(np.median(values)), 6) if len(values) else None


def run(
    cfg: Config,
    weighting: str,
    seeds: tuple[int, ...] = SEEDS,
    extra_none: str = "none",
    inputs: str = "raw",
) -> dict[str, Any]:
    a = load_arrays(cfg.arrays_path)
    y, is_test = a["y"], a["is_test"]
    dies = a["w_dies"][a["w_label"] >= 0]
    counts = np.bincount
    train_counts = counts(y[~is_test], minlength=len(CLASSES)).astype(float)
    test_counts = counts(y[is_test], minlength=len(CLASSES)).astype(float)
    # die count per wafer stands in for the product (one die layout per product)
    seen = np.isin(dies[is_test], np.unique(dies[~is_test]))
    y_test = y[is_test]
    full = fully_labeled_lot(a["w_lot"], a["w_label"])[a["w_label"] >= 0]
    coverage = none_coverage(dies[~is_test], y[~is_test], dies[is_test])
    tr_none_prods, tr_none_n = np.unique(dies[~is_test & (y == 0)], return_counts=True)
    out: dict[str, Any] = {
        "weighting": weighting,
        **({"extra_none": extra_none} if extra_none != "none" else {}),
        **({"input": inputs} if inputs != "raw" else {}),
        "seeds": list(seeds),
        "matched_detection": MATCHED_DETECTION,
        "product_proxy": "dies per wafer",
        "test_wafers_with_seen_product": round(float(seen.mean()), 6),
        "labeling": labeling_by_split(a),
        "training_none_products": {
            "products": int(len(tr_none_prods)),
            "products_with_1000_or_more": int((tr_none_n >= 1000).sum()),
            "share_of_none_in_those": _share(tr_none_n[tr_none_n >= 1000].sum(), tr_none_n.sum()),
            "share_of_defects_from_products_without_none": _share(
                (~np.isin(dies[~is_test & (y > 0)], tr_none_prods)).sum(),
                (~is_test & (y > 0)).sum(),
            ),
        },
        "test_none_by_coverage": {
            name: int(((y_test == 0) & (coverage == i)).sum()) for i, name in enumerate(COVERAGE)
        },
        "pattern_strength": {},
        "per_seed": [],
    }
    x = a["X"]
    strength = {}
    for pattern, (definition, _, _) in STRENGTH.items():
        c = CLASSES.index(pattern)
        strength[pattern] = pattern_strength(x[is_test & (y == c)], pattern)
        out["pattern_strength"][pattern] = {
            "score": definition,
            "training_median": _median(pattern_strength(x[~is_test & (y == c)], pattern)),
            "test_median": _median(strength[pattern]),
        }
    flagged_by_seed: list[np.ndarray] = []
    confusions: list[np.ndarray] = []
    for seed in seeds:
        name = run_name(weighting, seed, extra_none, inputs)
        run_file = cfg.results_dir / "runs" / f"{name}.json"
        r = json.loads(run_file.read_text(encoding="utf-8"))
        pred_file = predictions_path(cfg, weighting, seed, extra_none, inputs)
        with np.load(pred_file, allow_pickle=False) as f:
            pred = f["test"].astype(np.int64)
            p_none = f["test_p_none"] if "test_p_none" in f.files else None
            va, val_pred = f["val_index"], f["val"].astype(np.int64)
        if len(pred) != len(y_test):
            raise ValueError(f"seed {seed}: {len(pred)} predictions for {len(y_test)} test wafers")
        flagged_by_seed.append(pred[y_test == 0] > 0)
        confusions.append(np.asarray(r["test"]["confusion"]))
        matched = (
            {}
            if p_none is None
            else {
                "test_none_flagged_at_matched_detection": false_alarm_at_detection(
                    p_none, y_test, coverage, COVERAGE, MATCHED_DETECTION
                )
            }
        )
        out["per_seed"].append(
            {
                **matched,
                "seed": seed,
                "extra_none_wafers": r.get("extra_none_wafers", 0),
                "validation_macro_f1_9": r["validation"]["macro_f1_9"],
                "test_macro_f1_9": r["test"]["macro_f1_9"],
                "test_macro_f1_9_training_class_mix": round(
                    prior_reweighted(r["test"]["confusion"], train_counts, test_counts), 6
                ),
                "test_seen_product": group_metrics(y_test[seen], pred[seen]),
                "test_unseen_product": group_metrics(y_test[~seen], pred[~seen]),
                "test_by_none_coverage": {
                    name: group_metrics(y_test[coverage == i], pred[coverage == i])
                    for i, name in enumerate(COVERAGE)
                },
                "validation_fully_labeled_lots": group_metrics(y[va][full[va]], val_pred[full[va]]),
                "validation_partly_labeled_lots": group_metrics(
                    y[va][~full[va]], val_pred[~full[va]]
                ),
                "test_all": group_metrics(y_test, pred),
                "test_recall": {
                    c: r["test"]["per_class"][c]["recall"] for c in ("Center", "Scratch")
                },
                "test_strength_found_vs_missed": {
                    pattern: {
                        "found": int((pred[y_test == c] == c).sum()),
                        "found_median": _median(strength[pattern][pred[y_test == c] == c]),
                        "missed_median": _median(strength[pattern][pred[y_test == c] != c]),
                    }
                    for pattern in STRENGTH
                    for c in [CLASSES.index(pattern)]
                },
            }
        )
    pooled = run_name(weighting, 0, extra_none, inputs).removesuffix("_seed0")
    plot_confusion(
        np.sum(confusions, axis=0).tolist(),
        f"{pooled}, test, seeds {', '.join(map(str, seeds))} pooled",
        cfg.results_dir / "figures" / f"confusion_{pooled}_pooled.png",
    )
    if extra_none == "none" and inputs == "raw":
        flagged = np.zeros(len(y_test))
        flagged[y_test == 0] = np.mean(flagged_by_seed, axis=0)
        points = coverage_points(
            dies[~is_test], y[~is_test], dies[is_test], y_test, flagged, MIN_TEST_NONE
        )
        out["none_coverage_points"] = points
        plot_coverage(points, cfg.results_dir / "figures" / "none_coverage_vs_false_alarm.png")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--weighting", choices=["none", "inv_sqrt"], default="none")
    ap.add_argument("--extra-none", choices=EXTRA_NONE, default="none")
    ap.add_argument("--input", choices=INPUTS, default="raw")
    args = ap.parse_args()
    cfg = load_config(args.config)
    result = run(cfg, args.weighting, extra_none=args.extra_none, inputs=args.input)
    suffix = "" if args.extra_none == "none" else f"_{args.extra_none}"
    suffix += "" if args.input == "raw" else f"_input_{args.input}"
    path = cfg.results_dir / f"shift{suffix}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
