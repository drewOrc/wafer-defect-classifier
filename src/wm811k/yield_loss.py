"""Which labeled pattern takes the most dies: observed fail dies, and the net excess over
'none' wafers of the same die-count product proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wm811k import CLASSES
from wm811k.config import load_config
from wm811k.data import load_arrays

MIN_BASELINE_NONE = 30  # fewer 'none' wafers per proxy make its baseline fail rate too noisy
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 500, 42
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"


def baseline_rate(dies: np.ndarray, fail: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Per wafer: die-weighted fail rate of the 'none' wafers of its die-count proxy, NaN where
    the proxy has fewer than MIN_BASELINE_NONE of them."""
    _, inv = np.unique(dies, return_inverse=True)
    none, size = label == 0, inv.max() + 1
    count = np.bincount(inv[none], minlength=size)
    n = np.bincount(inv[none], weights=dies[none], minlength=size)
    d = np.bincount(inv[none], weights=fail[none], minlength=size)
    rate = np.divide(d, n, out=np.full(size, np.nan), where=count >= MIN_BASELINE_NONE)
    return rate[inv]


def pattern_loss(dies: np.ndarray, fail: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    """Loss per defect pattern. Excess is net (negative wafers are kept) and counts only wafers
    that have a baseline; `baseline_coverage` is the share that do. `excess_share_filled` gives
    the others the overall 'none' rate, to show how much the missing baselines matter."""
    excess = fail - baseline_rate(dies, fail, label) * dies
    matched = ~np.isnan(excess)
    defect = label > 0
    none_rate = fail[~defect].sum() / dies[~defect].sum()
    filled = np.where(matched, excess, fail - none_rate * dies)
    total_fail, total_excess = fail[defect].sum(), excess[defect & matched].sum()
    patterns = {}
    for i, c in enumerate(CLASSES):
        k = label == i
        if i == 0 or not k.any():
            continue
        patterns[c] = {
            "wafers": int(k.sum()),
            "wafer_share": round(float(k.sum() / defect.sum()), 6),
            "fail_dies": int(fail[k].sum()),
            "fail_die_share": round(float(fail[k].sum() / total_fail), 6),
            "fail_dies_per_wafer": round(float(fail[k].mean()), 6),
            "fail_rate": round(float(fail[k].sum() / dies[k].sum()), 6),
            "baseline_coverage": round(float(matched[k].mean()), 6),
            "excess_dies": round(float(excess[k & matched].sum()), 6),
            "excess_share": round(float(excess[k & matched].sum() / total_excess), 6),
            "excess_share_filled": round(float(filled[k].sum() / filled[defect].sum()), 6),
        }
    return {
        "labeled_wafers": int(len(label)),
        "none_share_of_fail_dies": round(float(fail[~defect].sum() / fail.sum()), 6),
        "none_fail_rate": round(float(none_rate), 6),
        "patterns": patterns,
    }


def lot_bootstrap(
    dies: np.ndarray, fail: np.ndarray, label: np.ndarray, lot: np.ndarray, reps: int, seed: int
) -> dict[str, Any]:
    """Spread of the excess shares when whole lots are redrawn with replacement; wafers of a lot
    are alike, so redrawing single wafers would understate it. Baselines are redone each time."""
    _, inv = np.unique(lot, return_inverse=True)
    rows = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    names = [c for i, c in enumerate(CLASSES) if i and (label == i).any()]
    shares = np.zeros((reps, len(names)))
    for r in range(reps):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        drawn = pattern_loss(dies[pick], fail[pick], label[pick])["patterns"]
        shares[r] = [drawn[c]["excess_share"] if c in drawn else 0.0 for c in names]
    low, high = np.quantile(shares, [0.025, 0.975], axis=0)
    first = np.bincount(shares.argmax(axis=1), minlength=len(names)) / reps
    return {
        "unit": "lot",
        "lots": len(rows),
        "reps": reps,
        "seed": seed,
        "excess_share_95": {
            c: [round(float(a), 6), round(float(b), 6)]
            for c, a, b in zip(names, low, high, strict=True)
        },
        "ranked_first": {c: round(float(f), 6) for c, f in zip(names, first, strict=True)},
    }


def _splits(arrays: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, ...]]:
    labeled = arrays["w_label"] >= 0
    columns = [arrays[k][labeled] for k in ("w_dies", "w_fail", "w_label", "w_lot")]
    test = arrays["is_test"]
    return {
        "training": tuple(c[~test] for c in columns),
        "test": tuple(c[test] for c in columns),
    }


def run(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    splits = _splits(arrays)
    return {
        "min_baseline_none": MIN_BASELINE_NONE,
        **{name: pattern_loss(*columns[:3]) for name, columns in splits.items()},
        "test_lot_bootstrap": lot_bootstrap(*splits["test"], BOOTSTRAP_REPS, BOOTSTRAP_SEED),
    }


def _style(ax: Any, grid: str) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pareto(patterns: dict[str, dict], path: Path) -> None:
    """Observed and excess side by side, each sorted; bars and cumulative share use one axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, key, title in (
        (axes[0], "fail_die_share", "Observed fail dies"),
        (axes[1], "excess_share", "Net excess over 'none' wafers of the same product proxy"),
    ):
        names = sorted(patterns, key=lambda c: -patterns[c][key])
        share = np.array([patterns[c][key] for c in names]) * 100
        bars = ax.bar(names, share, width=0.6, color=BLUE, label="share of pattern")
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK, fontsize=9)
        # the first cumulative point is the first bar, and a marker there would cover its label
        ax.plot(names[1:], share.cumsum()[1:], color=MUTED, lw=2, marker="o", label="cumulative")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.tick_params(axis="x", labelrotation=30)
        _style(ax, "y")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("% of the panel's total", color=MUTED)
    axes[0].legend(frameon=False, loc="center right", labelcolor=MUTED)
    _save(fig, path)


def plot_severity(patterns: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for c, p in patterns.items():
        x, y = p["wafer_share"] * 100, p["fail_dies_per_wafer"]
        ax.scatter(x, y, s=70, color=BLUE, edgecolors="white", linewidths=2, zorder=3)
        offset = (-18, -16) if c == "Scratch" else (7, 5)  # Scratch sits next to Center
        ax.annotate(c, (x, y), xytext=offset, textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(0, max(p["wafer_share"] for p in patterns.values()) * 115)
    ax.set_ylim(0, None)
    ax.set_xlabel("how often: % of defect-labeled Test wafers", color=MUTED)
    ax.set_ylabel("how bad: mean fail dies per wafer", color=MUTED)
    _style(ax, "both")
    _save(fig, path)


def plot_yield(dies: np.ndarray, fail: np.ndarray, label: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wafer_yield = {
        c: (1 - fail[label == i] / dies[label == i]) * 100
        for i, c in enumerate(CLASSES)
        if (label == i).any()
    }
    names = sorted(wafer_yield, key=lambda c: np.median(wafer_yield[c]))
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.boxplot(
        [wafer_yield[c] for c in names],
        orientation="horizontal",
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        widths=0.55,
        boxprops={"facecolor": "#9dc8f7", "edgecolor": BLUE},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
    )
    ax.set_yticks(range(1, len(names) + 1), [f"{c} ({len(wafer_yield[c]):,})" for c in names])
    ax.set_xlim(0, 100)
    ax.set_xlabel("wafer yield, % of dies passing (box: middle half; whiskers: 5 to 95%)")
    ax.xaxis.label.set_color(MUTED)
    _style(ax, "x")
    _save(fig, path)


def _save(fig: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    cfg = load_config(ap.parse_args().config)
    arrays = load_arrays(cfg.arrays_path)
    result = run(arrays)
    path = cfg.results_dir / "yield_loss.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    figures, patterns = cfg.results_dir / "figures", result["test"]["patterns"]
    plot_pareto(patterns, figures / "yield_loss_pareto.png")
    plot_severity(patterns, figures / "yield_loss_severity.png")
    plot_yield(*_splits(arrays)["test"][:3], figures / "yield_by_pattern.png")
    print(f"wrote {path} and 3 figures to {figures}")


if __name__ == "__main__":
    main()
