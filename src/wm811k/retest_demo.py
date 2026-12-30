"""Retest accounting on two public STDF demo files: aggregate counts and figures only.

No licence is stated for the files, so they stay out of the repo and CI, and nothing that
identifies a wafer or a single die is written (docs/retest-yield.md)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from wm811k.retest import summarize
from wm811k.stdf import parse
from wm811k.yield_loss import BLUE, INK, MUTED, _save, _style

UPSTREAM = "https://github.com/cmars/pystdf"
COMMIT = "2215079c00e2f7b4c0be133baef4bf2a70d25859"
SHA256 = {
    "demofile.stdf": "7f9e492c365239a33491dcdaf5bf43939f202536d2f945e10f1985d0254e8952",
    "lot2.stdf": "e2a77df87fbf97c17e8e1a48bb4a702aa2307e1ce6abb41291022269af085958",
}
YIELDS = {
    "record_pass_rate": "Record pass rate",
    "first_pass": "First-pass yield",
    "last_attempt": "Last-attempt yield",
}
LIGHT_BLUE = "#9dc8f7"


def aggregate(s: dict[str, Any]) -> dict[str, Any]:
    """The part of a summary that is published: counts over the whole file, no IDs."""
    rtst = [w["file"]["rtst_cnt"] for w in s["wafers"]]
    return {
        "records": s["records"],
        "dies": s["dies"],
        "net_change": s["net_change"],
        "yield": {k: None if v is None else round(v, 6) for k, v in s["yield"].items()},
        "recovery": s["recovery"],
        "retest_links": s["retest_links"],
        "wafers": len(s["wafers"]),
        "wrr_retest_count": None if None in rtst else sum(rtst),
        "hard_bin_summary_matches": (s["bin_summary_check"]["hard"] or {}).get("matches"),
    }


def run(folder: Path) -> dict[str, Any]:
    files = {}
    for name, expected in SHA256.items():
        path = folder / name
        if not path.exists():
            raise SystemExit(f"{path} not found; docs/retest-yield.md says where to get it")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise SystemExit(f"{path}: SHA-256 {digest}, expected {expected}")
        files[name] = {
            "source": f"{UPSTREAM}/blob/{COMMIT}/data/{name}",
            "sha256": digest,
            "bytes": len(data),
            **aggregate(summarize(parse(data))),
        }
    return {"files": files}


def plot_yields(files: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(files), figsize=(10, 2.9), sharey=True)
    for ax, (name, f) in zip(axes, files.items(), strict=True):
        values = [f["yield"][k] * 100 for k in YIELDS]
        bars = ax.barh(list(YIELDS.values()), values, height=0.55, color=BLUE)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, fontsize=10)
        ax.set_title(
            f"{name}: {f['records']['total']:,} records, {f['dies']['total']:,} dies",
            loc="left",
            color=INK,
            fontsize=11,
        )
        ax.set_xlim(0, 115)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xlabel("% passing", color=MUTED)
        _style(ax, "x")
    axes[0].invert_yaxis()
    _save(fig, path)


def plot_recovery(files: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(files), figsize=(10, 4.2), sharey=True)
    for ax, (name, f) in zip(axes, files.items(), strict=True):
        rows = sorted(
            f["recovery"]["by_first_hard_bin"].items(), key=lambda kv: -kv[1]["first_fail"]
        )
        bins = [b for b, _ in rows]
        passed = [r["last_attempt_pass"] for _, r in rows]
        failing = [r["first_fail"] - r["last_attempt_pass"] for _, r in rows]
        kw = {"width": 0.65, "edgecolor": "white", "linewidth": 1.5}
        ax.bar(bins, passed, color=BLUE, label="passed on the last attempt", **kw)
        top = ax.bar(
            bins, failing, bottom=passed, color=LIGHT_BLUE, label="still not passing", **kw
        )
        labels = [f"{r['last_attempt_pass']}/{r['first_fail']}" for _, r in rows]
        ax.bar_label(top, labels=labels, padding=3, color=INK, fontsize=9)
        ax.set_title(name, loc="left", color=INK, fontsize=11)
        ax.set_xlabel(
            "hard bin of the first attempt (label: passed last / failed first)", color=MUTED
        )
        ax.margins(y=0.1)
        _style(ax, "y")
    axes[0].set_ylabel("dies that failed first", color=MUTED)
    axes[1].legend(frameon=False, loc="upper right", labelcolor=MUTED)
    _save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stdf-dir", type=Path, default=Path("data/stdf"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    result = run(args.stdf_dir)
    path = args.results / "retest.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_yields(result["files"], args.results / "figures" / "retest_yield.png")
    plot_recovery(result["files"], args.results / "figures" / "retest_recovery.png")
    print(f"wrote {path} and 2 figures to {args.results / 'figures'}")


if __name__ == "__main__":
    main()
