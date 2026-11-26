"""p-chart and Laney p' chart on lot fail-die fractions (docs/PLAN.md AC6)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from wm811k import CLASSES
from wm811k.config import load_config
from wm811k.data import load_arrays

D2 = 1.128  # bias constant for a moving range of 2


def lot_counts(
    w_lot: np.ndarray, w_dies: np.ndarray, w_fail: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dies and fail dies per lot, lots in lot-number order (WM-811K has no timestamps)."""
    lots, inverse = np.unique(w_lot, return_inverse=True)
    n = np.bincount(inverse, weights=w_dies).astype(np.int64)
    d = np.bincount(inverse, weights=w_fail).astype(np.int64)
    key = [(int(m.group()) if (m := re.search(r"\d+", s)) else -1, s) for s in lots]
    order = np.array(sorted(range(len(lots)), key=lambda i: key[i]), dtype=np.int64)
    return lots[order], n[order], d[order]


def p_chart(n: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray | float]:
    p = d / n
    pbar = float(d.sum() / n.sum())
    sigma = np.sqrt(pbar * (1 - pbar) / n)
    ucl, lcl = pbar + 3 * sigma, np.maximum(pbar - 3 * sigma, 0.0)
    return {"p": p, "pbar": pbar, "ucl": ucl, "lcl": lcl, "out": (p > ucl) | (p < lcl)}


def laney_p_chart(n: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray | float]:
    """Laney (2002): widens p-chart limits by the observed spread of z-scores (overdispersion)."""
    base = p_chart(n, d)
    sigma = np.sqrt(base["pbar"] * (1 - base["pbar"]) / n)
    z = (base["p"] - base["pbar"]) / sigma
    sigma_z = float(np.mean(np.abs(np.diff(z))) / D2)
    ucl = base["pbar"] + 3 * sigma * sigma_z
    lcl = np.maximum(base["pbar"] - 3 * sigma * sigma_z, 0.0)
    p = base["p"]
    return {
        "p": p,
        "pbar": base["pbar"],
        "sigma_z": sigma_z,
        "ucl": ucl,
        "lcl": lcl,
        "out": (p > ucl) | (p < lcl),
    }


def pattern_mix(flagged_lots: np.ndarray, w_lot: np.ndarray, w_label: np.ndarray) -> dict[str, int]:
    """Labeled defect patterns on the wafers of the flagged lots."""
    mask = np.isin(w_lot, flagged_lots) & (w_label >= 0)
    counts = np.bincount(w_label[mask], minlength=len(CLASSES))
    return {c: int(counts[i]) for i, c in enumerate(CLASSES)}


def run(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    lots, n, d = lot_counts(arrays["w_lot"], arrays["w_dies"], arrays["w_fail"])
    keep = n > 0
    lots, n, d = lots[keep], n[keep], d[keep]
    out: dict[str, Any] = {"lots": int(len(lots)), "order": "lot number (no timestamps)"}
    for name, chart in (("p_chart", p_chart(n, d)), ("laney_p_chart", laney_p_chart(n, d))):
        flagged = lots[chart["out"]]
        out[name] = {
            "pbar": round(chart["pbar"], 6),
            "out_of_control_lots": int(chart["out"].sum()),
            "out_of_control_share": round(float(chart["out"].mean()), 6),
            "pattern_mix_of_flagged_lots": pattern_mix(flagged, arrays["w_lot"], arrays["w_label"]),
        }
        if "sigma_z" in chart:
            out[name]["sigma_z"] = round(chart["sigma_z"], 6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    cfg = load_config(ap.parse_args().config)
    result = run(load_arrays(cfg.arrays_path))
    path = cfg.results_dir / "spc.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{result['lots']} lots: p-chart flags {result['p_chart']['out_of_control_lots']}, "
        f"Laney p' flags {result['laney_p_chart']['out_of_control_lots']} -> {path}"
    )


if __name__ == "__main__":
    main()
