"""LSWMD.pkl -> data/wm811k_64.npz and results/data_summary.json (docs/PLAN.md AC0)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wm811k.config import load_config
from wm811k.data import (
    build_arrays,
    check_counts,
    safe_load_pickle,
    save_arrays,
    sha256_of,
    summarize,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    cfg = load_config(ap.parse_args().config)
    sha = sha256_of(cfg.pickle_path)
    if cfg.pickle_sha256 and sha != cfg.pickle_sha256:
        print(f"error: {cfg.pickle_path} SHA-256 {sha} != pinned {cfg.pickle_sha256}")
        return 1
    df = safe_load_pickle(cfg.pickle_path)
    arrays = build_arrays(df, cfg.image_size)
    summary = summarize(arrays, sha)
    out = cfg.results_dir / "data_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if problems := check_counts(summary):
        print("error: " + "; ".join(problems) + f" (summary written to {out})")
        return 1
    save_arrays(cfg.arrays_path, arrays)
    print(
        f"ok: {summary['total_wafers']} wafers, {summary['labeled_wafers']} labeled -> "
        f"{cfg.arrays_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
