import dataclasses

import numpy as np

from tests.test_pipeline import _setup
from wm811k import dev
from wm811k.data import save_arrays


def test_test_rows_never_reach_the_development_run(tmp_path):
    cfg, arrays = _setup(tmp_path)
    poisoned = dict(arrays)
    poisoned["y"] = np.where(arrays["is_test"], 99, arrays["y"])  # crashes scoring if used
    poisoned["X"] = np.where(arrays["is_test"][:, None, None], 7, arrays["X"]).astype(np.uint8)
    save_arrays(tmp_path / "p.npz", poisoned)
    cfg = dataclasses.replace(cfg, arrays_path=tmp_path / "p.npz")
    r = dev.run(cfg, 42, dev.BASELINE)
    assert sum(r["wafers"].values()) == int((~arrays["is_test"]).sum())
    assert (cfg.results_dir / "dev" / "baseline_seed42.json").exists()


def test_dev_split_keeps_lots_whole_and_parts_disjoint():
    y = np.tile([0, 0, 0, 1], 100)
    lots = np.repeat(np.arange(50), 8)
    tr, va, dv = dev.dev_split(y, lots, 42)
    assert len(np.intersect1d(tr, va)) == len(np.intersect1d(tr, dv)) == 0
    assert len(tr) + len(va) + len(dv) == len(y)
    for a, b in ((tr, va), (tr, dv), (va, dv)):
        assert not set(lots[a]) & set(lots[b])


def _runs(f1, flagged, focus):
    return [
        {
            "dev": {
                "macro_f1_8_defects": f1,
                "none_flagged_matched": {"all": flagged},
                "focus_recall": focus,
            }
        }
    ] * 3


def test_selection_rule_needs_no_worse_false_alarms_then_f1_then_focus_recall():
    base = _runs(0.40, 0.20, 0.30)
    # higher F1 bought with more false alarms is not eligible
    assert dev.select({"baseline": base, "a": _runs(0.50, 0.25, 0.9)}) == "baseline"
    assert dev.select({"baseline": base, "a": _runs(0.45, 0.20, 0.1)}) == "a"
    # within 0.005 of the best F1 counts as a tie; focus recall decides
    tied = {"baseline": base, "a": _runs(0.45, 0.1, 0.2), "b": _runs(0.447, 0.2, 0.5)}
    assert dev.select(tied) == "b"
