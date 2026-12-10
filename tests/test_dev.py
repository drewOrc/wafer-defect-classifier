import dataclasses

import numpy as np
import pytest

from tests.test_pipeline import _setup
from wm811k import dev
from wm811k.data import save_arrays


def test_test_rows_never_reach_the_development_run(tmp_path):
    cfg, arrays = _setup(tmp_path)
    poisoned = dict(arrays)
    poisoned["y"] = np.where(arrays["is_test"], 99, arrays["y"])  # crashes scoring if used
    poisoned["X"] = np.where(arrays["is_test"][:, None, None], 7, arrays["X"]).astype(np.uint8)
    # one proxy per lot, so lots form separate groups (synthetic die counts vary per wafer)
    poisoned["w_dies"] = (100 + np.arange(len(arrays["y"])) // 8).astype(np.int32)
    save_arrays(tmp_path / "p.npz", poisoned)
    cfg = dataclasses.replace(cfg, arrays_path=tmp_path / "p.npz")
    r = dev.run(cfg, 42, dev.BASELINE)
    assert sum(r["wafers"].values()) == int((~arrays["is_test"]).sum())
    assert (cfg.results_dir / "dev" / "baseline_seed42.json").exists()
    assert np.asarray(r["dev"]["confusion"]).sum() == r["wafers"]["dev"]
    p = np.load(tmp_path / "dev_predictions" / "baseline_seed42.npz")
    assert len(p["index"]) == len(p["pred"]) == r["wafers"]["dev"]
    assert (np.asarray(r["dev"]["confusion"]).diagonal().sum()) == (p["y"] == p["pred"]).sum()


def test_lot_proxy_groups_join_lots_that_share_a_proxy():
    lots = np.array(["a", "a", "b", "c", "d"])
    dies = np.array([100, 200, 200, 300, 300])
    g = dev.lot_proxy_groups(lots, dies)
    assert g[0] == g[1] == g[2]  # a holds 100 and 200, b holds 200
    assert g[3] == g[4] != g[0]  # c and d share 300


def test_dev_split_keeps_lots_and_proxies_whole_and_folds_differ_by_seed():
    y = np.tile([0, 0, 0, 1], 100)
    lots = np.repeat(np.arange(50), 8)
    dies = 100 + np.repeat(np.arange(50), 8) % 20  # 20 proxies, each over several lots
    folds = []
    for seed in (42, 43, 44):
        tr, va, dv = dev.dev_split(y, lots, dies, seed)
        assert len(tr) + len(va) + len(dv) == len(y)
        for a, b in ((tr, va), (tr, dv), (va, dv)):
            assert not set(lots[a]) & set(lots[b])
        assert not set(dies[dv]) & set(dies[np.concatenate([tr, va])])
        folds.append(set(dv))
    assert not folds[0] & folds[1] and not folds[1] & folds[2]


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
    # higher F1 bought with more than 2 points more false alarms is not eligible
    assert dev.select({"baseline": base, "a": _runs(0.50, 0.25, 0.9)}) == "baseline"
    assert dev.select({"baseline": base, "a": _runs(0.45, 0.215, 0.1)}) == "a"
    # within 0.005 of the best F1 counts as a tie; focus recall decides
    tied = {"baseline": base, "a": _runs(0.45, 0.1, 0.2), "b": _runs(0.447, 0.2, 0.5)}
    assert dev.select(tied) == "b"


def test_final_test_scores_test_once_and_refuses_a_second_run(tmp_path):
    cfg, arrays = _setup(tmp_path)
    r = dev.final_test(cfg, 42)
    assert r["wafers"]["test"] == int(arrays["is_test"].sum())
    assert sum(map(sum, r["test"]["confusion"])) == int(arrays["is_test"].sum())
    with pytest.raises(SystemExit, match="once"):
        dev.final_test(cfg, 42)


def test_late_split_holds_out_every_lot_from_the_cutoff_and_trains_only_on_earlier_lots():
    nums = np.repeat(np.arange(dev.LATE_FROM - 30, dev.LATE_FROM + 10), 5)
    lots = np.array([f"lot{n}" for n in nums])
    y = np.tile([0, 1, 0, 5, 0], 40)
    tr, va, held = dev.late_split(y, lots, 42)
    assert set(nums[held]) == set(range(dev.LATE_FROM, dev.LATE_FROM + 10))
    assert (nums[np.concatenate([tr, va])] < dev.LATE_FROM).all()
    assert len(tr) + len(va) + len(held) == len(y)
    assert not set(lots[tr]) & set(lots[va])
