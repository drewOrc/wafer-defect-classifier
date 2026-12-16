import math

import numpy as np
import pytest

from wm811k import CLASSES
from wm811k.yield_loss import MIN_BASELINE_NONE, baseline_rate, lot_bootstrap, pattern_loss, run

CENTER, SCRATCH = CLASSES.index("Center"), CLASSES.index("Scratch")


def _wafers(*groups):
    """(wafers, dies, fail dies, label) per group -> dies, fail, label arrays."""
    return tuple(np.array([g[i] for g in groups for _ in range(g[0])]) for i in (1, 2, 3))


def test_baseline_is_per_proxy_die_weighted_and_absent_below_the_minimum():
    few = MIN_BASELINE_NONE - 1
    dies, fail, label = _wafers(
        (MIN_BASELINE_NONE, 100, 10, 0), (30, 100, 20, 0), (few, 500, 50, 0), (1, 100, 90, CENTER)
    )
    rate = baseline_rate(dies, fail, label)
    assert np.allclose(rate[dies == 100], 0.15)  # the defect wafer does not move its own baseline
    assert np.isnan(rate[dies == 500]).all()


def test_pattern_loss_by_hand():
    dies, fail, label = _wafers(
        (30, 100, 10, 0),  # baseline 10%
        (2, 100, 60, CENTER),  # excess 50 each
        (1, 100, 30, SCRATCH),  # excess 20
        (1, 999, 300, SCRATCH),  # no normal wafer of this product: observed only
    )
    r = pattern_loss(dies, fail, label)
    center, scratch = r["patterns"]["Center"], r["patterns"]["Scratch"]
    assert set(r["patterns"]) == {"Center", "Scratch"}
    assert (center["wafers"], center["fail_dies"], center["fail_dies_per_wafer"]) == (2, 120, 60)
    assert math.isclose(center["fail_die_share"], 120 / 450, abs_tol=1e-6)
    assert math.isclose(center["excess_dies"], 100, abs_tol=1e-6)
    assert math.isclose(center["excess_share"], 100 / 120, abs_tol=1e-6)
    assert math.isclose(scratch["excess_dies"], 20, abs_tol=1e-6)
    assert scratch["baseline_coverage"] == 0.5 and center["baseline_coverage"] == 1
    assert math.isclose(scratch["fail_rate"], 330 / 1099, abs_tol=1e-6)
    assert math.isclose(r["none_share_of_fail_dies"], 300 / 750, abs_tol=1e-6)


def test_lot_bootstrap_redraws_whole_lots_and_repeats_with_its_seed():
    dies, fail, label = _wafers((30, 100, 10, 0), (2, 100, 60, CENTER), (2, 100, 40, SCRATCH))
    one_lot = np.zeros(len(dies), int)
    same = lot_bootstrap(dies, fail, label, one_lot, 5, seed=1)
    share = pattern_loss(dies, fail, label)["patterns"]["Center"]["excess_share"]
    # a single lot can only be redrawn as itself, so there is no spread at all
    assert same["lots"] == 1 and same["excess_share_95"]["Center"] == [share, share]
    assert same["ranked_first"] == {"Center": 1.0, "Scratch": 0.0}
    # 'none' wafers in every lot, the patterns in different ones: now the share moves
    lot = np.array([*[i % 10 for i in range(30)], 0, 0, 1, 1])
    a, b, c = (lot_bootstrap(dies, fail, label, lot, 50, seed=s) for s in (1, 1, 2))
    low, high = a["excess_share_95"]["Center"]
    assert low < share < high
    assert a == b and a != {**c, "seed": 1}


def test_negative_excess_is_kept_and_missing_baselines_can_be_filled():
    dies, fail, label = _wafers(
        (30, 100, 10, 0),
        (1, 100, 60, CENTER),  # +50
        (1, 100, 5, CENTER),  # -5, kept
        (1, 100, 30, SCRATCH),  # +20
        (1, 1000, 300, SCRATCH),  # no baseline; +200 at the overall 'none' rate of 10%
    )
    p = pattern_loss(dies, fail, label)["patterns"]
    assert math.isclose(p["Center"]["excess_dies"], 45, abs_tol=1e-6)
    assert math.isclose(p["Center"]["excess_share"], 45 / 65, abs_tol=1e-6)
    assert math.isclose(p["Scratch"]["excess_share_filled"], 220 / 265, abs_tol=1e-6)


def test_lot_bootstrap_interval_matches_the_exact_distribution():
    # two lots, one pattern each, so a resample is AA, AB or BA, or BB: Center's share is
    # 1, 1/2 or 0 with chance 1/4, 1/2, 1/4 and the interval must run the full range
    dies, fail, label = _wafers((60, 100, 10, 0), (1, 100, 60, CENTER), (1, 100, 60, SCRATCH))
    lot = np.array([i % 2 for i in range(60)] + [0, 1])
    b = lot_bootstrap(dies, fail, label, lot, 400, seed=3)
    assert b["excess_share_95"] == {"Center": [0.0, 1.0], "Scratch": [0.0, 1.0]}


def test_bootstrap_interval_covers_95_percent(monkeypatch):
    # shares 0.000 to 1.000 in equal steps: the 2.5% and 97.5% points are 0.025 and 0.975
    steps = iter(np.linspace(0, 1, 1001))

    def fake(*_):
        s = next(steps)
        return {"patterns": {"Center": {"excess_share": s}, "Scratch": {"excess_share": 1 - s}}}

    monkeypatch.setattr("wm811k.yield_loss.pattern_loss", fake)
    b = lot_bootstrap(*_wafers((1, 9, 1, CENTER), (1, 9, 1, SCRATCH)), np.array([0, 1]), 1001, 0)
    assert b["excess_share_95"]["Center"] == [0.025, 0.975]


@pytest.mark.parametrize("test_fail", [40, 70])
def test_run_uses_each_split_own_wafers_and_skips_unlabeled(test_fail):
    dies, fail, label = _wafers((30, 100, 10, 0), (1, 100, 50, CENTER))
    unlabeled = np.array([100]), np.array([100]), np.array([-1])
    test = _wafers((30, 100, 20, 0), (1, 100, test_fail, CENTER))
    parts = list(zip((dies, fail, label), unlabeled, test, strict=True))
    arrays = dict(
        zip(("w_dies", "w_fail", "w_label"), (np.concatenate(p) for p in parts), strict=True)
    )
    arrays["w_lot"] = np.array(["a"] * 15 + ["b"] * 17 + ["c"] * 31)
    arrays["is_test"] = np.arange(62) >= 31  # aligned with labeled wafers only
    r = run(arrays)
    assert math.isclose(r["training"]["patterns"]["Center"]["excess_dies"], 40, abs_tol=1e-6)
    assert math.isclose(
        r["test"]["patterns"]["Center"]["excess_dies"], test_fail - 20, abs_tol=1e-6
    )
    # the one Test lot, not Training's two
    assert r["test_lot_bootstrap"]["lots"] == 1
    assert r["training"]["labeled_wafers"] == r["test"]["labeled_wafers"] == 31
