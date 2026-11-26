import math

import numpy as np

from wm811k.spc import laney_p_chart, lot_counts, p_chart, pattern_mix, run


def test_lots_sorted_by_number_not_text():
    lots, n, d = lot_counts(
        np.array(["lot10", "lot2", "lot2"]), np.array([5, 3, 4]), np.array([1, 0, 2])
    )
    assert lots.tolist() == ["lot2", "lot10"]
    assert n.tolist() == [7, 5] and d.tolist() == [2, 1]


def test_p_chart_limits_by_hand():
    n, d = np.array([100, 100, 400]), np.array([10, 30, 20])
    c = p_chart(n, d)
    assert c["pbar"] == 60 / 600
    s100 = math.sqrt(0.1 * 0.9 / 100)
    assert math.isclose(c["ucl"][0], 0.1 + 3 * s100)
    assert c["lcl"][0] == max(0.1 - 3 * s100, 0.0)
    # lot 2: 0.30 > UCL 0.19; lot 3: 0.05 < LCL 0.1 - 3 * 0.015 = 0.055
    assert c["out"].tolist() == [False, True, True]


def test_laney_widens_limits_when_lots_vary_more_than_binomial():
    n = np.full(6, 10_000)
    d = np.array([500, 1500, 800, 1200, 600, 1400])
    plain, laney = p_chart(n, d), laney_p_chart(n, d)
    assert plain["out"].all()  # huge n makes plain limits tiny: every lot alarms
    assert laney["sigma_z"] > 1
    assert not laney["out"].any()
    z = (d / n - plain["pbar"]) / np.sqrt(plain["pbar"] * (1 - plain["pbar"]) / n)
    assert math.isclose(laney["sigma_z"], np.mean(np.abs(np.diff(z))) / 1.128)


def test_pattern_mix_counts_labeled_wafers_of_flagged_lots():
    mix = pattern_mix(np.array(["a"]), np.array(["a", "a", "b", "a"]), np.array([1, -1, 1, 4]))
    assert mix["Center"] == 1 and mix["Edge-Ring"] == 1 and sum(mix.values()) == 2


def test_run_reports_both_charts():
    a = {
        "w_lot": np.array(["lot1", "lot2", "lot3"]),
        "w_dies": np.array([100, 100, 0]),
        "w_fail": np.array([5, 50, 0]),
        "w_label": np.array([0, 1, -1]),
    }
    r = run(a)
    assert r["lots"] == 2  # a lot with no dies is dropped
    assert r["p_chart"]["out_of_control_lots"] == 2
    assert set(r) >= {"p_chart", "laney_p_chart"}
