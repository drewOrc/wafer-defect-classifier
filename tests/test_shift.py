import numpy as np
import pytest
from sklearn.metrics import f1_score

from wm811k.shift import (
    coverage_points,
    f1_from_confusion,
    false_alarm_at_detection,
    fully_labeled_lot,
    group_metrics,
    labeling_by_split,
    none_coverage,
    pattern_strength,
    prior_reweighted,
)


def _confusion(y, p):
    m = np.zeros((9, 9))
    np.add.at(m, (y, p), 1)
    return m


def test_f1_from_confusion_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 9, 300), rng.integers(0, 9, 300)
    expected = f1_score(y, p, labels=list(range(9)), average="macro", zero_division=0)
    assert f1_from_confusion(_confusion(y, p), list(range(9))) == pytest.approx(expected)


def test_reweighting_is_identity_when_class_mix_is_equal():
    y = np.array([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8])
    p = np.array([0, 1, 1, 1, 2, 0, 3, 4, 5, 6, 7, 8])
    m = _confusion(y, p)
    counts = np.bincount(y, minlength=9).astype(float)
    assert prior_reweighted(m.tolist(), counts, counts) == pytest.approx(
        f1_from_confusion(m, list(range(9)))
    )


def test_reweighting_shrinks_false_alarms_when_none_is_rarer_in_training():
    # 90 'none' with 10 false alarms as class 1, 10 true class-1 wafers all found
    y = np.array([0] * 90 + [1] * 10)
    p = np.array([0] * 80 + [1] * 10 + [1] * 10)
    m = _confusion(y, p).tolist()
    test = np.bincount(y, minlength=9).astype(float)
    test[2:] = 1  # every class needs a count to define its weight
    train = test.copy()
    train[0] = 10  # Training has far fewer 'none'
    # class 1 precision is 10/20 as tested; with Training's mix the 10 false alarms shrink
    m_w = np.asarray(m) * ((train / train.sum()) / (test / test.sum()))[:, None]
    assert m_w[1, 1] / m_w[:, 1].sum() > 10 / 20
    assert prior_reweighted(m, train, test) > prior_reweighted(m, test, test)


def test_group_metrics_counts_false_alarms_and_defect_recall():
    y = np.array([0, 0, 0, 0, 1, 1, 4])
    p = np.array([0, 0, 1, 5, 1, 0, 4])
    g = group_metrics(y, p)
    assert g["wafers"] == 7 and g["classes_present"] == 3
    assert g["none_false_alarm"] == 0.5
    assert g["defect_recall"] == round(2 / 3, 6)


def test_reweighting_handles_classes_missing_from_test_and_refuses_missing_from_training():
    y = np.array([0, 0, 1, 1])
    m = _confusion(y, y).tolist()
    test = np.bincount(y, minlength=9).astype(float)
    train = np.array([5.0, 5.0] + [3.0] * 7)
    assert np.isfinite(prior_reweighted(m, train, test))
    with pytest.raises(ValueError, match="no Training wafers"):
        prior_reweighted(m, np.array([5.0] + [0.0] * 8), test)


def test_empty_group_reports_zero_wafers_not_nan():
    assert group_metrics(np.array([], int), np.array([], int)) == {"wafers": 0}


def test_fully_labeled_lot_marks_every_wafer_of_complete_lots():
    lots = np.array(["a", "a", "b", "b", "b"])
    labels = np.array([0, 3, 1, -1, 0])
    assert fully_labeled_lot(lots, labels).tolist() == [True, True, False, False, False]


def test_labeling_by_split():
    # lot a: Training, 1 of 2 labeled, no 'none'; lot b: Test, all labeled, has 'none'
    arrays = {
        "w_lot": np.array(["a", "a", "b", "b"]),
        "w_label": np.array([2, -1, 0, 5]),
        "is_test": np.array([False, True, True]),  # aligned with the 3 labeled wafers
    }
    r = labeling_by_split(arrays)
    assert r["training"] == {
        "lots": 1,
        "median_share_of_wafers_labeled": 0.5,
        "fully_labeled_lots": 0.0,
        "lots_without_none_label": 1.0,
    }
    assert r["test"]["fully_labeled_lots"] == 1.0 and r["test"]["lots_without_none_label"] == 0.0


def _wafer(n=32):
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - (n - 1) / 2, xx - (n - 1) / 2) / (n / 2)
    m = np.where(r < 1, 1, 0).astype(np.uint8)
    return m, r


def test_center_blob_scores_high_and_edge_ring_scores_as_edge():
    center, r = _wafer()
    center[r < 0.3] = 2
    ring, _ = _wafer()
    ring[(r >= 0.8) & (r < 1)] = 2
    clean, _ = _wafer()
    maps = np.stack([center, ring, clean])
    c = pattern_strength(maps, "Center")
    e = pattern_strength(maps, "Edge-Ring")
    assert c[0] == pytest.approx(1.0) and c[2] == 0.0 and c[1] < 0
    assert e[1] == pytest.approx(1.0) and e[2] == 0.0 and e[0] < 0


def test_none_coverage_separates_defect_only_products_from_unseen_and_well_covered():
    # product 100: 1,000 'none'; product 200: 2 'none'; product 300: defects only
    train_dies = np.array([100] * 1000 + [200, 200, 300, 300])
    train_y = np.array([0] * 1000 + [0, 0, 4, 1])
    dies = np.array([100, 200, 300, 400])
    assert none_coverage(train_dies, train_y, dies).tolist() == [3, 2, 1, 0]


def test_false_alarm_at_detection_uses_one_threshold_across_groups():
    # defects at P(none) 0.1..0.5; threshold for 80% detection is the 0.8 quantile = 0.42
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.3, 0.9, 0.35, 0.95])
    groups = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1])
    out = false_alarm_at_detection(p, y, groups, ("a", "b", "c"), 0.8)
    assert out == {"all": 0.5, "a": 0.5, "b": 0.5, "c": None}


def test_coverage_points_one_per_proxy_with_enough_test_none():
    train_dies = np.array([100, 100, 100, 200])
    train_y = np.array([0, 0, 3, 0])
    test_dies = np.array([100, 100, 100, 200, 300, 300])
    test_y = np.array([0, 0, 2, 0, 0, 0])
    flagged = np.array([1.0, 0.0, 1.0, 0.5, 1.0, 1.0])
    pts = coverage_points(train_dies, train_y, test_dies, test_y, flagged, min_test_none=2)
    assert pts == {
        "dies": [100, 300],
        "training_none": [2, 0],
        "test_none": [2, 2],
        "false_alarm": [0.5, 1.0],
    }
