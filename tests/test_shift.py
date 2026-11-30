import numpy as np
import pytest
from sklearn.metrics import f1_score

from wm811k.shift import f1_from_confusion, group_metrics, prior_reweighted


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
