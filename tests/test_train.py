import numpy as np
import pytest
import torch

from wm811k.train import class_weights, fit, predict, set_determinism, split_train_val


def _synthetic(n: int, seed: int):
    """Class 1 (Center): fails in the middle; class 4 (Edge-Ring): fails on the border."""
    rng = np.random.default_rng(seed)
    x = np.ones((n, 16, 16), np.uint8)
    y = np.where(np.arange(n) % 2 == 0, 1, 4)
    for i in range(n):
        if y[i] == 1:
            x[i, 6:10, 6:10] = 2
        else:
            x[i, [0, -1], :] = 2
            x[i, :, [0, -1]] = 2
        x[i][rng.random((16, 16)) < 0.05] = 2
    return x, y


def _train(seed):
    set_determinism(seed, threads=2)
    x, y = _synthetic(120, 0)
    tr, va = split_train_val(y, np.arange(len(y)) // 4, 0.25, seed)
    model, history = fit(
        x[tr],
        y[tr],
        x[va],
        y[va],
        epochs=3,
        batch_size=32,
        learning_rate=0.01,
        weighting="inv_sqrt",
        seed=seed,
    )
    return model, history, predict(model, x[va], 32), y[va]


def test_same_seed_gives_identical_weights_and_history():
    m1, h1, p1, _ = _train(42)
    m2, h2, p2, _ = _train(42)
    assert h1 == h2
    np.testing.assert_array_equal(p1, p2)
    for (k, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items(), strict=True):
        assert torch.equal(a, b), k


def test_learns_the_synthetic_patterns():
    _, history, pred, truth = _train(42)
    assert np.mean(pred == truth) > 0.9, history


def test_inverse_sqrt_weights_favor_rare_classes_and_skip_absent_ones():
    w = class_weights(np.array([0] * 100 + [1] * 4), "inv_sqrt")
    assert float(w[1] / w[0]) == pytest.approx(5.0)
    assert w[2] == 0.0
    assert torch.equal(class_weights(np.array([0, 1]), "none"), torch.ones(9))


def test_split_keeps_each_lot_on_one_side_and_is_seeded():
    y = np.array([0] * 150 + [1] * 50)
    lots = np.arange(200) // 5  # 40 lots of 5 wafers; lots 30 to 39 hold class 1
    tr1, va1 = split_train_val(y, lots, 0.1, 42)
    tr2, va2 = split_train_val(y, lots, 0.1, 42)
    np.testing.assert_array_equal(va1, va2)
    assert not set(lots[tr1]) & set(lots[va1])
    assert np.sum(y[va1] == 1) > 0 and 10 <= len(va1) <= 30
