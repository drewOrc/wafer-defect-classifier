import numpy as np
import pytest
import torch
from torch import nn

from wm811k.model import ResidualCNN, WaferCNN, radius_grid
from wm811k.train import (
    FocalLoss,
    class_weights,
    dihedral,
    extra_none_maps,
    fit,
    predict,
    predict_with_none_prob,
    run_name,
    set_determinism,
    split_train_val,
)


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


def _arrays_with_unlabeled():
    # labeled wafers: lots a, a, b (b is the validation lot); unlabeled: one in a, two in b
    x = np.stack([np.full((2, 2), v, np.uint8) for v in (1, 2, 1)])
    return {
        "X": x,
        "y": np.array([0, 4, 0]),
        "w_lot": np.array(["a", "a", "b", "a", "b", "b"]),
        "w_label": np.array([0, 4, 0, -1, -1, -1]),
        "U": np.stack([np.full((2, 2), 9, np.uint8)] * 3),
        "u_row": np.array([3, 4, 5]),
    }


def test_unlabeled_extra_comes_only_from_training_lots():
    a = _arrays_with_unlabeled()
    tr = np.array([0, 1])  # lot a only; lot b is validation
    extra = extra_none_maps(a, tr, "unlabeled", 42)
    assert extra.shape == (1, 2, 2) and (extra == 9).all()
    assert extra_none_maps(a, tr, "none", 42).shape == (0, 2, 2)


def test_oversample_control_matches_count_and_draws_only_training_none():
    a = _arrays_with_unlabeled()
    tr = np.array([0, 1])
    extra = extra_none_maps(a, tr, "oversample", 42)
    assert len(extra) == len(extra_none_maps(a, tr, "unlabeled", 42))
    assert (extra == a["X"][0]).all()  # wafer 0 is the only Training 'none'


def test_none_probability_matches_the_predicted_class():
    torch.manual_seed(0)
    model = WaferCNN()
    maps = np.random.default_rng(0).integers(0, 3, size=(5, 16, 16)).astype(np.uint8)
    pred, p_none = predict_with_none_prob(model, maps, 2)
    assert np.array_equal(pred, predict(model, maps, 2))
    assert ((p_none >= 0) & (p_none <= 1)).all()
    assert ((p_none > 0.5) <= (pred == 0)).all()  # P(none) above half means argmax is 'none'


def test_radius_channel_adds_position_without_changing_the_input_contract():
    g = radius_grid(8)[0, 0]
    assert g.shape == (8, 8) and torch.allclose(g, g.T) and g[3:5, 3:5].max() < g[0, 0]
    torch.manual_seed(0)
    model = WaferCNN(radius_channel=True)
    maps = np.random.default_rng(0).integers(0, 3, size=(3, 16, 16)).astype(np.uint8)
    assert predict(model, maps, 2).shape == (3,)


def test_run_name_keeps_old_names_for_raw_input():
    assert run_name("none", 42) == "cnn_none_seed42"
    assert run_name("none", 42, inputs="fail_radius") == "cnn_none_input_fail_radius_seed42"


def test_dihedral_gives_the_eight_symmetries_of_the_square():
    x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(8, 1, 1, 1)
    out = dihedral(x, torch.arange(8))
    assert torch.equal(out[0], x[0])
    assert torch.equal(out[1], torch.rot90(x[0], 1, dims=(1, 2)))
    assert torch.equal(out[4], torch.flip(x[0], dims=(2,)))
    assert len({tuple(o.flatten().tolist()) for o in out}) == 8


def test_focal_loss_is_cross_entropy_at_gamma_zero_and_discounts_easy_wafers():
    logits = torch.tensor([[4.0, 0.0], [0.0, 0.0]])
    target = torch.tensor([0, 0])
    ce = nn.functional.cross_entropy(logits, target)
    assert torch.allclose(FocalLoss(gamma=0)(logits, target), ce)
    easy = FocalLoss()(logits[:1], target[:1]) / nn.functional.cross_entropy(logits[:1], target[:1])
    hard = FocalLoss()(logits[1:], target[1:]) / nn.functional.cross_entropy(logits[1:], target[1:])
    assert easy < hard


def test_residual_cnn_runs_on_both_inputs_and_is_larger_than_the_small_cnn():
    torch.manual_seed(0)
    maps = np.random.default_rng(0).integers(0, 3, size=(3, 16, 16)).astype(np.uint8)
    for radius in (False, True):
        assert predict(ResidualCNN(radius_channel=radius), maps, 2).shape == (3,)
    size = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert size(ResidualCNN()) > 4 * size(WaferCNN())


def test_cosine_schedule_trains_and_keeps_one_history_row_per_epoch():
    set_determinism(0, threads=2)
    x, y = _synthetic(80, 0)
    tr, va = split_train_val(y, np.arange(len(y)) // 4, 0.25, 0)
    _, history = fit(
        x[tr],
        y[tr],
        x[va],
        y[va],
        epochs=3,
        batch_size=32,
        learning_rate=1e-3,
        weighting="none",
        seed=0,
        cosine_lr=True,
    )
    assert [h["epoch"] for h in history] == [1, 2, 3]
