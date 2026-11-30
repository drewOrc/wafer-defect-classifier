"""npz -> train.run / baselines.run / spc on synthetic data, end to end."""

import dataclasses

import numpy as np

from tests.test_train import _synthetic
from wm811k import baselines, train
from wm811k.config import load_config
from wm811k.data import save_arrays
from wm811k.spc import run as spc_run


def _setup(tmp_path):
    x, y = _synthetic(160, 1)
    x = np.kron(x, np.ones((2, 2), np.uint8))  # 32 x 32 so the 32 px baseline applies
    n = len(y)
    arrays = {
        "X": x,
        "y": y.astype(np.int64),
        "is_test": np.arange(n) % 4 == 0,
        "w_lot": np.array([f"lot{i // 8}" for i in range(n)]),
        "w_dies": np.count_nonzero(x, axis=(1, 2)).astype(np.int32),
        "w_fail": np.count_nonzero(x == 2, axis=(1, 2)).astype(np.int32),
        "w_label": y.astype(np.int8),
    }
    save_arrays(tmp_path / "a.npz", arrays)
    cfg = load_config("configs/baseline.yaml")
    return dataclasses.replace(
        cfg,
        arrays_path=tmp_path / "a.npz",
        results_dir=tmp_path / "results",
        epochs=2,
        batch_size=32,
        threads=2,
        image_size=32,
    ), arrays


def test_train_run_writes_byte_identical_results_on_rerun(tmp_path):
    cfg, _ = _setup(tmp_path)
    out = cfg.results_dir / "runs" / "cnn_inv_sqrt_seed42.json"
    train.run(cfg, 42, "inv_sqrt")
    first = out.read_bytes()
    train.run(cfg, 42, "inv_sqrt")
    assert out.read_bytes() == first
    assert (cfg.results_dir / "figures" / "confusion_cnn_inv_sqrt_seed42.png").exists()


def test_baselines_and_spc_run(tmp_path):
    cfg, arrays = _setup(tmp_path)
    b = baselines.run(arrays, 42, cfg.val_fraction)
    assert b["logreg_32px"]["macro_f1_9"] > b["majority"]["macro_f1_9"]
    assert spc_run(arrays)["lots"] == 20


def test_shift_runs_on_saved_predictions(tmp_path):
    from wm811k import shift

    cfg, _ = _setup(tmp_path)
    train.run(cfg, 42, "none")
    (cfg.results_dir / "data_summary.json").write_text("{}")
    r = shift.run(cfg, "none", seeds=(42,))
    s = r["per_seed"][0]
    assert s["test_seen_product"]["wafers"] + s["test_unseen_product"]["wafers"] == 40
    assert 0 <= s["test_macro_f1_9_training_class_mix"] <= 1
