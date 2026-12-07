import dataclasses

import numpy as np

from tests.test_pipeline import _setup
from wm811k import classical, dev
from wm811k.data import save_arrays

S = 32


def _map(*cells):
    m = np.zeros((S, S), np.uint8)
    for r, c in cells:
        m[r, c] = 2
    return m


def test_empty_map_gives_zero_features_and_full_disk_gives_full_density():
    disk = np.where(classical._disk(S), 2, 1).astype(np.uint8)
    f = classical.features(np.stack([np.zeros((S, S), np.uint8), disk]))
    assert f.shape == (2, classical.N_FEATURES)
    assert not f[0].any()
    np.testing.assert_allclose(f[1, :13], 1)


def test_centre_blob_is_densest_in_the_centre_region():
    blob = _map(*[(r, c) for r in range(14, 18) for c in range(14, 18)])
    d = classical.density(blob[None] == 2)[0]
    assert d.argmax() == 4 + 4  # inner 3 x 3 blocks start at index 4; the middle one is the 5th


def test_radon_std_profile_separates_a_line_from_a_centred_disk():
    line = _map(*[(16, c) for c in range(4, 28)])
    r, c = np.mgrid[:S, :S] - (S - 1) / 2
    disk = np.where(r**2 + c**2 <= 36, 2, 0).astype(np.uint8)
    f = classical.radon_profiles(np.stack([line, disk]) == 2)
    std = f[:, classical.RADON_POINTS :]
    assert std[0].max() > 5 * std[1].max()


def test_geometry_tells_a_line_from_a_blob_and_uses_the_largest_region():
    line = _map(*[(16, c) for c in range(4, 28)], (2, 2))  # stray die elsewhere is ignored
    blob = _map(*[(r, c) for r in range(12, 20) for c in range(12, 20)])
    ell = _map(*[(r, 8) for r in range(8, 24)], *[(23, c) for c in range(8, 24)])
    g = classical.geometry(np.stack([line, blob, ell]) == 2)
    area, _, centre_dist, major, minor, ecc, solidity = g.T
    np.testing.assert_allclose(area[0] * classical._disk(S).sum(), 24)
    assert ecc[0] > 0.99 and ecc[1] < 0.1
    assert centre_dist[1] < 0.05
    assert solidity[1] == 1 and solidity[2] < 0.5
    assert major[0] > minor[0]


def test_none_score_is_higher_for_none_wafers_for_both_classifiers():
    rng = np.random.default_rng(0)
    blob = _map(*[(r, c) for r in range(10, 22) for c in range(10, 22)])
    line = _map(*[(16, c) for c in range(4, 28)])
    maps = [np.zeros((S, S), np.uint8), blob, line] * 10
    maps = [np.where((m == 0) & (rng.random((S, S)) < 0.01), 2, m).astype(np.uint8) for m in maps]
    x, y = classical.features(np.stack(maps)), np.array([0, 1, 8] * 10)
    for kind in ("svm", "rf"):
        for keep in (y < 9, y < 2):  # nine-class layout and the two-class decision function
            model = classical.classifier(kind, 0).fit(x[keep], y[keep])
            s = classical.none_score(model, x[keep])
            assert s[y[keep] == 0].min() > s[y[keep] > 0].max(), (kind, keep.sum())


def test_classical_variants_run_without_test_rows_and_rerun_identically(tmp_path):
    cfg, arrays = _setup(tmp_path)
    poisoned = dict(arrays)
    poisoned["y"] = np.where(arrays["is_test"], 99, arrays["y"])  # crashes scoring if used
    # one proxy per lot, so lots form separate groups (synthetic die counts vary per wafer)
    poisoned["w_dies"] = (100 + np.arange(len(arrays["y"])) // 8).astype(np.int32)
    save_arrays(tmp_path / "p.npz", poisoned)
    cfg = dataclasses.replace(cfg, arrays_path=tmp_path / "p.npz")
    for variant in ("classical_svm", "classical_rf"):
        r = dev.run(cfg, 42, variant)
        assert sum(r["wafers"].values()) == int((~arrays["is_test"]).sum())
        out = cfg.results_dir / "dev" / f"{variant}_seed42.json"
        first = out.read_bytes()
        dev.run(cfg, 42, variant)
        assert out.read_bytes() == first
