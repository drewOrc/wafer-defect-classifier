import os
import pickle

import numpy as np
import pandas as pd
import pytest

from wm811k.data import (
    EXPECTED_LABELED,
    UnsafePickleError,
    build_arrays,
    canonical_fail_maps,
    check_counts,
    first_label,
    load_arrays,
    resize_nearest,
    safe_load_pickle,
    save_arrays,
    summarize,
)


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_pickle_calling_os_system_is_refused(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_Evil(), protocol=2))
    with pytest.raises(UnsafePickleError, match="system"):
        safe_load_pickle(path)


def test_file_opening_numpy_class_is_refused(tmp_path):
    path = tmp_path / "memmap.pkl"
    path.write_bytes(pickle.dumps(np.memmap, protocol=2))
    with pytest.raises(UnsafePickleError, match="memmap"):
        safe_load_pickle(path)


def _py2_slice_pickle() -> bytes:
    """A pickle naming __builtin__.slice, the Python 2 spelling LSWMD.pkl uses."""
    data = pickle.dumps(slice(1, 5), protocol=2)  # protocol 2 writes Python 2 names
    assert b"c__builtin__\nslice\n" in data
    return data


def test_python2_module_names_are_mapped_and_allowed(tmp_path):
    path = tmp_path / "ok.pkl"
    path.write_bytes(_py2_slice_pickle())
    assert safe_load_pickle(path) == slice(1, 5)


def test_first_label_reads_nested_and_empty():
    assert first_label(np.array([["Center"]])) == "Center"
    assert first_label(np.empty((0, 0))) is None
    assert first_label([]) is None


def test_resize_nearest_keeps_die_values_and_shape():
    wafer = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=np.uint8)
    out = resize_nearest(wafer, 6)
    assert out.shape == (6, 6)
    assert set(np.unique(out)) <= {0, 1, 2}
    np.testing.assert_array_equal(out[::2, ::2], wafer)
    np.testing.assert_array_equal(resize_nearest(out, 3), wafer)


def _frame():
    maps = [
        np.array([[0, 1], [1, 2]], dtype=np.uint8),
        np.array([[0, 2, 2], [1, 1, 0]], dtype=np.uint8),
        np.array([[1, 1], [1, 1]], dtype=np.uint8),
    ]
    return pd.DataFrame(
        {
            "waferMap": maps,
            "lotName": ["lot1", "lot1", "lot2"],
            # the column name is misspelled in LSWMD.pkl itself
            "trianTestLabel": [np.array([["Training"]]), np.array([["Test"]]), np.empty((0, 0))],
            "failureType": [np.array([["Center"]]), np.array([["none"]]), np.empty((0, 0))],
        }
    )


def test_build_arrays_keeps_labeled_for_images_and_all_wafers_for_spc():
    a = build_arrays(_frame(), 4)
    assert a["X"].shape == (2, 4, 4)
    assert a["y"].tolist() == [1, 0]
    assert a["is_test"].tolist() == [False, True]
    assert a["w_dies"].tolist() == [3, 4, 4]
    assert a["w_fail"].tolist() == [1, 2, 0]
    assert a["w_label"].tolist() == [1, 0, -1]


def test_unknown_class_is_an_error():
    df = _frame()
    df.at[0, "failureType"] = np.array([["Ring"]])
    with pytest.raises(ValueError, match="Ring"):
        build_arrays(df, 4)


def test_summary_and_count_check():
    s = summarize(build_arrays(_frame(), 4), "abc")
    assert s["total_wafers"] == 3 and s["labeled_wafers"] == 2 and s["lots"] == 2
    assert s["per_class"]["Center"] == {"train": 1, "test": 0}
    problems = check_counts(s)
    assert len(problems) == 2 and str(EXPECTED_LABELED) in problems[1]


def test_npz_round_trip_needs_no_pickle(tmp_path):
    a = build_arrays(_frame(), 4)
    save_arrays(tmp_path / "a.npz", a)
    b = load_arrays(tmp_path / "a.npz")  # load_arrays uses allow_pickle=False
    assert b.keys() == a.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_zip_is_read_like_the_bare_pickle(tmp_path):
    import zipfile

    from wm811k.data import sha256_of

    bare = tmp_path / "LSWMD.pkl"
    bare.write_bytes(_py2_slice_pickle())
    zipped = tmp_path / "LSWMD.pkl.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        z.write(bare, "LSWMD.pkl")
    assert sha256_of(zipped) == sha256_of(bare)
    assert safe_load_pickle(zipped) == slice(1, 5)


def test_zip_with_extra_members_is_refused(tmp_path):
    import zipfile

    zipped = tmp_path / "x.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        z.writestr("LSWMD.pkl", b"")
        z.writestr("other.py", b"")
    with pytest.raises(ValueError, match="one .pkl member"):
        safe_load_pickle(zipped)


def test_unlabeled_wafers_are_kept_only_for_training_lots():
    df = _frame()  # row 2 is unlabeled and sits in lot2, which has no labeled wafer
    extra = df.iloc[[2]].copy()
    extra["lotName"] = "lot1"  # lot1 holds a Training wafer (row 0)
    a = build_arrays(pd.concat([df, extra], ignore_index=True), 4)
    assert a["u_row"].tolist() == [3]
    assert a["U"].shape == (1, 4, 4)


def test_canonical_fail_maps_drop_outline_and_margin():
    rng = np.random.default_rng(0)
    core = rng.choice(np.array([1, 2], dtype=np.uint8), size=(16, 16), p=[0.8, 0.2])
    small = resize_nearest(np.pad(core, 8), 64)  # wafer fills half the map
    large = np.pad(core, 24)  # 64 x 64 already, wafer fills a quarter
    out = canonical_fail_maps(np.stack([small, large]))
    assert np.array_equal(out[0], out[1])
    assert set(np.unique(out)) <= {0, 2}
    assert canonical_fail_maps(np.zeros((1, 64, 64), np.uint8)).sum() == 0
