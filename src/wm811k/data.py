"""Read LSWMD.pkl safely and turn it into plain arrays (docs/data-governance.md)."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wm811k import CLASSES

# Unpickling calls whatever callables the file names, so only these exact names may be
# called. shortcut: the pandas names are a guess until `scripts/pickle_globals.py` lists the
# real file's globals (statically, nothing runs); pin that list here once reviewed.
ALLOWED_GLOBALS = {
    ("builtins", "object"),
    ("builtins", "slice"),
    ("copyreg", "_reconstructor"),
    ("_codecs", "encode"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
}
# The 2018 pickle predates pandas moving these modules under pandas.core.
_RENAMED_MODULES = {"pandas.indexes": "pandas.core.indexes"}

EXPECTED_TOTAL = 811_457
EXPECTED_LABELED = 172_950


class UnsafePickleError(pickle.UnpicklingError):
    pass


class _AllowlistUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        for old, new in _RENAMED_MODULES.items():
            if module == old or module.startswith(old + "."):
                module = new + module[len(old) :]
        if (module, name) not in ALLOWED_GLOBALS:
            raise UnsafePickleError(f"refused {module}.{name}")
        return super().find_class(module, name)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_load_pickle(path: Path) -> Any:
    # latin1: the file was written by Python 2 and holds numpy byte buffers.
    with path.open("rb") as f:
        return _AllowlistUnpickler(f, encoding="latin1").load()


def first_label(value: Any) -> str | None:
    """LSWMD labels are nested arrays like [['Center']], or empty for unlabeled."""
    flat = np.asarray(value, dtype=object).ravel()
    return None if flat.size == 0 else str(flat[0])


def resize_nearest(wafer: np.ndarray, size: int) -> np.ndarray:
    # Nearest neighbour keeps every value in {0, 1, 2}; interpolation would invent half dies.
    h, w = wafer.shape
    rows = np.arange(size) * h // size
    cols = np.arange(size) * w // size
    return wafer[np.ix_(rows, cols)].astype(np.uint8)


def build_arrays(df: pd.DataFrame, size: int) -> dict[str, np.ndarray]:
    """Labeled maps for classification plus per-wafer die counts for SPC (all wafers)."""
    split_col = "trianTestLabel" if "trianTestLabel" in df.columns else "trainTestLabel"
    class_index = {c: i for i, c in enumerate(CLASSES)}
    n = len(df)
    w_dies = np.empty(n, np.int32)
    w_fail = np.empty(n, np.int32)
    w_label = np.full(n, -1, np.int8)
    w_test = np.zeros(n, bool)
    images = []
    for i, (wafer, ftype, split) in enumerate(
        zip(df["waferMap"], df["failureType"], df[split_col], strict=True)
    ):
        wafer = np.asarray(wafer)
        w_dies[i] = np.count_nonzero(wafer)
        w_fail[i] = np.count_nonzero(wafer == 2)
        label = first_label(ftype)
        if label is None:
            continue
        if label not in class_index:
            raise ValueError(f"row {i}: unknown failureType {label!r}")
        w_label[i] = class_index[label]
        w_test[i] = first_label(split) == "Test"
        images.append(resize_nearest(wafer, size))
    labeled = w_label >= 0
    return {
        "X": np.stack(images) if images else np.empty((0, size, size), np.uint8),
        "y": w_label[labeled].astype(np.int64),
        "is_test": w_test[labeled],
        "w_lot": df["lotName"].astype(str).to_numpy(dtype=str),
        "w_dies": w_dies,
        "w_fail": w_fail,
        "w_label": w_label,
    }


def summarize(arrays: dict[str, np.ndarray], sha256: str) -> dict[str, Any]:
    y, is_test = arrays["y"], arrays["is_test"]
    per_class = {
        c: {"train": int(np.sum((y == i) & ~is_test)), "test": int(np.sum((y == i) & is_test))}
        for i, c in enumerate(CLASSES)
    }
    return {
        "pickle_sha256": sha256,
        "total_wafers": int(len(arrays["w_label"])),
        "labeled_wafers": int(len(y)),
        "lots": int(len(np.unique(arrays["w_lot"]))),
        "per_class": per_class,
    }


def check_counts(summary: dict[str, Any]) -> list[str]:
    problems = []
    if summary["total_wafers"] != EXPECTED_TOTAL:
        problems.append(f"total wafers {summary['total_wafers']} != {EXPECTED_TOTAL}")
    if summary["labeled_wafers"] != EXPECTED_LABELED:
        problems.append(f"labeled wafers {summary['labeled_wafers']} != {EXPECTED_LABELED}")
    return problems


def save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
