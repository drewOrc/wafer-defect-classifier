"""Hand-crafted wafer-map features and classifiers, no neural network (#12).

The groups follow public reimplementations of Wu, Jang and Chen (2015); the paper itself could
not be opened, so counts and definitions are not checked against it."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import interp1d
from scipy.spatial import ConvexHull, QhullError
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

RADON_ANGLES = 32  # evenly spaced over 180 degrees
RADON_POINTS = 20
N_FEATURES = 13 + 2 * RADON_POINTS + 7


def _disk(size: int) -> np.ndarray:
    c = (np.arange(size) + 0.5) / size * 2 - 1
    return c[None, :] ** 2 + c[:, None] ** 2 <= 1


def region_masks(size: int) -> np.ndarray:
    """13 regions of a 5 x 5 grid: four edge strips and the inner 3 x 3 blocks, within the disk."""
    b = np.round(np.linspace(0, size, 6)).astype(int)
    masks = []
    for rows, cols in [
        (slice(0, b[1]), slice(None)),
        (slice(b[4], None), slice(None)),
        (slice(b[1], b[4]), slice(0, b[1])),
        (slice(b[1], b[4]), slice(b[4], None)),
    ] + [(slice(b[i], b[i + 1]), slice(b[j], b[j + 1])) for i in (1, 2, 3) for j in (1, 2, 3)]:
        m = np.zeros((size, size), bool)
        m[rows, cols] = True
        masks.append(m & _disk(size))
    return np.array(masks)


def density(fail: np.ndarray) -> np.ndarray:
    """Share of fail dies in each region, (N, 13)."""
    masks = region_masks(fail.shape[-1]).reshape(13, -1).astype(np.float64)
    flat = fail.reshape(len(fail), -1)
    # in chunks: one float64 copy of all Training maps would be about 2 GB
    counts = [flat[i : i + 4096] @ masks.T for i in range(0, len(flat), 4096)]
    return np.vstack(counts or [np.zeros((0, 13))]) / masks.sum(axis=1)


def radon_profiles(fail: np.ndarray) -> np.ndarray:
    """Mean and std over angles of each projection position, resampled to 20 points, (N, 40)."""
    size = fail.shape[-1]
    angles = np.arange(RADON_ANGLES) * 180 / RADON_ANGLES
    grid = np.linspace(0, size - 1, RADON_POINTS)
    out = np.zeros((len(fail), 2 * RADON_POINTS))
    for i, f in enumerate(fail.astype(np.float64)):
        if not f.any():
            continue
        sino = np.stack(
            [ndimage.rotate(f, a, reshape=False, order=1).sum(axis=0) for a in angles], axis=1
        )
        for k, profile in enumerate((sino.mean(axis=1), sino.std(axis=1))):
            out[i, k * RADON_POINTS : (k + 1) * RADON_POINTS] = (
                interp1d(np.arange(size), profile, kind="cubic")(grid) / size
            )
    return out


def _solidity(rr: np.ndarray, cc: np.ndarray) -> float:
    corners = np.concatenate(
        [np.stack([rr + dr, cc + dc], axis=1) for dr in (0, 1) for dc in (0, 1)]
    ).astype(np.float64)
    try:
        return len(rr) / ConvexHull(corners).volume
    except QhullError:  # a single row or column of pixels still has area, so this is defensive
        return 1.0


def geometry(fail: np.ndarray) -> np.ndarray:
    """Largest 8-connected fail region: area, perimeter, centroid distance from the centre,
    major and minor axis, eccentricity, solidity; lengths in units of the map size, (N, 7)."""
    size = fail.shape[-1]
    disk_area = _disk(size).sum()
    out = np.zeros((len(fail), 7))
    for i, f in enumerate(fail):
        labels, n = ndimage.label(f, structure=np.ones((3, 3)))
        if n == 0:
            continue
        region = labels == np.bincount(labels.ravel())[1:].argmax() + 1
        rr, cc = np.nonzero(region)
        # shortcut: perimeter counts edge pixels (4-neighbour test), not a traced contour length
        inner = ndimage.binary_erosion(region, border_value=0)
        perimeter = (region & ~inner).sum()
        r0, c0 = rr.mean(), cc.mean()
        centre = (size - 1) / 2
        cov = np.cov(np.stack([rr, cc])) if len(rr) > 1 else np.zeros((2, 2))
        lam = np.sort(np.clip(np.linalg.eigvalsh(cov + np.eye(2) / 12), 0, None))[::-1]
        major, minor = 4 * np.sqrt(lam)
        out[i] = [
            len(rr) / disk_area,
            perimeter / size,
            np.hypot(r0 - centre, c0 - centre) / (size / 2),
            major / size,
            minor / size,
            np.sqrt(1 - (minor / major) ** 2),
            _solidity(rr, cc),
        ]
    return out


def features(maps: np.ndarray) -> np.ndarray:
    """Maps in {0, 1, 2} (fail = 2) to (N, 60) features."""
    fail = maps == 2
    return np.hstack([density(fail), radon_profiles(fail), geometry(fail)])


def classifier(kind: str, seed: int):
    if kind == "svm":
        svm = LinearSVC(class_weight="balanced", max_iter=10_000, random_state=seed)
        return make_pipeline(StandardScaler(), svm)
    return RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
    )


def none_score(model, x: np.ndarray) -> np.ndarray:
    """Higher means more 'none'; only its ranking is used (matched operating point)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 0]
    d = model.decision_function(x)
    return -d if d.ndim == 1 else d[:, 0]  # two classes: one column, scoring the positive class
