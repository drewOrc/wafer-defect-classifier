from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from wm811k import CLASSES

LABELS = list(range(len(CLASSES)))
DEFECT_LABELS = LABELS[1:]  # everything except "none"


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(np.mean(y_true == y_pred)), 6),
        "macro_f1_9": round(float(np.mean(f)), 6),
        "macro_f1_8_defects": round(
            float(f1_score(y_true, y_pred, labels=DEFECT_LABELS, average="macro", zero_division=0)),
            6,
        ),
        "per_class": {
            c: {
                "precision": round(float(p[i]), 6),
                "recall": round(float(r[i]), 6),
                "f1": round(float(f[i]), 6),
                "support": int(s[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        # rows = true class, columns = predicted class, both in CLASSES order
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def plot_confusion(confusion: list[list[int]], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = np.asarray(confusion)
    rows = counts.sum(axis=1, keepdims=True)
    norm = np.divide(counts, rows, out=np.zeros(counts.shape, float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2f}\n{counts[i, j]}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    ax.set_xticks(LABELS, CLASSES, rotation=45, ha="right")
    ax.set_yticks(LABELS, CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
