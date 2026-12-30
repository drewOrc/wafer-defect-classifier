"""Precomputed examples for demo/index.html: write or check them, or retrain their model."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from wm811k import CLASSES
from wm811k.config import Config, load_config
from wm811k.data import canonical_fail_maps, load_arrays
from wm811k.dev import FINAL, train_final
from wm811k.metrics import summarize
from wm811k.model import ResidualCNN, to_tensor
from wm811k.train import predict, set_determinism

SEED = 42
CHECKPOINT = f"{FINAL}_seed{SEED}.pt"
# The weights whose history and Test confusion matrix equalled the published run (2026-12-30).
CHECKPOINT_SHA256 = "7ad42b5a374a4cd706d3ba3b1cfd8f81324a9970ccc90fd40a92225fc32793a0"
RULE = "the first labeled Test wafer of each class, in dataset order"
OUT = Path("demo/examples.js")
# A script, not JSON: browsers refuse fetch() on a page opened straight from disk.
PREFIX = "window.DEMO = "


def pick_examples(y: np.ndarray, is_test: np.ndarray) -> list[int]:
    """RULE as indices into the labeled wafers; no prediction is consulted."""
    return [int(np.flatnonzero(is_test & (y == c))[0]) for c in range(len(CLASSES))]


def checkpoint_path(cfg: Config) -> Path:
    return cfg.arrays_path.parent / "checkpoints" / CHECKPOINT


def published_run(cfg: Config) -> dict[str, Any]:
    path = cfg.results_dir / "final" / f"{FINAL}_seed{SEED}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def train_checkpoint(cfg: Config, a: dict[str, np.ndarray]) -> None:
    """Saves the weights only if the training history equals the published run's."""
    start = time.perf_counter()
    model, history, _, _ = train_final(cfg, SEED, a, canonical_fail_maps(a["X"]))
    print(f"trained in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    path = checkpoint_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    if history != published_run(cfg)["history"]:
        rejected = path.with_suffix(".rejected.json")
        rejected.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(f"error: training history differs from the published run, see {rejected}")
    torch.save(model.state_dict(), path)


def load_checkpoint(cfg: Config) -> tuple[nn.Module, str]:
    model = ResidualCNN(radius_channel=True)
    model.load_state_dict(torch.load(checkpoint_path(cfg), weights_only=True))
    return model.eval(), file_sha256(checkpoint_path(cfg))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_path(cfg: Config) -> Path:
    return cfg.arrays_path.parent / "reproduction" / f"{FINAL}_seed{SEED}.json"


def identity(a: dict[str, np.ndarray], sha256: str) -> dict[str, str]:
    """What a Test comparison depends on. The arrays are hashed as read, because the pickle's
    pinned SHA-256 says nothing about an .npz that changed after `make prepare`."""

    def digest(*names: str) -> str:
        h = hashlib.sha256()
        for name in names:
            h.update(f"{name} {a[name].dtype} {a[name].shape}".encode())
            h.update(np.ascontiguousarray(a[name]))
        return h.hexdigest()

    return {
        "checkpoint_sha256": sha256,
        "dataset_sha256": digest("X", "y"),
        "split_sha256": digest("is_test"),
    }


def reproduce_test(cfg: Config, a: dict[str, np.ndarray], model: nn.Module, sha256: str) -> None:
    """Scores all of Test, only to compare with the published confusion matrix; the record
    stays beside the data, never in results/."""
    test = a["is_test"]
    pred = predict(model, canonical_fail_maps(a["X"][test]), cfg.batch_size)
    r = {**identity(a, sha256), "confusion": summarize(a["y"][test], pred)["confusion"]}
    record = record_path(cfg)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    if r["confusion"] != published_run(cfg)["test"]["confusion"]:
        raise SystemExit(f"error: Test confusion matrix differs from the published run: {record}")
    print("Test confusion matrix equals the published run", flush=True)


def is_verified(cfg: Config, a: dict[str, np.ndarray], sha256: str) -> bool:
    """The committed hash, or a local record of the same weights, data and split that matched."""
    if sha256 == CHECKPOINT_SHA256:
        return True
    if not record_path(cfg).exists():
        return False
    record = json.loads(record_path(cfg).read_text(encoding="utf-8"))
    confusion = published_run(cfg)["test"]["confusion"]
    return record == {**identity(a, sha256), "confusion": confusion}


def retrain(cfg: Config, a: dict[str, np.ndarray]) -> None:
    train_checkpoint(cfg, a)
    model, sha256 = load_checkpoint(cfg)
    print(f"checkpoint SHA-256 {sha256}", flush=True)
    reproduce_test(cfg, a, model, sha256)
    print("weights verified; `make demo` writes the examples from them")


@torch.no_grad()
def probabilities(model: nn.Module, maps: np.ndarray) -> np.ndarray:
    """Softmax over all classes for raw 0/1/2 maps, with the final model's own preprocessing."""
    return torch.softmax(model(to_tensor(canonical_fail_maps(maps))), dim=1).numpy()


def build(a: dict[str, np.ndarray], model: nn.Module, sha256: str) -> dict[str, Any]:
    idx = pick_examples(a["y"], a["is_test"])
    rows = np.flatnonzero(a["w_label"] >= 0)
    return {
        "model": f"ResidualCNN, {FINAL}, seed {SEED}",
        "checkpoint": CHECKPOINT,
        "checkpoint_sha256": sha256,
        "split": "Test",
        "rule": RULE,
        "classes": list(CLASSES),
        "examples": [
            {
                "row": int(rows[i]),
                "label": CLASSES[a["y"][i]],
                "predicted": CLASSES[int(p.argmax())],
                "probabilities": [round(float(v), 6) for v in p],
                "map": ["".join(map(str, line)) for line in a["X"][i]],
            }
            for i, p in zip(idx, probabilities(model, a["X"][idx]), strict=True)
        ],
    }


def read_demo(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8").removeprefix(PREFIX).rstrip().rstrip(";"))


def file_problems(demo: dict[str, Any]) -> list[str]:
    """What the committed file can show by itself; CI has neither the dataset nor the weights."""
    out = []
    if demo["classes"] != list(CLASSES):
        out.append("classes differ from the model's")
    if [e["label"] for e in demo["examples"]] != list(CLASSES):
        out.append("labels are not one example per class in class order, as the rule says")
    if len({e["row"] for e in demo["examples"]}) != len(demo["examples"]):
        out.append("a wafer appears twice")
    for e in demo["examples"]:
        p = e["probabilities"]
        if len(p) != len(CLASSES) or min(p) < 0 or abs(sum(p) - 1) > 1e-4:
            out.append(f"row {e['row']}: probabilities do not sum to 1 over the classes")
        elif e["predicted"] != CLASSES[int(np.argmax(p))]:
            out.append(f"row {e['row']}: predicted {e['predicted']} is not the most probable class")
        if len(e["map"]) != 64 or any(len(r) != 64 or set(r) - set("012") for r in e["map"]):
            out.append(f"row {e['row']}: map is not 64 x 64 of 0, 1, 2")
    return out


def source_problems(
    demo: dict[str, Any], a: dict[str, np.ndarray], model: nn.Module, sha256: str
) -> list[str]:
    """The committed file against the dataset's own split and labels, and the checkpoint."""
    out = []
    if demo["checkpoint_sha256"] != sha256:
        out.append(f"checkpoint SHA-256 is {sha256}, the page names {demo['checkpoint_sha256']}")
    rows = np.flatnonzero(a["w_label"] >= 0).tolist()
    if [e["row"] for e in demo["examples"]] != [
        rows[i] for i in pick_examples(a["y"], a["is_test"])
    ]:
        out.append("examples are not the ones the rule picks")
    for e in demo["examples"]:
        if e["row"] not in rows or not a["is_test"][rows.index(e["row"])]:
            out.append(f"row {e['row']}: not a labeled Test wafer")
            continue
        i = rows.index(e["row"])
        if e["label"] != CLASSES[a["y"][i]]:
            out.append(f"row {e['row']}: label {e['label']}, dataset says {CLASSES[a['y'][i]]}")
        if e["map"] != ["".join(map(str, line)) for line in a["X"][i]]:
            out.append(f"row {e['row']}: map differs from the dataset")
        p = probabilities(model, a["X"][[i]])[0]
        if not np.allclose(p, e["probabilities"], atol=1e-4):
            out.append(f"row {e['row']}: probabilities differ from the checkpoint's")
        if e["predicted"] != CLASSES[int(p.argmax())]:
            out.append(f"row {e['row']}: checkpoint predicts {CLASSES[int(p.argmax())]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare the committed examples only")
    mode.add_argument(
        "--retrain", action="store_true", help="retrain (hours), then score Test to compare"
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    path = checkpoint_path(cfg)
    if args.retrain and path.exists():
        raise SystemExit(f"error: {path} exists; move it away to retrain")
    if not args.retrain and not path.exists():
        raise SystemExit(f"error: no weights at {path}; run `make demo-retrain` (over 2 h)")
    set_determinism(SEED, cfg.threads)
    a = load_arrays(cfg.arrays_path)
    if args.retrain:
        retrain(cfg, a)
        return 0
    if not args.check:
        if not is_verified(cfg, a, file_sha256(path)):
            raise SystemExit(
                f"error: {path} is not verified for this dataset and split; "
                "move it away and run `make demo-retrain` (over 2 h)"
            )
        model, sha256 = load_checkpoint(cfg)
        OUT.write_text(PREFIX + json.dumps(build(a, model, sha256), indent=1) + ";\n", "utf-8")
    model, sha256 = load_checkpoint(cfg)
    demo = read_demo(OUT)
    problems = file_problems(demo) + source_problems(demo, a, model, sha256)
    print("\n".join(problems) or f"ok: {len(demo['examples'])} examples match the source")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
