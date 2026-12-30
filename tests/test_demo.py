import copy
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from wm811k import CLASSES, demo
from wm811k.config import load_config
from wm811k.data import canonical_fail_maps
from wm811k.model import ResidualCNN
from wm811k.train import predict

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "demo" / "examples.js"


@pytest.fixture(scope="module")
def built():
    """Examples built from synthetic wafers and an untrained model, with their source."""
    y = np.tile(np.arange(9), 4)
    x = np.random.default_rng(0).integers(0, 3, (36, 64, 64)).astype(np.uint8)
    w_label = np.concatenate([[-1, -1], y]).astype(np.int8)  # rows and labeled indices differ
    a = {"X": x, "y": y, "is_test": np.arange(36) >= 9, "w_label": w_label}
    torch.manual_seed(0)
    model = ResidualCNN(radius_channel=True).eval()
    return demo.build(a, model, "abc"), a, model


def test_committed_examples_are_consistent():
    d = demo.read_demo(EXAMPLES)
    assert demo.file_problems(d) == []
    assert len(d["examples"]) <= 10
    assert (d["split"], d["rule"]) == ("Test", demo.RULE)
    assert d["checkpoint"] == demo.CHECKPOINT and re.fullmatch(
        "[0-9a-f]{64}", d["checkpoint_sha256"]
    )


def test_rule_picks_the_first_test_wafer_of_each_class(built):
    d, a, _ = built
    assert demo.pick_examples(a["y"], a["is_test"]) == list(range(9, 18))
    assert [e["row"] for e in d["examples"]] == list(range(11, 20))


def test_built_examples_pass_and_use_the_models_own_preprocessing(built):
    d, a, model = built
    assert demo.file_problems(d) + demo.source_problems(d, a, model, "abc") == []
    pred = predict(model, canonical_fail_maps(a["X"][9:18]), 9)
    assert [e["predicted"] for e in d["examples"]] == [CLASSES[p] for p in pred]


def _wrong_label(e):
    e["label"] = "Donut" if e["label"] != "Donut" else "Loc"


def _wrong_prediction(e):
    e["predicted"] = CLASSES[int(np.argmin(e["probabilities"]))]


def _probabilities_doubled(e):
    e["probabilities"] = [2 * p for p in e["probabilities"]]


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (_wrong_label, "labels are not one example per class"),
        (_wrong_prediction, "is not the most probable class"),
        (_probabilities_doubled, "do not sum to 1"),
    ],
)
def test_committed_file_check_catches_every_broken_example(break_it, message):
    good = demo.read_demo(EXAMPLES)
    for i in range(len(good["examples"])):
        d = copy.deepcopy(good)
        break_it(d["examples"][i])
        assert any(message in p for p in demo.file_problems(d)), (i, message)


def _training_wafer(e):
    e["row"] = 2


def _other_map(e):
    e["map"] = e["map"][::-1]


def _consistent_but_wrong_prediction(e):
    # still sums to 1 and matches its own maximum, so only the checkpoint can tell
    e["probabilities"] = e["probabilities"][::-1]
    e["predicted"] = CLASSES[int(np.argmax(e["probabilities"]))]


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (_wrong_label, "dataset says"),
        (_wrong_prediction, "checkpoint predicts"),
        (_training_wafer, "not a labeled Test wafer"),
        (_other_map, "map differs"),
        (_consistent_but_wrong_prediction, "probabilities differ"),
    ],
)
def test_source_check_catches_a_broken_example(built, break_it, message):
    good, a, model = built
    d = copy.deepcopy(good)
    break_it(d["examples"][3])
    assert any(message in p for p in demo.source_problems(d, a, model, "abc"))
    assert "SHA-256" in demo.source_problems(good, a, model, "other")[0]


def test_weights_are_saved_only_when_the_history_is_the_published_one(tmp_path, monkeypatch, built):
    _, a, model = built
    cfg = dataclasses.replace(
        load_config(ROOT / "configs" / "baseline.yaml"),
        arrays_path=tmp_path / "a.npz",
        results_dir=tmp_path,
    )
    history = [{"epoch": 1, "train_loss": 0.5, "val_macro_f1_9": 0.1}]
    monkeypatch.setattr(demo, "train_final", lambda *_: (model, history, None, None))
    published = tmp_path / "final" / f"{demo.FINAL}_seed{demo.SEED}.json"
    published.parent.mkdir()
    published.write_text(json.dumps({"history": [{**history[0], "train_loss": 0.6}]}))
    with pytest.raises(SystemExit, match="history differs"):
        demo.train_checkpoint(cfg, a)
    assert not demo.checkpoint_path(cfg).exists()
    published.write_text(json.dumps({"history": history}))
    demo.train_checkpoint(cfg, a)
    loaded, _ = demo.load_checkpoint(cfg)
    x = a["X"][:4]
    assert np.array_equal(demo.probabilities(loaded, x), demo.probabilities(model, x))


def test_test_is_scored_once_per_checkpoint_and_a_mismatch_stops(tmp_path, monkeypatch, built):
    _, a, model = built
    cfg = dataclasses.replace(
        load_config(ROOT / "configs" / "baseline.yaml"),
        arrays_path=tmp_path / "data" / "a.npz",
        results_dir=tmp_path / "results",
    )
    pred = predict(model, canonical_fail_maps(a["X"][a["is_test"]]), 27)
    confusion = demo.summarize(a["y"][a["is_test"]], pred)["confusion"]
    published = tmp_path / "results" / "final" / f"{demo.FINAL}_seed{demo.SEED}.json"
    published.parent.mkdir(parents=True)
    published.write_text(json.dumps({"test": {"confusion": confusion}}))
    before = published.read_bytes()
    demo.reproduce_test(cfg, a, model, "abc")
    monkeypatch.setattr(demo, "predict", lambda *_: pytest.fail("Test scored twice"))
    demo.reproduce_test(cfg, a, model, "abc")
    assert published.read_bytes() == before
    assert [p.name for p in (tmp_path / "results").rglob("*.json")] == [published.name]
    confusion[0][0] += 1
    published.write_text(json.dumps({"test": {"confusion": confusion}}))
    with pytest.raises(SystemExit, match="confusion matrix differs"):
        demo.reproduce_test(cfg, a, model, "abc")


def test_page_and_readme_state_the_source_license_and_limits():
    page = " ".join((ROOT / "demo" / "index.html").read_text(encoding="utf-8").split())
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for text in (page, readme):
        assert "WM-811K" in text and "not covered by this repository's MIT license" in text
        assert "not a measure of accuracy" in text
    assert "](demo/index.html)" in readme
    assert demo.read_demo(EXAMPLES)["checkpoint_sha256"] in readme
