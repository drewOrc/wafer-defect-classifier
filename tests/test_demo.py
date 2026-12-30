import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm811k import CLASSES, demo
from wm811k.config import load_config
from wm811k.data import canonical_fail_maps, save_arrays
from wm811k.metrics import summarize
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
    assert (d["checkpoint"], d["checkpoint_sha256"]) == (demo.CHECKPOINT, demo.CHECKPOINT_SHA256)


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


@pytest.fixture
def project(tmp_path, monkeypatch, built):
    """Synthetic data, weights and published run on disk; `run(*flags)` is the command line."""
    _, a, model = built
    a = {k: v.copy() for k, v in a.items()}
    cfg = dataclasses.replace(
        load_config(ROOT / "configs" / "baseline.yaml"),
        arrays_path=tmp_path / "data" / "a.npz",
        results_dir=tmp_path / "results",
    )
    save_arrays(cfg.arrays_path, a)
    demo.checkpoint_path(cfg).parent.mkdir()
    torch.save(model.state_dict(), demo.checkpoint_path(cfg))
    test = a["is_test"]
    confusion = summarize(a["y"][test], predict(model, canonical_fail_maps(a["X"][test]), 27))
    published = cfg.results_dir / "final" / f"{demo.FINAL}_seed{demo.SEED}.json"
    published.parent.mkdir(parents=True)
    history = [{"epoch": 1, "train_loss": 0.5, "val_macro_f1_9": 0.1}]
    published.write_text(
        json.dumps({"history": history, "test": {"confusion": confusion["confusion"]}})
    )
    monkeypatch.setattr(demo, "OUT", tmp_path / "examples.js")
    monkeypatch.setattr(demo, "load_config", lambda _: cfg)
    monkeypatch.setattr(demo, "train_final", lambda *_: pytest.fail("training started"))

    def run(*flags):
        monkeypatch.setattr("sys.argv", ["demo", "--config", "unused", *flags])
        return demo.main()

    return SimpleNamespace(cfg=cfg, a=a, model=model, history=history, published=published, run=run)


def _forbid_test_scoring(monkeypatch):
    monkeypatch.setattr(demo, "predict", lambda *_: pytest.fail("all of Test was scored"))


def _sha256(p):
    return hashlib.sha256(demo.checkpoint_path(p.cfg).read_bytes()).hexdigest()


def test_verified_weights_without_a_local_record_never_score_test(project, monkeypatch):
    monkeypatch.setattr(demo, "CHECKPOINT_SHA256", _sha256(project), raising=False)
    _forbid_test_scoring(monkeypatch)
    assert project.run() == 0
    assert len(demo.read_demo(demo.OUT)["examples"]) == 9


def _change_nothing(a):
    pass


def _change_data(a):
    a["X"][-1, 0, 0] = (a["X"][-1, 0, 0] + 1) % 3


def _change_label(a):
    a["y"][-1] = 0


def _change_split(a):
    a["is_test"][-1] = False


@pytest.mark.parametrize("change", [_change_nothing, _change_data, _change_label, _change_split])
def test_a_record_counts_only_for_the_same_data_and_split(project, monkeypatch, change):
    demo.reproduce_test(project.cfg, project.a, project.model, _sha256(project))
    change(project.a)
    save_arrays(project.cfg.arrays_path, project.a)
    _forbid_test_scoring(monkeypatch)
    if change is _change_nothing:
        assert project.run() == 0
        return
    with pytest.raises(SystemExit, match="not verified for this dataset and split"):
        project.run()
    assert not demo.OUT.exists()


def test_unverified_or_missing_weights_are_refused(project, monkeypatch):
    _forbid_test_scoring(monkeypatch)
    with pytest.raises(SystemExit, match="not verified.*make demo-retrain"):
        project.run()
    demo.checkpoint_path(project.cfg).unlink()
    for flags in ((), ("--check",)):
        with pytest.raises(SystemExit, match="no weights.*make demo-retrain"):
            project.run(*flags)
    assert not demo.OUT.exists()


def test_a_record_of_other_weights_or_another_matrix_does_not_verify(project):
    demo.reproduce_test(project.cfg, project.a, project.model, _sha256(project))
    assert demo.is_verified(project.cfg, project.a, _sha256(project))
    assert not demo.is_verified(project.cfg, project.a, "0" * 64)
    published = json.loads(project.published.read_text())
    published["test"]["confusion"][0][0] += 1
    project.published.write_text(json.dumps(published))
    assert not demo.is_verified(project.cfg, project.a, _sha256(project))
    with pytest.raises(SystemExit, match="confusion matrix differs"):
        demo.reproduce_test(project.cfg, project.a, project.model, _sha256(project))


def test_retraining_verifies_weights_whose_file_hash_is_not_the_committed_one(project, monkeypatch):
    before = project.published.read_bytes()
    with pytest.raises(SystemExit, match="move it away to retrain"):
        project.run("--retrain")
    path = demo.checkpoint_path(project.cfg)
    path.unlink()
    monkeypatch.setattr(
        demo, "train_final", lambda *_: (project.model, project.history, None, None)
    )

    def predict_after_save(*args):
        assert path.exists()
        return predict(*args)

    monkeypatch.setattr(demo, "predict", predict_after_save)
    assert project.run("--retrain") == 0
    assert _sha256(project) != demo.CHECKPOINT_SHA256
    _forbid_test_scoring(monkeypatch)
    assert project.run() == 0
    assert demo.read_demo(demo.OUT)["checkpoint_sha256"] == _sha256(project)
    assert project.published.read_bytes() == before
    assert list(project.cfg.results_dir.rglob("*.json")) == [project.published]


def test_page_and_readme_state_the_source_license_and_limits():
    page = " ".join((ROOT / "demo" / "index.html").read_text(encoding="utf-8").split())
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for text in (page, readme):
        assert "WM-811K" in text and "not covered by this repository's MIT license" in text
        assert "not a measure of accuracy" in text
    assert "](demo/index.html)" in readme
    assert demo.CHECKPOINT_SHA256 in readme
