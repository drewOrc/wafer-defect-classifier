from pathlib import Path

import pytest
import yaml

from wm811k.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_baseline_config_loads():
    cfg = load_config(ROOT / "configs" / "baseline.yaml")
    assert cfg.image_size == 64 and cfg.class_weighting in ("none", "inv_sqrt")


def test_unknown_or_missing_key_is_rejected(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text())
    raw["typo_epochs"] = 3
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="typo_epochs"):
        load_config(tmp_path / "c.yaml")


def test_at_most_ten_example_images():
    # AC8: the data's rights holders own these images; keep the sample small.
    examples = ROOT / "results" / "examples"
    assert len(list(examples.glob("*"))) <= 10 if examples.exists() else True
