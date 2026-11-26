from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    pickle_path: Path
    pickle_sha256: str
    arrays_path: Path
    results_dir: Path
    image_size: int
    val_fraction: float
    epochs: int
    batch_size: int
    learning_rate: float
    threads: int
    class_weighting: str


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = {f.name for f in fields(Config)}
    if set(raw) != names:
        missing, extra = names - set(raw), set(raw) - names
        raise ValueError(f"config keys differ: missing {missing}, extra {extra}")
    if raw["class_weighting"] not in ("none", "inv_sqrt"):
        raise ValueError(f"class_weighting must be none or inv_sqrt: {raw['class_weighting']}")
    for key in ("pickle_path", "arrays_path", "results_dir"):
        raw[key] = Path(raw[key])
    raw["pickle_sha256"] = raw["pickle_sha256"] or ""
    return Config(**raw)
