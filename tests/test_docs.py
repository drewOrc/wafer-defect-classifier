from pathlib import Path

from wm811k import CLASSES

DOC = Path(__file__).resolve().parent.parent / "docs" / "pattern-to-process.md"


def test_every_defect_class_has_a_sourced_row_with_a_confidence_level():
    rows = {}
    for line in DOC.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("|") and cells[0] in CLASSES:
            rows[cells[0]] = cells
    assert sorted(rows) == sorted(c for c in CLASSES if c != "none")
    for pattern, (_, steps, sources, confidence, _) in rows.items():
        assert steps, pattern
        assert "](https://" in sources, pattern
        assert confidence in {"Medium", "Low"}, pattern  # High needs a primary source opened
