import json
from pathlib import Path
from statistics import mean

from wm811k import CLASSES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOC = ROOT / "docs" / "pattern-to-process.md"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _final() -> list[dict]:
    return [_json(p)["test"] for p in sorted((RESULTS / "final").glob("*_seed*.json"))]


def _flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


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


def test_reliable_classes_named_in_pattern_doc_match_the_final_model():
    f1 = {c: mean(f["per_class"][c]["f1"] for f in _final()) for c in CLASSES if c != "none"}
    high, low = (sorted(c for c in f1 if (f1[c] > 0.6) == above) for above in (True, False))
    text = _flat(DOC)
    assert f"above 0.6 for {', '.join(high[:-1])} and {high[-1]}," in text
    assert f"below it for {', '.join(low[:-1])} and {low[-1]} (" in text


def test_engineering_summary_numbers_match_committed_results():
    # hand-written so it reads as prose; this ties every number in it to results/
    summary = _flat(ROOT / "README.md").split("## Engineering summary")[1].split("## About")[0]
    test = _json(RESULTS / "yield_loss.json")["test"]
    patterns, spc = test["patterns"], _json(RESULTS / "spc.json")
    matched = [f["none_flagged_matched"] for f in _final()]
    earlier = _json(RESULTS / "shift_input_fail_radius.json")["per_seed"]
    before = mean(r["test_none_flagged_at_matched_detection"]["all"] for r in earlier)

    def flagged(group: str) -> str:
        return f"{mean(m[group] for m in matched):.1%}"

    def pair(key: str) -> float:
        return sum(patterns[c][key] for c in ("Random", "Near-full"))

    for key in ("excess_share", "fail_die_share"):
        assert max(patterns, key=lambda c: patterns[c][key]) == "Edge-Loc"
    for text in (
        f"Edge-Loc, with {patterns['Edge-Loc']['excess_share']:.0%} of the net excess",
        f"only {pair('wafer_share'):.1%} of those wafers but {pair('excess_share'):.0%} of the net",
        f"{flagged('in Training as defect wafers only')} of their `none` wafers",
        f"against {flagged('product not in Training')} for products never seen",
        f"and {flagged("in Training with 1,000 or more 'none' wafers")} for",
        f"from {before:.1%} to {flagged('all')} at the same 80%",
        f"Across {spc['lots']:,} lots, a plain p-chart flags "
        f"{spc['p_chart']['out_of_control_share']:.1%}",
        f"flags {spc['laney_p_chart']['out_of_control_share']:.1%}.",
        f"{test['none_share_of_fail_dies']:.0%} of all failed dies occur on wafers labeled `none`",
    ):
        assert text in summary, text
