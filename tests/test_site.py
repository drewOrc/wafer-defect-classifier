import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _seeds(name: str) -> list[dict]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))["per_seed"]


def test_case_study_numbers_match_committed_results():
    # the page is hand-written; this keeps its numbers tied to results/
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    base = _seeds("shift.json")
    logreg = [
        json.loads(p.read_text())["logreg_32px"]["macro_f1_9"]
        for p in (RESULTS / "runs").glob("baselines_seed*.json")
    ]
    matched = "test_none_flagged_at_matched_detection"
    expected = [
        f">{mean(r['validation_macro_f1_9'] for r in base):.2f}<",
        f">{mean(r['test_macro_f1_9'] for r in base):.2f}<",
        f">{mean(logreg):.2f}<",
        f"{mean(r['test_macro_f1_9'] for r in base):.3f} to "
        f"{mean(r['test_macro_f1_9_training_class_mix'] for r in base):.3f}",
    ]
    for name in ("shift.json", "shift_unlabeled.json", "shift_oversample.json"):
        expected.append(f">{mean(r[matched]['all'] for r in _seeds(name)):.0%}<")
    radius = _seeds("shift_input_fail_radius.json")
    expected += [
        f">{mean(r['test_macro_f1_9'] for r in radius):.2f}<",
        f">{mean(r[matched]['all'] for r in radius):.0%}<",
    ]
    defect_only = "in Training as defect wafers only"
    final = [
        json.loads(p.read_text())["test"] for p in sorted((RESULTS / "final").glob("*_seed*.json"))
    ]
    dev = [
        json.loads(p.read_text())["dev"]
        for p in (RESULTS / "dev").glob("augment_inv_sqrt_residual_long_seed*.json")
    ]
    expected += [
        f">{mean(f['macro_f1_8_defects'] for f in final):.3f}<",
        f">{mean(f['none_flagged_matched']['all'] for f in final):.1%}<",
        f">{mean(f['per_class']['Scratch']['f1'] for f in final):.2f}<",
        f">{mean(d['macro_f1_8_defects'] for d in dev):.3f} → "
        f"{mean(f['macro_f1_8_defects'] for f in final):.3f}<",
        f">{mean(f['none_flagged_matched'][defect_only] for f in final):.1%}<",
    ]
    for text in expected:
        assert text in page, text


def test_case_study_yield_loss_matches_committed_results():
    page = " ".join((ROOT / "site" / "index.html").read_text(encoding="utf-8").split())
    result = json.loads((RESULTS / "yield_loss.json").read_text(encoding="utf-8"))
    patterns, boot = result["test"]["patterns"], result["test_lot_bootstrap"]
    top, ring = patterns["Edge-Loc"], patterns["Edge-Ring"]
    low, high = (100 * v for v in boot["excess_share_95"]["Edge-Loc"])
    rare = [patterns[c] for c in ("Random", "Near-full")]

    def rank(key: str) -> int:
        return sorted(patterns, key=lambda c: -patterns[c][key]).index("Edge-Ring") + 1

    assert max(patterns, key=lambda c: patterns[c]["excess_share"]) == "Edge-Loc"
    assert boot["ranked_first"]["Edge-Loc"] == 1
    assert (rank("excess_share"), rank("excess_share_filled")) == (5, 4)
    for text in (
        f'<b>Edge-Loc</b><span class="sub">{top["excess_share"]:.0%} of net excess',
        f'<b>{top["excess_share"]:.1%}</b><span class="sub">95% interval '
        f"{low:.1f} to {high:.1f}%; first in all {boot['reps']} resamples",
        f"<b>{sum(p['wafer_share'] for p in rare):.1%} → "
        f"{sum(p['excess_share'] for p in rare):.0%}</b>",
        f"<b>{result['test']['none_share_of_fail_dies']:.0%}</b>",
        f"a Near-full wafer loses {patterns['Near-full']['fail_rate']:.0%} of its dies "
        f"and a Random one {patterns['Random']['fail_rate']:.0%}",
        f"{1 - ring['baseline_coverage']:.0%} of its wafers have no comparable",
        f"fifth at {ring['excess_share']:.1%} without them, and fourth at "
        f"{ring['excess_share_filled']:.1%}",
    ):
        assert text in page, text


def test_every_file_the_page_loads_is_deployed():
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    copies = dict(re.findall(r"cp (\S+) _site/(\S+)", workflow))
    loaded = set(re.findall(r'fetch\("([^"]+)"\)', page)) | set(re.findall(r'src="([^"]+)"', page))
    assert loaded == set(copies.values())
    for source in copies:
        assert (ROOT / source).exists() and f"- {source}" in workflow  # a change redeploys


def test_charts_are_drawn_at_the_width_of_their_box_with_readable_text():
    # a fixed drawing width scaled down to a phone left the scatter plot's labels at 4 px
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    drawn = re.findall(r'drawAtWidth\(document\.getElementById\("(\w+)"\), W =>', page)
    assert drawn == ["chart", "pareto"]
    assert re.findall(r"viewBox: `([^`]+)`", page) == ["0 0 ${W} ${H}"] * len(drawn)
    sizes = re.findall(r"svg[^{}]* text \{[^}]*font-size: (\d+)px", page)
    assert sizes and min(map(int, sizes)) >= 11
