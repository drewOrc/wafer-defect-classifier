import json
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
