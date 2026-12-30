import json
from pathlib import Path

import pytest

from wm811k import CLASSES
from wm811k.report import (
    BEGIN,
    END,
    build,
    build_dev,
    build_final,
    build_shift,
    input_lines,
    intervention_lines,
    main,
    render,
)

ROOT = Path(__file__).resolve().parent.parent


def _metrics(f1: float) -> dict:
    return {
        "n": 10,
        "macro_f1_9": f1,
        "macro_f1_8_defects": f1 / 2,
        "per_class": {c: {"f1": f1, "precision": f1, "recall": f1, "support": 3} for c in CLASSES},
    }


def _write_runs(root: Path) -> None:
    per_class = {c: {"train": 1, "test": 1} for c in CLASSES}
    per_class["none"] = {"train": 2, "test": 11}
    (root / "data_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "data_summary.json").write_text(json.dumps({"per_class": per_class}))
    runs = root / "runs"
    runs.mkdir(parents=True)
    for seed, (plain, weighted) in zip((42, 43), ((0.5, 0.6), (0.7, 0.6)), strict=True):
        for setting, val in (("none", plain), ("inv_sqrt", weighted)):
            (runs / f"cnn_{setting}_seed{seed}.json").write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "class_weighting": setting,
                        "validation": _metrics(val),
                        "test": _metrics(val - 0.1),
                    }
                )
            )
        (runs / f"baselines_seed{seed}.json").write_text(
            json.dumps({"seed": seed, "majority": _metrics(0.1), "logreg_32px": _metrics(0.3)})
        )


def test_build_reports_mean_std_and_selects_on_validation(tmp_path):
    _write_runs(tmp_path)
    block = build(tmp_path)
    # plain: val 0.5 and 0.7 (mean 0.6); weighted: 0.6 and 0.6 (mean 0.6) -> tie keeps first
    assert "| Majority class | n/a | 0.100 ± 0.000 | 0.050 ± 0.000 |" in block
    row = "| WaferCNN, raw map, plain loss | 0.600 ± 0.141 | 0.500 ± 0.141 | 0.250 ± 0.071 |"
    assert row in block
    assert block.count("(selected on validation)") == 1
    assert "'none' is 20% of Training and 58% of Test" in block


def test_render_replaces_only_the_marked_block():
    readme = f"top\n{BEGIN}\nold\n{END}\nbottom\n"
    assert render(readme, "new") == f"top\n{BEGIN}\nnew\n{END}\nbottom\n"
    with pytest.raises(SystemExit):
        render("no markers", "new")


def test_committed_readme_matches_committed_results(monkeypatch):
    if not list((ROOT / "results" / "runs").glob("cnn_*.json")):
        pytest.skip("no committed results")
    monkeypatch.setattr(
        "sys.argv",
        [
            "report",
            "--results",
            str(ROOT / "results"),
            "--readme",
            str(ROOT / "README.md"),
            "--shift-doc",
            str(ROOT / "docs" / "shift-analysis.md"),
            "--dev-doc",
            str(ROOT / "docs" / "model-selection.md"),
            "--yield-doc",
            str(ROOT / "docs" / "yield-loss.md"),
            "--retest-doc",
            str(ROOT / "docs" / "retest-yield.md"),
            "--check",
        ],
    )
    assert main() == 0


def test_shift_section_reports_groups_labeling_and_strength(tmp_path):
    _write_runs(tmp_path)
    g = {"wafers": 5, "none_false_alarm": 0.1, "defect_recall": 0.4}
    groups = [
        "validation_partly_labeled_lots",
        "validation_fully_labeled_lots",
        "test_all",
    ]
    seed_row = {
        "validation_macro_f1_9": 0.7,
        "test_macro_f1_9": 0.4,
        "test_macro_f1_9_training_class_mix": 0.5,
        **{k: g for k in groups},
        "test_by_none_coverage": {"in Training as defect wafers only": g},
        "test_strength_found_vs_missed": {
            "Center": {"found": 1, "found_median": 0.4, "missed_median": 0.1}
        },
    }
    labeling = {
        "training": {
            "lots": 10,
            "median_share_of_wafers_labeled": 0.25,
            "fully_labeled_lots": 0.1,
            "lots_without_none_label": 0.7,
        },
        "test": {
            "lots": 8,
            "median_share_of_wafers_labeled": 1.0,
            "fully_labeled_lots": 0.8,
            "lots_without_none_label": 0.003,
        },
    }
    (tmp_path / "shift.json").write_text(
        json.dumps(
            {
                "weighting": "none",
                "product_proxy": "dies per wafer",
                "labeling": labeling,
                "test_none_by_coverage": {"in Training as defect wafers only": 5},
                "training_none_products": {
                    "products": 3,
                    "products_with_1000_or_more": 1,
                    "share_of_none_in_those": 0.66,
                    "share_of_defects_from_products_without_none": 0.7,
                },
                "pattern_strength": {
                    "Center": {"score": "s", "training_median": 0.42, "test_median": 0.14}
                },
                "per_seed": [seed_row, seed_row],
            }
        )
    )
    assert "Checks on the validation" not in build(tmp_path)  # README stays short
    block = build_shift(tmp_path)
    assert "| Test, rescored as if it had Training's class mix | 0.500 ± 0.000 |" in block
    row = "| Test, in Training as defect wafers only | 5 | 0.100 ± 0.000 | 0.400 ± 0.000 |"
    assert row in block
    assert "66% of them from just 1; 70% of Training's defect wafers" in block
    assert "| Lots with no 'none' label | 70.0% | 0.3% |" in block
    assert "| Center | s | 0.420 | 0.140 | 0.400 ± 0.000 | 0.100 ± 0.000 |" in block


def test_intervention_runs_are_left_out_of_the_main_table_and_compared_on_their_own(tmp_path):
    _write_runs(tmp_path)
    extra_run = {
        "seed": 42,
        "class_weighting": "none",
        "extra_none": "unlabeled",
        "validation": _metrics(0.99),
        "test": _metrics(0.99),
    }
    (tmp_path / "runs" / "cnn_none_unlabeled_seed42.json").write_text(json.dumps(extra_run))
    block = build(tmp_path)
    assert "0.990" not in block.split("Per-class")[0]  # main table unchanged
    assert intervention_lines(tmp_path) == []  # needs all three shift files
    g = {"none_false_alarm": 0.2, "defect_recall": 0.4}
    for f, extra in (
        ("shift.json", 0),
        ("shift_unlabeled.json", 100),
        ("shift_oversample.json", 100),
    ):
        row = {
            "extra_none_wafers": extra,
            "validation_macro_f1_9": 0.7,
            "test_macro_f1_9": 0.4,
            "test_all": g,
            "test_by_none_coverage": {"in Training as defect wafers only": g},
        }
        (tmp_path / f).write_text(json.dumps({"per_seed": [row, row]}))
    lines = intervention_lines(tmp_path)
    assert any(
        line.startswith("| + unlabeled wafers of Training lots as 'none' | 100 |") for line in lines
    )
    assert not any("matched operating point" in line for line in lines)  # old runs: no P(none)
    for f, flagged in (
        ("shift.json", 0.3),
        ("shift_unlabeled.json", 0.1),
        ("shift_oversample.json", 0.2),
    ):
        sh = json.loads((tmp_path / f).read_text())
        sh["matched_detection"] = 0.8
        for r in sh["per_seed"]:
            r["test_none_flagged_at_matched_detection"] = {"all": flagged, "x": flagged}
        (tmp_path / f).write_text(json.dumps(sh))
    lines = intervention_lines(tmp_path)
    assert "| Training data | Test, all | Test, x |" in lines
    row = "| + unlabeled wafers of Training lots as 'none' | 0.100 ± 0.000 | 0.100 ± 0.000 |"
    assert row in lines


def test_input_ablation_table_needs_all_three_inputs(tmp_path):
    g = {"none_false_alarm": 0.2, "defect_recall": 0.4}
    row = {
        "validation_macro_f1_9": 0.7,
        "test_macro_f1_9": 0.4,
        "test_all": g,
        "test_by_none_coverage": {"in Training as defect wafers only": g},
        "test_none_flagged_at_matched_detection": {"all": 0.3},
        "test_recall": {"Center": 0.1, "Scratch": 0.0},
    }
    files = ("shift.json", "shift_input_fail.json", "shift_input_fail_radius.json")
    for f in files[:2]:
        (tmp_path / f).write_text(json.dumps({"matched_detection": 0.8, "per_seed": [row, row]}))
    assert input_lines(tmp_path) == []
    (tmp_path / files[2]).write_text(json.dumps({"matched_detection": 0.8, "per_seed": [row, row]}))
    lines = input_lines(tmp_path)
    assert lines[-1] == (
        "| Fail dies plus a fixed radius channel | 0.700 ± 0.000 | 0.400 ± 0.000 | 0.200 ± 0.000 "
        "| 0.200 ± 0.000 | 0.300 ± 0.000 | 0.100 ± 0.000 | 0.000 ± 0.000 |"
    )


def test_input_variant_with_best_validation_is_selected_and_compared_per_class(tmp_path):
    _write_runs(tmp_path)
    for seed in (42, 43):
        (tmp_path / "runs" / f"cnn_none_input_fail_radius_seed{seed}.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "class_weighting": "none",
                    "input": "fail_radius",
                    "validation": _metrics(0.8),
                    "test": _metrics(0.5),
                }
            )
        )
    block = build(tmp_path)
    assert "| WaferCNN, fail dies + radius, plain loss (selected on validation) |" in block
    assert "| Class | Test wafers | F1, raw map, plain loss | F1 | Precision | Recall |" in block
    assert "| none | 3 | 0.500 ± 0.141 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |" in block


def test_dev_table_marks_the_selected_candidate(tmp_path):
    from wm811k import dev

    (tmp_path / "dev").mkdir()
    for seed in (42, 43):
        flagged = {"all": 0.2, "product not in Training": 0.3}
        run = {
            "variant": dev.BASELINE,
            "seed": seed,
            "dev": {
                "macro_f1_8_defects": 0.5,
                "none_flagged_matched": flagged,
                "focus_recall": 0.3,
                "recall": {"Scratch": 0.0},
            },
        }
        (tmp_path / "dev" / f"baseline_seed{seed}.json").write_text(json.dumps(run))
    block = build_dev(tmp_path)
    assert "| baseline (selected) | 0.500 ± 0.000 | 0.200 ± 0.000 | 0.300 ± 0.000 |" in block


def test_final_block_sets_the_final_test_run_beside_dev_and_the_earlier_pick(tmp_path):
    from wm811k import dev

    _write_runs(tmp_path)  # earlier pick: raw map, class-weighted (validation tie keeps first)
    flagged = {"all": 0.03, "product not in Training": 0.02}
    for seed, f1 in ((42, 0.6), (43, 0.8)):
        res = {**_metrics(f1), "none_flagged_matched": flagged}
        for sub, key in (("final", "test"), ("dev", "dev")):
            (tmp_path / sub).mkdir(exist_ok=True)
            run = {"variant": dev.FINAL, "seed": seed, key: res}
            (tmp_path / sub / f"{dev.FINAL}_seed{seed}.json").write_text(json.dumps(run))
    block = build_final(tmp_path)
    assert "| Macro-F1 (8 defects) | 0.350 ± 0.071 | 0.250 ± 0.000 | 0.350 ± 0.071 |" in block
    # no `make shift` file for the earlier pick, and dev folds have no comparable groups
    row = "| 'none' flagged at 80% defect detection, product not in Training | n/a | n/a |"
    assert row in block
    assert "| Scratch | 3 | 0.500 ± 0.000 | 0.700 ± 0.141 |" in block
    (tmp_path / "shift.json").write_text(
        json.dumps(
            {
                "weighting": "inv_sqrt",
                "per_seed": [{"test_none_flagged_at_matched_detection": {"all": 0.2}}] * 2,
            }
        )
    )
    assert "| 'none' flagged at 80% defect detection | 0.030 ± 0.000 | 0.200 ± 0.000 |" in (
        build_final(tmp_path)
    )
