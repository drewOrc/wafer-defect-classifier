"""Results blocks in README, docs/shift-analysis.md, docs/model-selection.md,
docs/yield-loss.md and docs/retest-yield.md from results/*.json.

`--check` exits 1 when any of them is stale."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

from wm811k import CLASSES

BEGIN, END = "<!-- BEGIN RESULTS -->", "<!-- END RESULTS -->"
FINAL_BEGIN, FINAL_END = "<!-- BEGIN FINAL TEST -->", "<!-- END FINAL TEST -->"


def _load(paths: list[Path]) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(paths)]


def _ms(values: list[float]) -> str:
    return f"{mean(values):.3f} ± {stdev(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def shift_lines(sh: dict) -> list[str]:
    runs = sh["per_seed"]
    label = "plain loss" if sh["weighting"] == "none" else "class-weighted loss"

    def col(key: str, group: str | None = None) -> str:
        return _ms([(r[group] if group else r)[key] for r in runs])

    out = [
        "",
        f"Checks on the validation-to-test drop (WaferCNN, {label}):",
        "",
        "| Scored on | Macro-F1 (9) |",
        "|---|---|",
        f"| Validation | {col('validation_macro_f1_9')} |",
        f"| Test | {col('test_macro_f1_9')} |",
        f"| Test, rescored as if it had Training's class mix | "
        f"{col('test_macro_f1_9_training_class_mix')} |",
        "",
        "Error rates by group ('none' flagged: share of true 'none' wafers predicted as a "
        "defect; defects right: share of defect wafers given the right class). Product is "
        f"approximated by {sh['product_proxy']}.",
        "",
        "| Wafers | Count | 'none' flagged | Defects right |",
        "|---|---|---|---|",
    ]
    for name, group in (
        ("Validation, lots labeled in part", "validation_partly_labeled_lots"),
        ("Validation, lots labeled in full", "validation_fully_labeled_lots"),
        ("Test, all", "test_all"),
    ):
        out.append(
            f"| {name} | {runs[0][group]['wafers']:,} | {col('none_false_alarm', group)} "
            f"| {col('defect_recall', group)} |"
        )
    for name in sh["test_none_by_coverage"]:
        rs = [r["test_by_none_coverage"][name] for r in runs]
        out.append(
            f"| Test, {name} | {rs[0]['wafers']:,} | {_ms([g['none_false_alarm'] for g in rs])} "
            f"| {_ms([g['defect_recall'] for g in rs])} |"
        )
    tnp = sh["training_none_products"]
    out += [
        "",
        f"Training's 'none' wafers come from {tnp['products']} products, but "
        f"{tnp['share_of_none_in_those']:.0%} of them from just "
        f"{tnp['products_with_1000_or_more']}; "
        f"{tnp['share_of_defects_from_products_without_none']:.0%} of Training's defect wafers "
        "belong to products with no 'none' wafer in Training.",
    ]
    lab = sh["labeling"]
    tr, te = lab["training"], lab["test"]
    out += [
        "",
        "How the lots were labeled:",
        "",
        "| | Training lots | Test lots |",
        "|---|---|---|",
        f"| Lots | {tr['lots']:,} | {te['lots']:,} |",
        f"| Median share of a lot's wafers labeled | {tr['median_share_of_wafers_labeled']:.0%} "
        f"| {te['median_share_of_wafers_labeled']:.0%} |",
        f"| Lots with every wafer labeled | {tr['fully_labeled_lots']:.0%} "
        f"| {te['fully_labeled_lots']:.0%} |",
        f"| Lots with no 'none' label | {tr['lots_without_none_label']:.1%} "
        f"| {te['lots_without_none_label']:.1%} |",
        "",
        "Pattern strength (median score; higher means a clearer pattern):",
        "",
        "| Pattern | Score | Training | Test | Test, found by CNN | Test, missed |",
        "|---|---|---|---|---|---|",
    ]
    for pattern, ps in sh["pattern_strength"].items():
        found = [r["test_strength_found_vs_missed"][pattern]["found_median"] for r in runs]
        missed = [r["test_strength_found_vs_missed"][pattern]["missed_median"] for r in runs]
        out.append(
            f"| {pattern} | {ps['score']} | {ps['training_median']:.3f} | {ps['test_median']:.3f} "
            f"| {_ms(found)} | {_ms(missed)} |"
        )
    return out


ARMS = (
    ("Labeled wafers only", "shift.json"),
    ("+ unlabeled wafers of Training lots as 'none'", "shift_unlabeled.json"),
    ("+ the same number of Training 'none' drawn again (control)", "shift_oversample.json"),
)


def intervention_lines(results: Path) -> list[str]:
    if not all((results / f).exists() for _, f in ARMS):
        return []
    out = [
        "",
        "Intervention on product coverage (WaferCNN, plain loss; 'none' flagged and defects "
        "right as above):",
        "",
        "| Training data | Extra 'none' (mean) | Validation macro-F1 | Test macro-F1 "
        "| 'none' flagged | 'none' flagged, products seen only as defects | Defects right |",
        "|---|---|---|---|---|---|---|",
    ]
    defect_only = "in Training as defect wafers only"
    for label, f in ARMS:
        runs = json.loads((results / f).read_text(encoding="utf-8"))["per_seed"]
        extra = mean(r["extra_none_wafers"] for r in runs)
        out.append(
            f"| {label} | {extra:,.0f} "
            f"| {_ms([r['validation_macro_f1_9'] for r in runs])} "
            f"| {_ms([r['test_macro_f1_9'] for r in runs])} "
            f"| {_ms([r['test_all']['none_false_alarm'] for r in runs])} "
            f"| {_ms([r['test_by_none_coverage'][defect_only]['none_false_alarm'] for r in runs])} "
            f"| {_ms([r['test_all']['defect_recall'] for r in runs])} |"
        )
    key = "test_none_flagged_at_matched_detection"
    arms = [(label, json.loads((results / f).read_text(encoding="utf-8"))) for label, f in ARMS]
    if not all(key in r for _, sh in arms for r in sh["per_seed"]):
        return out
    groups = list(arms[0][1]["per_seed"][0][key])
    detection = arms[0][1]["matched_detection"]
    out += [
        "",
        f"Same comparison at a matched operating point: each run's threshold on P('none') is set "
        f"so it flags {detection:.0%} of test defect wafers as some defect; cells are the share of "
        "true 'none' wafers flagged.",
        "",
        "| Training data | " + " | ".join(f"Test, {g}" for g in groups) + " |",
        "|---" * (len(groups) + 1) + "|",
    ]
    for label, sh in arms:
        cells = [_ms([r[key][g] for r in sh["per_seed"]]) for g in groups]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return out


INPUT_ARMS = (
    ("Raw 0/1/2 map", "shift.json"),
    ("Fail dies only, cropped to the wafer", "shift_input_fail.json"),
    ("Fail dies plus a fixed radius channel", "shift_input_fail_radius.json"),
)


def input_lines(results: Path) -> list[str]:
    if not all((results / f).exists() for _, f in INPUT_ARMS):
        return []
    arms = [(lb, json.loads((results / f).read_text(encoding="utf-8"))) for lb, f in INPUT_ARMS]
    defect_only = "in Training as defect wafers only"
    matched = "test_none_flagged_at_matched_detection"
    out = [
        "",
        "Input ablation (WaferCNN, plain loss, labeled data only; model selection on "
        "validation; 'none' flagged as above; matched: at "
        f"{arms[0][1]['matched_detection']:.0%} defect detection):",
        "",
        "| Input | Validation macro-F1 | Test macro-F1 | 'none' flagged "
        "| 'none' flagged, products seen only as defects | 'none' flagged, matched "
        "| Center recall | Scratch recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, sh in arms:
        rs = sh["per_seed"]
        out.append(
            f"| {label} | {_ms([r['validation_macro_f1_9'] for r in rs])} "
            f"| {_ms([r['test_macro_f1_9'] for r in rs])} "
            f"| {_ms([r['test_all']['none_false_alarm'] for r in rs])} "
            f"| {_ms([r['test_by_none_coverage'][defect_only]['none_false_alarm'] for r in rs])} "
            f"| {_ms([r[matched]['all'] for r in rs])} "
            f"| {_ms([r['test_recall']['Center'] for r in rs])} "
            f"| {_ms([r['test_recall']['Scratch'] for r in rs])} |"
        )
    return out


INPUT_LABEL = {"raw": "raw map", "fail": "fail dies only", "fail_radius": "fail dies + radius"}


def _label(setting: tuple[str, str]) -> str:
    loss = "plain loss" if setting[1] == "none" else "class-weighted loss"
    return f"WaferCNN, {INPUT_LABEL[setting[0]]}, {loss}"


def _cnn_runs(results: Path) -> tuple[dict[tuple[str, str], list[dict]], tuple[str, str]]:
    # intervention runs are reported in their own table
    cnn_files = list((results / "runs").glob("cnn_*_seed*.json"))
    cnn = [r for r in _load(cnn_files) if "extra_none" not in r]
    if not cnn:
        raise SystemExit(f"no run files under {results / 'runs'}")
    by_setting: dict[tuple[str, str], list[dict]] = {}
    for r in cnn:
        by_setting.setdefault((r.get("input", "raw"), r["class_weighting"]), []).append(r)

    # chosen on validation only, as in docs/methodology.md
    def val_mean(setting: tuple[str, str]) -> float:
        return mean(r["validation"]["macro_f1_9"] for r in by_setting[setting])

    order = sorted(by_setting, key=lambda k: (list(INPUT_LABEL).index(k[0]), k[1]))
    return {k: by_setting[k] for k in order}, max(order, key=val_mean)


def build(results: Path) -> str:
    by_setting, chosen = _cnn_runs(results)
    base = _load(list((results / "runs").glob("baselines_seed*.json")))
    if not base:
        raise SystemExit(f"no run files under {results / 'runs'}")
    order = list(by_setting)
    seeds = sorted({r["seed"] for rs in by_setting.values() for r in rs})
    label = _label

    summary = json.loads((results / "data_summary.json").read_text(encoding="utf-8"))
    pc = summary["per_class"]
    n_train = sum(v["train"] for v in pc.values())
    n_test = sum(v["test"] for v in pc.values())
    lines = [
        f"Labeled wafers: {n_train:,} Training, {n_test:,} Test; 'none' is "
        f"{pc['none']['train'] / n_train:.0%} of Training and {pc['none']['test'] / n_test:.0%} "
        f"of Test. Mean ± sample std over seeds {', '.join(map(str, seeds))}.",
        "",
        "| Model | Validation macro-F1 (9) | Test macro-F1 (9) | Test macro-F1 (8 defects) |",
        "|---|---|---|---|",
    ]
    for name, key in (("Majority class", "majority"), ("Logistic regression", "logreg_32px")):
        lines.append(
            f"| {name} | n/a | {_ms([b[key]['macro_f1_9'] for b in base])} "
            f"| {_ms([b[key]['macro_f1_8_defects'] for b in base])} |"
        )
    for setting in order:
        rs = by_setting[setting]
        mark = " (selected on validation)" if setting == chosen else ""
        lines.append(
            f"| {label(setting)}{mark} | {_ms([r['validation']['macro_f1_9'] for r in rs])} "
            f"| {_ms([r['test']['macro_f1_9'] for r in rs])} "
            f"| {_ms([r['test']['macro_f1_8_defects'] for r in rs])} |"
        )
    rs = by_setting[chosen]
    old = by_setting.get(("raw", "none"))
    compare = old is not None and chosen != ("raw", "none")
    lines += [
        "",
        f"Per-class test results of the selected CNN ({label(chosen)}):",
        "",
        "| Class | Test wafers | "
        + ("F1, raw map, plain loss | " if compare else "")
        + "F1 | Precision | Recall |",
        "|---|---|" + ("---|" if compare else "") + "---|---|---|",
    ]

    def cls(runs: list[dict], c: str, key: str) -> str:
        return _ms([r["test"]["per_class"][c][key] for r in runs])

    for c in CLASSES:
        prev = f"{cls(old, c, 'f1')} | " if compare else ""
        lines.append(
            f"| {c} | {rs[0]['test']['per_class'][c]['support']:,} | {prev}"
            f"{cls(rs, c, 'f1')} | {cls(rs, c, 'precision')} | {cls(rs, c, 'recall')} |"
        )
    spc_path = results / "spc.json"
    if spc_path.exists():
        s = json.loads(spc_path.read_text(encoding="utf-8"))
        p, lp = s["p_chart"], s["laney_p_chart"]
        mix = lp["pattern_mix_of_flagged_lots"]
        lines += [
            "",
            f"SPC over {s['lots']:,} lots: the p-chart flags "
            f"{p['out_of_control_share']:.1%} of lots, the Laney p' chart "
            f"{lp['out_of_control_share']:.1%} (sigma_z = {lp['sigma_z']:.1f}, lot-to-lot "
            f"spread about {lp['sigma_z']:.0f} times binomial). Of the labeled wafers on "
            f"Laney-flagged lots, {mix['none'] / sum(mix.values()):.0%} are 'none'.",
        ]
    return "\n".join(lines)


def build_shift(results: Path) -> str:
    sh = json.loads((results / "shift.json").read_text(encoding="utf-8"))
    return "\n".join((shift_lines(sh) + intervention_lines(results) + input_lines(results))[1:])


def build_dev(results: Path) -> str:
    from wm811k import dev

    by_variant = dev.load_runs(results)
    chosen = dev.select(by_variant)
    groups = list(next(iter(by_variant.values()))[0]["dev"]["none_flagged_matched"])[1:]
    out = [
        "Development fold, mean ± std over seeds; 'none' flagged at 80% defect detection, "
        "overall and by the product-proxy coverage counted from each fold's training wafers.",
        "",
        "| Candidate | Macro-F1 (8 defects) | 'none' flagged | "
        + " | ".join(f"Flagged, {g}" for g in groups)
        + " | Recall, Center / Loc / Edge-Loc / Scratch (mean) | Scratch recall |",
        "|---" * (5 + len(groups)) + "|",
    ]
    for name in [n for n in dev.VARIANTS if n in by_variant]:
        ds = [r["dev"] for r in by_variant[name]]
        mark = " (selected)" if name == chosen else ""
        # a group with no 'none' wafer in a fold has no rate
        vals = [[d["none_flagged_matched"][g] for d in ds] for g in groups]
        cells = ["n/a" if None in v else _ms(v) for v in vals]
        out.append(
            f"| {name}{mark} | {_ms([d['macro_f1_8_defects'] for d in ds])} "
            f"| {_ms([d['none_flagged_matched']['all'] for d in ds])} | "
            + " | ".join(cells)
            + f" | {_ms([d['focus_recall'] for d in ds])} "
            f"| {_ms([d['recall']['Scratch'] for d in ds])} |"
        )
    return "\n".join(out)


def build_final(results: Path) -> str:
    """The one Test run of the model frozen on the development split, next to the
    development split and the Test pick made on validation before it existed."""
    from wm811k import dev

    final = [r["test"] for r in _load(list((results / "final").glob("*_seed*.json")))]
    dev_runs = [r["dev"] for r in dev.load_runs(results).get(dev.FINAL, [])]
    by_setting, chosen = _cnn_runs(results)
    earlier = [r["test"] for r in by_setting[chosen]]
    # matched false alarms of the earlier pick were measured by `make shift`
    shift_file = dict((k, f) for (_, f), k in zip(INPUT_ARMS, INPUT_LABEL, strict=True))[chosen[0]]
    shift_path = results / shift_file
    sh = json.loads(shift_path.read_text(encoding="utf-8")) if shift_path.exists() else None
    matched = "test_none_flagged_at_matched_detection"
    shift = sh["per_seed"] if sh and sh["weighting"] == chosen[1] else []

    def cell(values: list) -> str:
        return "n/a" if not values or None in values else _ms(values)

    groups = list(final[0]["none_flagged_matched"])
    out = [
        f"| | Development split | Test, {_label(chosen)} (selected on validation) "
        "| Test, final model |",
        "|---|---|---|---|",
    ]
    for name, key in (
        ("Macro-F1 (8 defects)", "macro_f1_8_defects"),
        ("Macro-F1 (9)", "macro_f1_9"),
    ):
        out.append(
            f"| {name} | {cell([d[key] for d in dev_runs])} | {cell([e[key] for e in earlier])} "
            f"| {cell([f[key] for f in final])} |"
        )
    for g in groups:
        name = "'none' flagged at 80% defect detection" + ("" if g == "all" else f", {g}")
        # development folds count coverage differently, so only the overall rate is shown
        d = [r["none_flagged_matched"]["all"] for r in dev_runs] if g == "all" else []
        out.append(
            f"| {name} | {cell(d)} | {cell([r[matched].get(g) for r in shift])} "
            f"| {cell([f['none_flagged_matched'][g] for f in final])} |"
        )
    out += [
        "",
        "| Class | Test wafers | F1, selected on validation | F1 | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for c in CLASSES:
        pcs = [f["per_class"][c] for f in final]
        out.append(
            f"| {c} | {pcs[0]['support']:,} | {_ms([e['per_class'][c]['f1'] for e in earlier])} "
            f"| {_ms([p['f1'] for p in pcs])} | {_ms([p['precision'] for p in pcs])} "
            f"| {_ms([p['recall'] for p in pcs])} |"
        )
    return "\n".join(out)


def build_yield_loss(results: Path) -> str:
    y = json.loads((results / "yield_loss.json").read_text(encoding="utf-8"))
    te, tr, boot = y["test"], y["training"], y["test_lot_bootstrap"]
    out = [
        f"{te['labeled_wafers']:,} labeled Test wafers; patterns are the dataset's labels, not "
        "model predictions. Shares of wafers and fail dies are of all defect-labeled wafers; "
        "shares of net excess are of those with a baseline.",
        "",
        "| Pattern | Wafers | Share of wafers | Fail dies per wafer | Die-weighted fail rate "
        "| Share of fail dies | Share of net excess (95% interval) | Wafers with a baseline |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ranked = sorted(te["patterns"].items(), key=lambda kv: -kv[1]["excess_share"])
    for c, p in ranked:
        low, high = boot["excess_share_95"][c]
        out.append(
            f"| {c} | {p['wafers']:,} | {p['wafer_share']:.1%} | {p['fail_dies_per_wafer']:,.0f} "
            f"| {p['fail_rate']:.1%} | {p['fail_die_share']:.1%} | {p['excess_share']:.1%} "
            f"({low:.1%} to {high:.1%}) | {p['baseline_coverage']:.0%} |"
        )
    covered = [p["baseline_coverage"] * p["wafers"] for p in tr["patterns"].values()]
    filled = sorted(te["patterns"], key=lambda c: -te["patterns"][c]["excess_share_filled"])
    least = min(te["patterns"], key=lambda c: te["patterns"][c]["baseline_coverage"])
    out += [
        "",
        f"Intervals: {boot['reps']} bootstrap resamples of the {boot['lots']:,} Test lots, seed "
        f"{boot['seed']}, baselines recomputed each time. {ranked[0][0]} ranks first in "
        f"{boot['ranked_first'][ranked[0][0]]:.1%} of them.",
        "",
        f"{least} has the most wafers without a baseline, which the intervals do not reflect. "
        "Giving every such wafer the overall 'none' fail rate moves it from "
        f"{te['patterns'][least]['excess_share']:.1%} (rank "
        f"{[c for c, _ in ranked].index(least) + 1}) to "
        f"{te['patterns'][least]['excess_share_filled']:.1%} (rank {filled.index(least) + 1}); "
        f"{filled[0]} is still first.",
        "",
        f"Wafers labeled 'none' hold {te['none_share_of_fail_dies']:.0%} of the fail dies on "
        f"labeled Test wafers, at a fail rate of {te['none_fail_rate']:.1%}.",
        "",
        f"In Training only {sum(covered) / sum(p['wafers'] for p in tr['patterns'].values()):.0%} "
        "of defect wafers have a baseline, so excess is not ranked there.",
    ]
    return "\n".join(out)


def build_retest(results: Path) -> str:
    files = json.loads((results / "retest.json").read_text(encoding="utf-8"))["files"]
    names = list(files)

    def row(label: str, cell) -> str:
        return f"| {label} | " + " | ".join(cell(files[n]) for n in names) + " |"

    def moved(a: str, b: str):
        return lambda f: f"{f['dies']['transitions'][a][b]:,}"

    out = [
        "| | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        row("Test records (PRR)", lambda f: f"{f['records']['total']:,}"),
        row("Dies with coordinates", lambda f: f"{f['dies']['total']:,}"),
        row("Records without coordinates", lambda f: f"{f['records']['without_coordinates']:,}"),
        row("Dies tested more than once", lambda f: f"{f['dies']['retested']:,}"),
        row("Record pass rate", lambda f: f"{f['yield']['record_pass_rate']:.1%}"),
        row("First-pass yield", lambda f: f"{f['yield']['first_pass']:.1%}"),
        row("Last-attempt yield", lambda f: f"{f['yield']['last_attempt']:.1%}"),
        "",
        "First attempt to last attempt, in dies:",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        *(
            row(f"{a.capitalize()} to {b}", moved(a, b))
            for a in ("pass", "fail", "invalid")
            for b in ("pass", "fail", "invalid")
        ),
        row("Last-attempt passes minus first", lambda f: f"{_net(f):+,}"),
        "",
        "First-attempt failures by hard bin, as passed on the last attempt / failed first:",
        "",
    ]
    bins = sorted({b for f in files.values() for b in f["recovery"]["by_first_hard_bin"]}, key=int)
    out += ["| Hard bin | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for b in bins:
        rows = [files[n]["recovery"]["by_first_hard_bin"].get(b) for n in names]
        cells = [f"{r['last_attempt_pass']} / {r['first_fail']}" if r else "none" for r in rows]
        out.append(f"| {b} | " + " | ".join(cells) + " |")
    out += [
        "",
        "How the file marks its retests:",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        row(
            "Records with a supersede flag (PART_FLG bit 0 or 1)",
            lambda f: f"{sum(v for k, v in f['retest_links'].items() if 'flag' in k):,}",
        ),
        row(
            "Unflagged repeats of an X/Y", lambda f: f"{f['retest_links']['inferred_repeat_xy']:,}"
        ),
        row("Retest count in the wafer record (WRR)", lambda f: str(f["wrr_retest_count"])),
        row(
            "Hard bin summary (HBR) agrees with",
            lambda f: _basis(f["hard_bin_summary_matches"]),
        ),
        "",
        "Source files:",
        "",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
        *(f"| [{n}]({f['source']}) | {f['bytes']:,} | `{f['sha256']}` |" for n, f in files.items()),
    ]
    return "\n".join(out)


def _basis(matches: list[str] | None) -> str:
    if matches is None:
        return "no summary in the file"
    return " and ".join(matches).replace("_", " ") or "neither count"


def _net(f: dict) -> int:
    return f["net_change"]["last_pass_minus_first_pass"]


def render(readme: str, block: str, begin: str = BEGIN, end: str = END) -> str:
    pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.S)
    if not pattern.search(readme):
        raise SystemExit(f"README has no {begin} ... {end} markers")
    return pattern.sub(lambda _: f"{begin}\n{block}\n{end}", readme)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--shift-doc", type=Path, default=Path("docs/shift-analysis.md"))
    ap.add_argument("--dev-doc", type=Path, default=Path("docs/model-selection.md"))
    ap.add_argument("--yield-doc", type=Path, default=Path("docs/yield-loss.md"))
    ap.add_argument("--retest-doc", type=Path, default=Path("docs/retest-yield.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    readme = [(build(args.results), BEGIN, END)]
    if list((args.results / "final").glob("*_seed*.json")):
        readme.append((build_final(args.results), FINAL_BEGIN, FINAL_END))
    targets = [(args.readme, readme)]
    if (args.results / "shift.json").exists():
        targets.append((args.shift_doc, [(build_shift(args.results), BEGIN, END)]))
    if list((args.results / "dev").glob("*_seed*.json")):
        targets.append((args.dev_doc, [(build_dev(args.results), BEGIN, END)]))
    if (args.results / "yield_loss.json").exists():
        targets.append((args.yield_doc, [(build_yield_loss(args.results), BEGIN, END)]))
    if (args.results / "retest.json").exists():
        targets.append((args.retest_doc, [(build_retest(args.results), BEGIN, END)]))
    stale = 0
    for path, blocks in targets:
        old = new = path.read_text(encoding="utf-8")
        for block, begin, end in blocks:
            new = render(new, block, begin, end)
        if not args.check:
            path.write_text(new, encoding="utf-8")
            print(f"wrote results block to {path}")
        elif new != old:
            print(f"{path} results block is stale; run `make report`")
            stale = 1
        else:
            print(f"{path} results block is current")
    return stale


if __name__ == "__main__":
    sys.exit(main())
