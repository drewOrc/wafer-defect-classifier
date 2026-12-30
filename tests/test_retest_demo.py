import hashlib
import json
from pathlib import Path

import pytest

from tests.test_retest import F, P, Writer, hand_example
from wm811k import retest_demo
from wm811k.report import BEGIN, build_retest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _files() -> dict:
    return json.loads((RESULTS / "retest.json").read_text(encoding="utf-8"))["files"]


def _flat(path: str) -> str:
    return " ".join((ROOT / path).read_text(encoding="utf-8").split())


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """Two hand-built files standing in for the demo files, which are not in the repo."""
    data = {
        "a.stdf": hand_example(),
        "b.stdf": Writer().wir("SECRET").prr(0, 0, F, hard=8, part_id="PID").prr(0, 0, P)
        .prr(1, 0, F, hard=8).prr(2, 0, F, hard=2).wrr(rtst=1).done(),
    }  # fmt: skip
    for name, body in data.items():
        (tmp_path / name).write_bytes(body)
    sha = {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    monkeypatch.setattr(retest_demo, "SHA256", sha)
    return tmp_path


def test_only_totals_are_published(demo):
    b = retest_demo.run(demo)["files"]["b.stdf"]
    assert b["dies"]["total"] == 3 and b["wrr_retest_count"] == 1
    assert b["recovery"]["by_first_hard_bin"] == {
        "2": {"first_fail": 1, "retested": 0, "last_attempt_pass": 0},
        "8": {"first_fail": 2, "retested": 1, "last_attempt_pass": 1},
    }
    text = json.dumps(b)
    assert "SECRET" not in text and "PID" not in text


def test_a_changed_or_missing_file_stops_before_anything_is_written(demo, monkeypatch):
    out = demo / "results"
    monkeypatch.setattr("sys.argv", ["retest_demo", "--stdf-dir", str(demo), "--results", str(out)])
    with (demo / "b.stdf").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(SystemExit, match="b.stdf: SHA-256"):
        retest_demo.main()
    (demo / "b.stdf").unlink()
    with pytest.raises(SystemExit, match="b.stdf not found"):
        retest_demo.main()
    assert not out.exists()


def test_main_writes_the_totals_and_both_figures_and_report_reads_them(demo, monkeypatch):
    out = demo / "results"
    out.mkdir()
    monkeypatch.setattr("sys.argv", ["retest_demo", "--stdf-dir", str(demo), "--results", str(out)])
    retest_demo.main()
    assert {p.name for p in (out / "figures").iterdir()} == {
        "retest_yield.png",
        "retest_recovery.png",
    }
    block = build_retest(out)
    # from the hand-worked example: 3 of 7 dies pass first, 4 of 7 last, 7 of 15 records
    assert "| Record pass rate | 46.7% | 25.0% |" in block
    assert "| First-pass yield | 42.9% | 0.0% |" in block
    assert "| Last-attempt yield | 57.1% | 33.3% |" in block
    assert "| Invalid to pass | 1 | 0 |" in block
    assert "| Records with a supersede flag (PART_FLG bit 0 or 1) | 3 | 0 |" in block


def test_committed_totals_are_the_agreed_ones_from_the_pinned_files():
    files = _files()
    assert {n: f["sha256"] for n, f in files.items()} == retest_demo.SHA256
    agreed = {"demofile.stdf": (1619, 1456, 162, 83, 0), "lot2.stdf": (1569, 1456, 113, 46, 0)}
    for name, f in files.items():
        moves = f["dies"]["transitions"]
        assert agreed[name] == (
            f["records"]["total"],
            f["dies"]["total"],
            f["dies"]["first_attempt"]["fail"],
            moves["fail"]["pass"],
            moves["pass"]["fail"],
        )
        bins = f["recovery"]["by_first_hard_bin"].values()
        assert sum(b["first_fail"] for b in bins) == f["dies"]["first_attempt"]["fail"]
        assert sum(b["last_attempt_pass"] for b in bins) == moves["fail"]["pass"]


def test_hand_written_numbers_match_the_committed_totals():
    both = demo, lot2 = [_files()[n] for n in ("demofile.stdf", "lot2.stdf")]
    y = demo["yield"]
    gap = [(f["yield"]["last_attempt"] - f["yield"]["record_pass_rate"]) * 100 for f in both]
    share = [f["recovery"]["fail_to_pass"] / f["dies"]["first_attempt"]["fail"] for f in both]
    rows = [i for f in both for i in f["recovery"]["by_first_hard_bin"].items()]
    total = sum(r["last_attempt_pass"] for _, r in rows)
    main_two = sum(r["last_attempt_pass"] for b, r in rows if b in ("8", "20"))
    others = sum(r["first_fail"] for b, r in rows if b not in ("8", "20"))
    recovered = f"{main_two} of the {total} recovered dies first failed in hard bin 8 or 20"
    readme, doc = _flat("README.md"), _flat("docs/retest-yield.md")
    for text in (
        f"passes {y['record_pass_rate']:.1%} of its test records, {y['first_pass']:.1%} of its "
        f"dies on the first attempt and {y['last_attempt']:.1%} on the last",
        f"{share[0]:.0%} in one file and {share[1]:.0%} in the other",
        recovered,
        f"in the other bins {total - main_two} of {others} recovered",
        f"{demo['dies']['retested']} and {lot2['dies']['retested']} dies are tested twice",
    ):
        assert text in readme, text
    for text in (
        f"is {gap[0]:.1f} points above the record pass rate, and in lot2.stdf {gap[1]:.1f} points",
        f"{demo['recovery']['fail_to_pass']} of {demo['dies']['first_attempt']['fail']} passed",
        f"{lot2['recovery']['fail_to_pass']} of {lot2['dies']['first_attempt']['fail']} in lot2",
        recovered,
        f"In the other bins {total - main_two} of {others} recovered",
        retest_demo.COMMIT,
    ):
        assert text in doc, text
    small = [sum(r["first_fail"] for b, r in rows if b == n) for n in ("4", "7", "16", "17")]
    assert f"hold {small[0]}, {small[1]}, {small[2]} and {small[3]} first failures" in doc
    # "only one die that passed first was tested again"
    assert sum(f["dies"]["retested"] - f["recovery"]["first_fail_retested"] for f in both) == 1
    for f in both:  # claims made in words
        assert f["recovery"]["first_fail_retested"] == f["dies"]["first_attempt"]["fail"]
        assert f["hard_bin_summary_matches"] == ["every_record"]
        assert f["wrr_retest_count"] == 0
        assert not any(v for k, v in f["retest_links"].items() if "flag" in k)
        assert set(f["dies"]["attempts"]) == {"1", "2"}


def test_the_doc_keeps_spec_rules_apart_from_reader_limits():
    doc = (ROOT / "docs" / "retest-yield.md").read_text(encoding="utf-8")
    assert BEGIN in doc
    rules, limits = doc.split("Limits of this version of the reader:")
    assert "**One MRR, last.**" in rules.split("Required by the STDF V4 specification:")[1]
    assert "**One open wafer per head.**" in limits
