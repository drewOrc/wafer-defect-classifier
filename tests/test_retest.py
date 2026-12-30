"""Retest-aware yield on STDF files written here byte by byte, so each answer is known."""

import hashlib
import struct
from pathlib import Path

import pytest

from wm811k.retest import main, summarize
from wm811k.stdf import StdfError, parse, read

FIXTURE = Path(__file__).parent / "fixtures" / "stdf" / "HY-LOT-04_W01.stdf"
P, F, INVALID = 0x00, 0x08, 0x10  # PART_FLG outcome bits
BY_ID, BY_XY, ABNORMAL = 0x01, 0x02, 0x04


class Writer:
    """Just enough of an STDF V4 writer for these tests."""

    def __init__(self, order: str = "<"):
        self.e, self.out = order, bytearray()
        self.rec(0, 10, struct.pack("BB", 2 if order == "<" else 1, 4))  # FAR

    def rec(self, typ: int, sub: int, body: bytes) -> "Writer":
        self.out += struct.pack(self.e + "HBB", len(body), typ, sub) + body
        return self

    def cn(self, s: str) -> bytes:
        return bytes([len(s)]) + s.encode()

    def wir(self, wafer: str, head: int = 1, grp: int = 255) -> "Writer":
        return self.rec(2, 10, struct.pack(self.e + "BBI", head, grp, 0) + self.cn(wafer))

    def wrr(self, head=1, part=0xFFFFFFFF, rtst=0xFFFFFFFF, good=0xFFFFFFFF, wafer="", grp=255):
        body = struct.pack(self.e + "BBIIIIII", head, grp, 0, part, rtst, 0xFFFFFFFF, good, 0)
        return self.rec(2, 20, body + self.cn(wafer))

    def prr(self, x, y, flags=P, hard=None, soft=None, part_id="", head=1, site=1):
        hard = (1 if flags == P else 5) if hard is None else hard
        soft = hard if soft is None else soft
        body = struct.pack(self.e + "BBBHHHhhI", head, site, flags, 10, hard, soft, x, y, 0)
        return self.rec(5, 20, body + self.cn(part_id))

    def bin_row(self, sub: int, number: int, count: int, head=255, site=255, pf=b"P"):
        return self.rec(1, sub, struct.pack(self.e + "BBHIc", head, site, number, count, pf))

    def done(self) -> bytes:
        return bytes(self.out) + struct.pack(self.e + "HBBI", 4, 1, 20, 0)  # MRR ends every file


def hand_example(order: str = "<") -> bytes:
    """Seven dies on one wafer and one part without coordinates.
    A pass; B F->P, C F->F (no flag); D P->F (flag X/Y); E invalid->P (flag PART_ID, matched;
    its first attempt sets the fail bit too, which the invalid bit overrides);
    F P->invalid (flag PART_ID, unmatched); G F->F->P (no flags)."""
    w = Writer(order).wir("W1")
    w.prr(0, 0, part_id="a")
    w.prr(1, 0, F, part_id="b1").prr(2, 0, F, part_id="c1").prr(3, 0, P, part_id="d1")
    w.prr(4, 0, INVALID | F, hard=9, part_id="e").prr(5, 0, P, part_id="f1")
    w.prr(6, 0, F, part_id="g1").prr(-32768, -32768, P, part_id="loose")
    w.prr(1, 0, P, part_id="b2").prr(2, 0, F, part_id="c2").prr(3, 0, F | BY_XY, part_id="d2")
    w.prr(4, 0, P | BY_ID, part_id="e").prr(5, 0, INVALID | BY_ID, hard=9, part_id="f2")
    w.prr(6, 0, F, part_id="g2").prr(6, 0, P, part_id="g3")
    return w.wrr(part=15, rtst=0).done()


def test_hand_example_counts_every_outcome_and_transition():
    s = summarize(parse(hand_example()))
    assert s["records"]["total"] == 15
    assert s["records"]["without_coordinates"] == 1
    d = s["dies"]
    assert (d["total"], d["retested"], d["attempts"]) == (7, 6, {"1": 1, "2": 5, "3": 1})
    assert d["first_attempt"] == {"pass": 3, "fail": 3, "invalid": 1}  # A D F / B C G / E
    assert d["last_attempt"] == {"pass": 4, "fail": 2, "invalid": 1}  # A B E G / C D / F
    t = d["transitions"]
    assert (t["pass"]["pass"], t["fail"]["pass"], t["invalid"]["pass"]) == (1, 2, 1)
    assert (t["pass"]["fail"], t["pass"]["invalid"], t["fail"]["fail"]) == (1, 1, 1)
    assert sum(sum(r.values()) for r in t.values()) == 7
    assert s["yield"] == {"record_pass_rate": 7 / 15, "first_pass": 3 / 7, "last_attempt": 4 / 7}
    assert s["recovery"] == {
        "first_fail_retested": 3,
        "fail_to_pass": 2,
        "by_first_hard_bin": {"5": {"first_fail": 3, "retested": 3, "last_attempt_pass": 2}},
    }


def test_net_change_counts_invalid_on_both_sides():
    """Invalid -> pass raises last-attempt yield, so it counts as into pass, as pass -> invalid
    counts as out of pass. By hand: into B E G = 3, out D F = 2, and 4 - 3 = 3 - 2."""
    net = summarize(parse(hand_example()))["net_change"]
    assert net == {"last_pass_minus_first_pass": 1, "into_pass": 3, "out_of_pass": 2}


def test_supersede_flags_matches_and_inferred_retests_are_kept_apart():
    links = summarize(parse(hand_example()))["retest_links"]
    assert links["flag_xy_matched"] == 1  # D
    assert links["flag_part_id_matched"] == 1  # E
    assert links["flag_part_id_unmatched"] == 1  # F: PART_ID f2 never seen before
    assert links["inferred_repeat_xy"] == 4  # B, C and G twice
    assert links["flag_xy_unmatched"] == links["both_flags_set"] == 0
    assert links["flag_part_id_matched_other_xy"] == links["flag_part_id_matched_no_xy"] == 0


def test_flags_that_point_nowhere_or_elsewhere_are_reported():
    w = Writer().wir("W1")
    w.prr(0, 0, part_id="h").prr(9, 9, P | BY_ID, part_id="h")  # same part, other X/Y
    w.prr(5, 5, F | BY_XY).prr(5, 5, P | BY_ID | BY_XY)  # nothing at 5,5 before; both bits
    links = summarize(parse(w.done()))["retest_links"]
    assert links["flag_part_id_matched_other_xy"] == 1
    assert links["flag_xy_unmatched"] == 1
    assert links["both_flags_set"] == 1


def test_part_id_flags_match_within_a_wafer_and_without_coordinates():
    w = Writer().wir("W1").prr(0, 0, F, part_id="1").wrr()
    w.wir("W2").prr(3, 3, P | BY_ID, part_id="1")  # IDs restart per wafer: not W1's part 1
    w.prr(-32768, -32768, F, part_id="u").prr(-32768, -32768, P | BY_ID, part_id="u")
    links = summarize(parse(w.done()))["retest_links"]
    assert links["flag_part_id_unmatched"] == 1
    assert links["flag_part_id_matched_no_xy"] == 1
    assert links["flag_part_id_matched_other_xy"] == 0


def test_big_and_little_endian_files_give_the_same_summary():
    big, little = summarize(parse(hand_example(">"))), summarize(parse(hand_example("<")))
    assert (big["byte_order"], little["byte_order"]) == ("big", "little")
    big.pop("byte_order"), little.pop("byte_order")
    assert big == little


def test_same_xy_on_two_wafers_are_two_dies_and_parts_outside_a_wafer_have_none():
    w = Writer().wir("W1").prr(0, 0, F).wrr().wir("W2").prr(0, 0, P).wrr()
    w.prr(0, 0, P)  # after the WRR: no open wafer, so a die of its own
    s = summarize(parse(w.done()))
    assert s["dies"]["total"] == 3
    assert s["dies"]["retested"] == 0
    assert parse(w.done()).parts[-1].wafer is None


def test_wafer_summary_sits_beside_the_counts_from_its_parts():
    s = summarize(parse(hand_example()))
    (wafer,) = s["wafers"]
    assert wafer["file"] == {"part_cnt": 15, "rtst_cnt": 0, "good_cnt": None}
    assert (wafer["records"], wafer["dies"], wafer["retested_dies"]) == (15, 7, 6)
    assert (wafer["has_wir"], wafer["wrr_wafer_id"]) == (True, None)


def test_one_wafer_id_in_two_wirs_is_one_wafer_tested_twice_without_double_counting():
    w = Writer().wir("W1").prr(0, 0, F).wrr(wafer="W1").wir("W1").prr(0, 0, P).wrr()
    s = summarize(parse(w.done()))
    assert s["dies"]["retested"] == 1
    assert [r["records"] for r in s["wafers"]] == [1, 1]
    assert s["wafers"][0]["wrr_wafer_id"] == "W1"


def test_two_wir_ids_with_one_wrr_id_are_one_wafer_and_its_retest_counts():
    w = Writer().wir("TMP1").prr(0, 0, F, part_id="1").wrr(wafer="W1")
    w.wir("TMP2").prr(0, 0, P | BY_ID, part_id="1").wrr(wafer="W1")
    s = summarize(parse(w.done()))
    assert (s["dies"]["total"], s["dies"]["retested"]) == (1, 1)
    assert s["retest_links"]["flag_part_id_matched"] == 1


def test_one_wir_id_with_two_wrr_ids_is_two_wafers_and_no_retest():
    w = Writer().wir("TMP").prr(0, 0, F).wrr(wafer="W1").wir("TMP").prr(0, 0, P).wrr(wafer="W2")
    s = summarize(parse(w.done()))
    assert (s["dies"]["total"], s["dies"]["retested"]) == (2, 0)


def test_the_wir_id_is_used_when_the_wrr_gives_none():
    no_id = struct.pack("<BBI", 1, 255, 0) + struct.pack("<I", 1)  # ends after PART_CNT
    w = Writer().wir("W1").prr(0, 0, F).wrr(wafer="").wir("W1").prr(0, 0, P).rec(2, 20, no_id)
    stdf = parse(w.done())
    assert [p.wafer for p in stdf.parts] == ["W1", "W1"]
    assert summarize(stdf)["dies"]["retested"] == 1


def test_a_wrr_without_its_wir_is_kept_and_marked():
    s = summarize(parse(Writer().prr(0, 0, P).wrr(part=5, wafer="X9").done()))
    (row,) = s["wafers"]
    assert (row["wafer_id"], row["has_wir"], row["file"]["part_cnt"]) == ("X9", False, 5)


def test_two_heads_test_two_wafers_at_once():
    w = Writer().wir("A", head=1).wir("B", head=2)
    w.prr(0, 0, F, head=1).prr(0, 0, P, head=2).prr(0, 0, P, head=1)
    parts = parse(w.done()).parts
    assert [p.wafer for p in parts] == ["A", "B", "A"]
    assert summarize(parse(w.done()))["dies"]["retested"] == 1


def test_the_same_xy_on_two_heads_is_two_dies_even_outside_a_wafer():
    dies = summarize(parse(Writer().prr(0, 0, F, head=1).prr(0, 0, P, head=2).done()))["dies"]
    assert (dies["total"], dies["retested"]) == (2, 0)


def test_bin_summary_is_compared_in_one_scope_on_two_bases():
    w = Writer().wir("W1").prr(0, 0, F, hard=5).prr(0, 0, P, hard=1).prr(1, 0, P, hard=1)
    w.bin_row(40, 1, 2).bin_row(40, 5, 1, pf=b"F")  # all heads: counts every record
    w.bin_row(40, 1, 99, head=1, site=1)  # per-site row, must not be added to the summary
    check = summarize(parse(w.done()))["bin_summary_check"]
    hard = check["hard"]
    assert hard["scope"] == "all heads (HEAD_NUM 255)"
    assert hard["file_total"] == 3
    assert hard["matches"] == ["every_record"]
    assert hard["differences"]["last_attempt_per_die"] == {"5": 1}
    assert check["soft"] is None  # the file has no SBR


def test_without_a_summary_each_head_uses_its_total_or_else_its_sites():
    w = Writer().prr(0, 0, P, head=1, site=1).prr(1, 0, P, head=2, site=1).prr(2, 0, P, head=2)
    w.bin_row(50, 1, 1, head=1, site=255).bin_row(50, 1, 1, head=1, site=1)  # total and site
    w.bin_row(50, 1, 1, head=2, site=1).bin_row(50, 1, 1, head=2, site=2)  # sites only
    soft = summarize(parse(w.done()))["bin_summary_check"]["soft"]
    assert soft["scope"] == {"1": "head total (SITE_NUM 255)", "2": "sum of per-site records"}
    assert soft["file_total"] == 3
    assert soft["matches"] == ["every_record", "last_attempt_per_die"]


def test_retest_data_file_and_abnormal_end_are_reported():
    w = Writer().rec(1, 70, struct.pack("<HHH", 2, 5, 7)).wir("W1").prr(0, 0, F | ABNORMAL)
    s = summarize(parse(w.done()))
    assert s["retest_data_file"] == [5, 7]
    assert s["yield"]["first_pass"] is None and s["yield"]["last_attempt"] is None
    assert s["yield"]["record_pass_rate"] == 0
    assert s["records"]["abnormal_end"] == 1
    every = Writer().rec(1, 70, struct.pack("<H", 0)).done()  # NUM_BINS 0: all bins
    assert summarize(parse(every))["retest_data_file"] == "all"


def _prr_body() -> bytes:
    """A PRR up to PART_ID ("p"), before the optional PART_TXT and PART_FIX."""
    return struct.pack("<BBBHHHhhI", 1, 1, P, 3, 1, 1, 0, 0, 0) + b"\x01p"


def test_trailing_text_fields_may_be_left_out_or_given_whole():
    for tail in (b"", b"\x00", b"\x02hi", b"\x02hi\x01\xff"):
        (part,) = parse(Writer().rec(5, 20, _prr_body() + tail).done()).parts
        assert part.part_id == "p"


def test_mrr_descriptions_may_be_left_out_or_given_whole():
    for tail in (b"", b" ", b" \x02ok", b" \x02ok\x00"):
        assert parse(Writer().rec(1, 20, struct.pack("<I", 0) + tail).out).parts == []


def test_trailing_optional_fields_may_be_left_out():
    body = struct.pack("<BBBHH", 1, 1, P, 3, 1)  # up to HARD_BIN, the last required field
    part = parse(Writer().rec(5, 20, body).done()).parts[0]
    assert (part.soft_bin, part.x, part.y, part.part_id) == (None, None, None, "")


def test_an_empty_file_has_no_rates_rather_than_a_division_by_zero():
    s = summarize(parse(Writer().done()))
    assert s["yield"] == {"record_pass_rate": None, "first_pass": None, "last_attempt": None}


@pytest.mark.parametrize(
    "data, message",
    [
        (hand_example()[:-1], "runs past the end"),
        (hand_example()[:-8], "does not end with an MRR"),  # cut at a record boundary
        (Writer().rec(1, 20, b"").out, "MRR record too short"),  # FAR + an empty MRR
        (Writer().rec(1, 20, b"\x00\x00").out, "MRR record ends inside a field"),
        (Writer().rec(1, 20, b"\0\0\0\0 \x03a").out, "MRR string runs past"),  # USR_DESC
        (Writer().rec(1, 20, b"\0\0\0\0 \x00\x02a").out, "MRR string runs past"),  # EXC_DESC
        (Writer().rec(5, 20, _prr_body() + b"\x03a").done(), "PRR string runs past"),  # PART_TXT
        (Writer().rec(5, 20, _prr_body() + b"\x00\x02a").done(), "PRR string runs past"),
        (
            Writer().rec(2, 20, struct.pack("<BBI6I", 1, 255, 0, *[0] * 6) + b"\x00\x04x").done(),
            "WRR string runs past",
        ),  # FABWF_ID says 4 bytes, 1 follows
        (
            Writer().rec(1, 40, struct.pack("<BBHIc", 255, 255, 1, 1, b"P") + b"\x05ab").done(),
            "HBR string runs past",
        ),  # HBIN_NAM says 5 bytes, 2 follow
        (b"\x02\x00\x00\x0a\x02\x04", "does not end with an MRR"),
        (Writer().rec(5, 20, struct.pack("<BBBHHHhB", 1, 1, 0, 3, 1, 1, 0, 0)).done(), "inside"),
        (hand_example() + b"\x00\x00", "inside a record header"),
        (b"\x02\x00\x01\x0a\x02\x04", "does not start with a FAR"),
        (b"\x02\x00\x00\x0a\x02\x03", "only V4"),
        (b"\x02\x00\x00\x0a\x01\x04", "CPU_TYPE"),
        (Writer().rec(5, 20, struct.pack("<BBBH", 1, 1, 0, 3)).done(), "PRR record too short"),
        (Writer().rec(2, 10, b"\x01\xff\x00\x00\x00\x00\x05ab").done(), "past the record"),
        (hand_example() + hand_example(), "record 0,10 at byte .* follows the MRR"),
        (hand_example()[:-8] + hand_example(), "second FAR"),  # the first one lost its MRR
        (Writer().wir("W1").prr(0, 0).wir("W2").wrr().done(), "before the WRR"),
        (Writer().wir("W1", grp=1).prr(0, 0).wrr(part=1, grp=2).done(), "SITE_GRP 2, its WIR 1"),
    ],
)
def test_a_damaged_file_raises_instead_of_giving_a_partial_answer(data, message):
    with pytest.raises(StdfError, match=message):
        parse(data)


def test_a_wafer_left_open_at_the_end_is_reported():
    w = Writer().wir("W1").prr(0, 0).wrr().wir("W2").prr(0, 0)
    s = summarize(parse(w.done()))
    assert [x["has_wrr"] for x in s["wafers"]] == [True, False]
    assert s["dies"]["total"] == 2  # its dies still count


def test_a_wrr_with_the_same_site_group_closes_its_wafer():
    s = summarize(parse(Writer().wir("W1", grp=1).prr(0, 0).wrr(part=1, grp=1).done()))
    assert s["wafers"][0]["file"]["part_cnt"] == 1


def test_the_command_line_reports_a_bad_file_in_one_line(tmp_path, monkeypatch):
    bad = tmp_path / "bad.stdf"
    bad.write_bytes(b"not stdf")
    monkeypatch.setattr("sys.argv", ["retest", str(bad)])
    with pytest.raises(SystemExit, match="does not start with a FAR") as e:
        main()
    assert e.value.code not in (0, None)  # a message as the code: printed, exit status 1


def test_tsmap_fixture_is_the_pinned_upstream_file():
    digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert digest == "26422922dd77bb856bd2e2c338048f6af151bda04f32f3eef06872bbfb761ad2"
    readme = (FIXTURE.parent / "README.md").read_text()
    assert digest in readme and "9214f9b392dab87ed59d79e2704919464b436b76" in readme
    assert "Permission is hereby granted" in (FIXTURE.parent / "LICENSE-tsmap").read_text()


def test_a_file_from_another_writer_reads_and_reconciles():
    """tsmap writes little-endian with four sites; every die of this wafer passes, so the file
    checks the reader, not the retest logic."""
    s = summarize(read(FIXTURE))
    assert s["byte_order"] == "little"
    assert s["records"]["total"] == s["dies"]["total"] == 145
    assert s["dies"]["retested"] == 0
    assert {p.site for p in read(FIXTURE).parts} == {1, 2, 3, 4}
    assert s["bin_summary_check"]["hard"]["matches"] == ["every_record", "last_attempt_per_die"]
    assert s["bin_summary_check"]["soft"]["matches"] == ["every_record", "last_attempt_per_die"]
    assert s["wafers"][0]["file"] == {"part_cnt": 145, "rtst_cnt": None, "good_cnt": 145}
