"""Retest-aware yield from one STDF V4 file.

A die is a test head, a wafer ID and an X/Y, so two WIR/WRR pairs with one wafer ID on one head
are one wafer tested twice. Its attempts are its PRRs in file order, the only order STDF gives, so
"last" means last in the file. Every rate over dies uses the same denominator: dies with
coordinates. Parts without coordinates are counted on their own.

Usage: python -m wm811k.retest FILE.stdf  (prints the summary as JSON)"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any

from wm811k.stdf import BinCount, Part, Stdf, StdfError, read

OUTCOMES = ("pass", "fail", "invalid")
BY_PART_ID, BY_XY, ABNORMAL_END, FAILED, PF_INVALID = 0x01, 0x02, 0x04, 0x08, 0x10


def outcome(p: Part) -> str:
    """PART_FLG bit 4 says bit 3 is not valid, so it is checked first."""
    if p.flags & PF_INVALID:
        return "invalid"
    return "fail" if p.flags & FAILED else "pass"


def _key(p: Part) -> tuple | None:
    return None if p.x is None or p.y is None else (p.head, p.wafer, p.x, p.y)


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def retest_links(parts: list[Part]) -> dict[str, int]:
    """What each attempt's supersede flags point to, against the attempts before it.
    PART_FLG bit 0 replaces an earlier part with the same PART_ID, bit 1 one at the same X/Y.
    PART_IDs often restart on each wafer, so they are matched within one head and wafer.
    A repeated X/Y with neither bit set is an inferred retest."""
    out = Counter(
        {
            k: 0
            for k in (
                "flag_xy_matched",
                "flag_xy_unmatched",
                "flag_part_id_matched",
                "flag_part_id_matched_other_xy",
                "flag_part_id_matched_no_xy",
                "flag_part_id_unmatched",
                "both_flags_set",
                "inferred_repeat_xy",
            )
        }
    )
    seen_keys: set[tuple] = set()
    seen_ids: dict[tuple, tuple | None] = {}  # (head, wafer, PART_ID) -> key of latest attempt
    for p in parts:
        key = _key(p)
        repeat = key is not None and key in seen_keys
        by_id, by_xy = p.flags & BY_PART_ID, p.flags & BY_XY
        pid = (p.head, p.wafer, p.part_id)
        if by_id and by_xy:
            out["both_flags_set"] += 1  # the spec says the two bits are mutually exclusive
        elif by_xy:
            out["flag_xy_matched" if repeat else "flag_xy_unmatched"] += 1
        elif by_id:
            if not p.part_id or pid not in seen_ids:
                out["flag_part_id_unmatched"] += 1
            elif key is None or seen_ids[pid] is None:
                out["flag_part_id_matched_no_xy"] += 1
            elif seen_ids[pid] == key:
                out["flag_part_id_matched"] += 1
            else:
                out["flag_part_id_matched_other_xy"] += 1
        elif repeat:
            out["inferred_repeat_xy"] += 1
        if key is not None:
            seen_keys.add(key)
        if p.part_id:
            seen_ids[pid] = key
    return dict(out)


def _bins(parts: list[Part], attr: str) -> dict[str, int]:
    c = Counter(getattr(p, attr) for p in parts if getattr(p, attr) is not None)
    return {str(b): n for b, n in sorted(c.items())}


def bin_recovery(dies: list[list[Part]]) -> dict[str, dict[str, int]]:
    """Dies whose first attempt failed, by that attempt's hard bin: how many were tested again
    and how many passed on the last attempt."""
    out: dict[int, dict[str, int]] = {}
    for a in dies:
        if outcome(a[0]) == "fail":
            row = out.setdefault(
                a[0].hard_bin, {"first_fail": 0, "retested": 0, "last_attempt_pass": 0}
            )
            row["first_fail"] += 1
            row["retested"] += len(a) > 1
            row["last_attempt_pass"] += outcome(a[-1]) == "pass"
    return {str(b): row for b, row in sorted(out.items())}


def reconcile(rows: list[BinCount], parts: list[Part], last: list[Part], attr: str) -> dict | None:
    """Compare the file's bin summary with counts from the PRRs, on two counting bases.
    Scope: the all-head summary (HEAD_NUM 255) when present; else, head by head, that head's
    total (SITE_NUM 255) or else the sum of its per-site records. Two scopes of one head are
    never added together."""
    if not rows:
        return None
    if any(r.head == 255 for r in rows):
        scope, used = "all heads (HEAD_NUM 255)", [r for r in rows if r.head == 255]
    else:
        scope, used = {}, []
        for head in sorted({r.head for r in rows}):
            mine = [r for r in rows if r.head == head]
            total = [r for r in mine if r.site == 255]
            scope[str(head)] = "head total (SITE_NUM 255)" if total else "sum of per-site records"
            used += total or mine
    file_counts = Counter()
    for r in used:
        file_counts[r.number] += r.count
    no_xy = [p for p in parts if _key(p) is None]
    bases = {
        "every_record": Counter(getattr(p, attr) for p in parts),
        "last_attempt_per_die": Counter(getattr(p, attr) for p in last + no_xy),
    }
    diffs = {}
    for name, counted in bases.items():
        counted.pop(None, None)
        diffs[name] = {
            str(b): file_counts[b] - counted[b]
            for b in sorted(set(file_counts) | set(counted))
            if file_counts[b] != counted[b]
        }
    return {
        "scope": scope,
        "file_total": sum(file_counts.values()),
        "matches": [name for name, d in diffs.items() if not d],
        "differences": diffs,  # file count minus PRR count, per bin, where they differ
    }


def summarize(stdf: Stdf) -> dict[str, Any]:
    parts = stdf.parts
    dies: dict[tuple, list[Part]] = {}
    for p in parts:
        if (key := _key(p)) is not None:
            dies.setdefault(key, []).append(p)
    first = [a[0] for a in dies.values()]
    last = [a[-1] for a in dies.values()]
    matrix = {a: {b: 0 for b in OUTCOMES} for a in OUTCOMES}
    for f, la in zip(first, last, strict=True):
        matrix[outcome(f)][outcome(la)] += 1
    first_pass = sum(outcome(p) == "pass" for p in first)
    last_pass = sum(outcome(p) == "pass" for p in last)
    into_pass = sum(matrix[a]["pass"] for a in OUTCOMES if a != "pass")
    out_of_pass = sum(matrix["pass"][b] for b in OUTCOMES if b != "pass")
    retested = [a for a in dies.values() if len(a) > 1]
    no_xy = [p for p in parts if _key(p) is None]
    record_pass = sum(outcome(p) == "pass" for p in parts)
    rows = [{p.wafer_row for p in a} for a in dies.values()]
    wafer_dies = Counter(r for s in rows for r in s)
    wafer_retested = Counter(
        r for s, a in zip(rows, dies.values(), strict=True) if len(a) > 1 for r in s
    )
    # A retest-only file lacks the dies that passed first time, so die yields would mislead.
    partial = stdf.retest_bins is not None
    return {
        "byte_order": stdf.byte_order,
        "test_order": "file order of PRR records; the file gives no other",
        "records": {
            "total": len(parts),
            "by_outcome": {o: sum(outcome(p) == o for p in parts) for o in OUTCOMES},
            "abnormal_end": sum(bool(p.flags & ABNORMAL_END) for p in parts),
            "without_coordinates": len(no_xy),
            "without_coordinates_by_outcome": {
                o: sum(outcome(p) == o for p in no_xy) for o in OUTCOMES
            },
        },
        "dies": {
            "total": len(dies),
            "retested": len(retested),
            "attempts": {str(k): v for k, v in sorted(Counter(map(len, dies.values())).items())},
            "first_attempt": {o: sum(outcome(p) == o for p in first) for o in OUTCOMES},
            "last_attempt": {o: sum(outcome(p) == o for p in last) for o in OUTCOMES},
            "transitions": matrix,  # rows: first attempt, columns: last attempt
        },
        # last_pass - first_pass always equals into_pass - out_of_pass; both sides are shown
        # so a reader can see how much of the change is recovery and how much is loss.
        "net_change": {
            "last_pass_minus_first_pass": last_pass - first_pass,
            "into_pass": into_pass,
            "out_of_pass": out_of_pass,
        },
        "yield": {
            "record_pass_rate": _rate(record_pass, len(parts)),  # per record, not per die
            "first_pass": None if partial else _rate(first_pass, len(dies)),
            "last_attempt": None if partial else _rate(last_pass, len(dies)),
        },
        "recovery": {
            "first_fail_retested": sum(outcome(a[0]) == "fail" for a in retested),
            "fail_to_pass": matrix["fail"]["pass"],
            "by_first_hard_bin": bin_recovery(list(dies.values())),
        },
        "retest_links": retest_links(parts),
        "bins": {
            "hard_first_attempt": _bins(first, "hard_bin"),
            "hard_last_attempt": _bins(last, "hard_bin"),
            "soft_first_attempt": _bins(first, "soft_bin"),
            "soft_last_attempt": _bins(last, "soft_bin"),
        },
        "bin_summary_check": {
            "hard": reconcile(stdf.hard_bins, parts, last, "hard_bin"),
            "soft": reconcile(stdf.soft_bins, parts, last, "soft_bin"),
        },
        "wafers": [
            {
                "wafer_id": w.wafer_id,
                "head": w.head,
                "has_wir": w.has_wir,
                "has_wrr": w.has_wrr,
                "wrr_wafer_id": w.wrr_wafer_id,
                "file": {"part_cnt": w.part_cnt, "rtst_cnt": w.rtst_cnt, "good_cnt": w.good_cnt},
                # counted per WIR: a die tested in two WIRs of one wafer is in both rows
                "records": sum(p.wafer_row == i for p in parts),
                "dies": wafer_dies[i],
                "retested_dies": wafer_retested[i],
            }
            for i, w in enumerate(stdf.wafers)
        ],
        # An RDR marks a file of retests only, meant to be merged with the first pass elsewhere.
        "retest_data_file": stdf.retest_bins,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help="STDF V4 file")
    path = ap.parse_args().path
    try:
        stdf = read(path)
    except (StdfError, OSError) as e:
        raise SystemExit(f"wm811k.retest: {path}: {e}") from None
    print(json.dumps(summarize(stdf), indent=2))


if __name__ == "__main__":
    main()
