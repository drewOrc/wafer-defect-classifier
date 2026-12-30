"""Read the STDF V4 records a die-level yield needs: wafer (WIR, WRR), part result (PRR),
bin summaries (HBR, SBR) and the retest-data flag (RDR). Every other record is skipped.

A record or field cut short, a file that does not start with its only FAR and end with its
only MRR, a version other than 4, a WIR while that head's wafer is still open, or a WRR whose
SITE_GRP differs from its WIR's raises StdfError: no partial result is returned. One wafer is
open per head at a time; parallel wafers on one head in different site groups are not
supported."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

MISSING_U2, MISSING_U4, MISSING_I2 = 0xFFFF, 0xFFFFFFFF, -32768

FAR, MRR, WIR, WRR = (0, 10), (1, 20), (2, 10), (2, 20)
PRR, HBR, SBR, RDR = (5, 20), (1, 40), (1, 50), (1, 70)


class StdfError(ValueError):
    pass


@dataclass
class Part:
    """One PRR: one test attempt of one part."""

    index: int  # position among the file's PRRs, the only test order the file gives
    head: int
    site: int
    flags: int
    hard_bin: int
    soft_bin: int | None
    x: int | None
    y: int | None
    part_id: str
    wafer: str | None  # its WRR's WAFER_ID, else its WIR's; None outside a wafer
    wafer_row: int | None  # index in Stdf.wafers of that WIR


@dataclass
class Wafer:
    wafer_id: str  # the WIR's; the WRR's own is wrr_wafer_id
    head: int
    part_cnt: int | None = None
    rtst_cnt: int | None = None
    abrt_cnt: int | None = None
    good_cnt: int | None = None
    has_wir: bool = True  # False: a WRR with no open WIR on its head
    has_wrr: bool = False  # False: the file ends with this wafer still open
    wrr_wafer_id: str | None = None


@dataclass
class BinCount:
    head: int
    site: int
    number: int
    count: int
    pass_fail: str  # 'P', 'F' or ' ' (unknown)


@dataclass
class Stdf:
    byte_order: str  # 'big' or 'little'
    parts: list[Part] = field(default_factory=list)
    wafers: list[Wafer] = field(default_factory=list)
    hard_bins: list[BinCount] = field(default_factory=list)
    soft_bins: list[BinCount] = field(default_factory=list)
    # RDR present: the file holds retest data only; "all" when it lists no bins (NUM_BINS 0)
    retest_bins: list[int] | str | None = None


class _Fields:
    """Reads fields in order. STDF lets a writer drop trailing fields, so an optional field
    past the record's end gets its missing value; a required one raises StdfError."""

    def __init__(self, data: bytes, endian: str, name: str):
        self.data, self.e, self.name, self.at = data, endian, name, 0

    def _take(self, fmt: str, default):
        size = struct.calcsize(fmt)
        if self.at >= len(self.data):
            if default is _REQUIRED:
                raise StdfError(f"{self.name} record too short")
            return default
        if self.at + size > len(self.data):
            raise StdfError(f"{self.name} record ends inside a field")
        (value,) = struct.unpack_from(self.e + fmt, self.data, self.at)
        self.at += size
        return value

    def u1(self, default=None):
        return self._take("B", _REQUIRED if default is None else default)

    def u2(self, default=None):
        return self._take("H", _REQUIRED if default is None else default)

    def u4(self, default=None):
        return self._take("I", _REQUIRED if default is None else default)

    def i2(self, default=None):
        return self._take("h", _REQUIRED if default is None else default)

    def cn(self) -> str:
        n = self._take("B", 0)
        if self.at + n > len(self.data):
            raise StdfError(f"{self.name} string runs past the record")
        self.at += n
        return self.data[self.at - n : self.at].decode("latin-1")  # STDF text is 8-bit ASCII

    def rest(self, strings: int) -> None:
        """Check the trailing variable-length fields (Cn, Bn: a length byte, then the bytes)
        that are present, so one cut midway raises; leaving them all out is allowed."""
        for _ in range(strings):
            self.cn()


_REQUIRED = object()


def _opt(value: int, missing: int) -> int | None:
    return None if value == missing else value


def read(path: str | Path) -> Stdf:
    return parse(Path(path).read_bytes())


def parse(data: bytes) -> Stdf:
    # FAR comes first and is 2 bytes long, so its length field gives the byte order.
    if len(data) < 6 or data[2:4] != bytes(FAR):
        raise StdfError("not an STDF file: it does not start with a FAR record")
    if data[:2] not in (b"\x00\x02", b"\x02\x00"):
        raise StdfError("FAR record has an unexpected length")
    e = ">" if data[:2] == b"\x00\x02" else "<"
    if data[5] != 4:
        raise StdfError(f"STDF version {data[5]} is not supported, only V4")
    if (data[4], e) not in ((1, ">"), (2, "<")):
        raise StdfError(f"CPU_TYPE {data[4]} does not match the byte order of the FAR length")
    out = Stdf(byte_order="big" if e == ">" else "little")
    open_wafer: dict[int, int] = {}  # head -> index in out.wafers of its open WIR
    open_grp: dict[int, int] = {}  # head -> SITE_GRP of that WIR, which its WRR must repeat
    unnamed = 0
    at, kind = 0, None
    while at < len(data):
        if at + 4 > len(data):
            raise StdfError(f"file ends inside a record header at byte {at}")
        length, typ, sub = struct.unpack_from(e + "HBB", data, at)
        body = data[at + 4 : at + 4 + length]
        if len(body) < length:
            raise StdfError(f"record {typ},{sub} at byte {at} runs past the end of the file")
        # Two files joined end to end would read as one, with the second one's dies as retests.
        if kind == MRR:
            raise StdfError(f"record {typ},{sub} at byte {at} follows the MRR, the last record")
        if at and (typ, sub) == FAR:
            raise StdfError(f"second FAR record at byte {at}")
        at += 4 + length
        kind = (typ, sub)
        if kind == PRR:
            f = _Fields(body, e, "PRR")
            head, site, flags = f.u1(), f.u1(), f.u1()
            f.u2()  # NUM_TEST
            hard = f.u2()
            soft, x, y = f.u2(MISSING_U2), f.i2(MISSING_I2), f.i2(MISSING_I2)
            f.u4(0)  # TEST_T
            part_id = f.cn()
            f.rest(2)  # PART_TXT, PART_FIX
            out.parts.append(
                Part(
                    index=len(out.parts),
                    head=head,
                    site=site,
                    flags=flags,
                    hard_bin=hard,
                    soft_bin=_opt(soft, MISSING_U2),
                    x=_opt(x, MISSING_I2),
                    y=_opt(y, MISSING_I2),
                    part_id=part_id,
                    wafer=out.wafers[open_wafer[head]].wafer_id if head in open_wafer else None,
                    wafer_row=open_wafer.get(head),
                )
            )
        elif kind == WIR:
            f = _Fields(body, e, "WIR")
            head, grp, _ = f.u1(), f.u1(), f.u4(0)
            wafer_id = f.cn()
            if not wafer_id:
                unnamed += 1
                wafer_id = f"(unnamed {unnamed})"
            if head in open_wafer:
                raise StdfError(f"WIR on head {head} before the WRR of its open wafer")
            open_wafer[head], open_grp[head] = len(out.wafers), grp
            out.wafers.append(Wafer(wafer_id=wafer_id, head=head))
        elif kind == WRR:
            f = _Fields(body, e, "WRR")
            head, grp, _ = f.u1(), f.u1(), f.u4()
            counts = [_opt(f.u4(MISSING_U4), MISSING_U4) for _ in range(4)]
            f.u4(0)  # FUNC_CNT
            wrr_id = f.cn()
            f.rest(5)  # FABWF_ID, FRAME_ID, MASK_ID, USR_DESC, EXC_DESC
            if head in open_wafer and open_grp[head] != grp:
                raise StdfError(f"WRR on head {head} has SITE_GRP {grp}, its WIR {open_grp[head]}")
            row = open_wafer.pop(head, None)
            if row is None:
                out.wafers.append(Wafer(wafer_id=wrr_id or "(no WIR)", head=head, has_wir=False))
                row = len(out.wafers) - 1
            w = out.wafers[row]
            w.part_cnt, w.rtst_cnt, w.abrt_cnt, w.good_cnt = counts
            w.has_wrr, w.wrr_wafer_id = True, wrr_id or None
        elif kind in (HBR, SBR):
            f = _Fields(body, e, "HBR" if kind == HBR else "SBR")
            row = BinCount(f.u1(), f.u1(), f.u2(), f.u4(), f._take("c", b" ").decode("latin-1"))
            f.rest(1)  # HBIN_NAM / SBIN_NAM
            (out.hard_bins if kind == HBR else out.soft_bins).append(row)
        elif kind == MRR:
            f = _Fields(body, e, "MRR")
            f.u4()  # FINISH_T, required: an empty MRR is no proper end
            f._take("c", b" ")  # DISP_COD
            f.rest(2)  # USR_DESC, EXC_DESC
        elif kind == RDR:
            f = _Fields(body, e, "RDR")
            out.retest_bins = [f.u2() for _ in range(f.u2(0))] or "all"
    if kind != MRR:
        raise StdfError("file does not end with an MRR record, so it may be cut short")
    for p in out.parts:
        # The spec lets a WRR's wafer ID supersede its WIR's, and the WRR comes after the parts.
        if p.wafer_row is not None and out.wafers[p.wafer_row].wrr_wafer_id:
            p.wafer = out.wafers[p.wafer_row].wrr_wafer_id
    return out
