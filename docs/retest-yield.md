# Yield with retests kept apart

A tester writes one record each time it tests a part, so a die tested twice
is in the file twice. Whether a yield counts records or dies, and which
attempt it uses, changes the answer. `make retest` reads STDF V4, the
testers' own log format, and reports each count under its own name.

## Definitions

- **Die**: a test head, a wafer ID and an X/Y. Its attempts are its part
  records (PRR) in file order.
- **Record pass rate**: passing records over all records. A die tested twice
  counts twice.
- **First-pass yield**: dies that passed on the first attempt, over dies with
  coordinates.
- **Last-attempt yield**: dies that passed on the last attempt in the file,
  over the same dies. It is not called final yield, because the file does not
  say whether more testing followed.
- **Invalid**: the tester gave no pass/fail result (PART_FLG bit 4). It is
  counted apart from pass and fail, and stays in the denominator.
- **Net change**: last-attempt passes minus first-attempt passes, which
  equals dies that moved into pass minus dies that moved out of it.

Records without coordinates cannot be tied to a die, so they are counted on
their own and left out of both die yields.

## Data

Two public demo files that [PySTDF](https://github.com/cmars/pystdf)
distributes. Its [data README](https://github.com/cmars/pystdf/blob/2215079c00e2f7b4c0be133baef4bf2a70d25859/data/README)
says they came from Galaxy Semiconductor's website, where they demonstrated
that company's tools. Whether they were recorded on a real tester or made up
is not known, so read them as a worked example, not as a product's yield. No
separate licence is stated for the data, so the files are not in this repo;
only the totals below are published.

## Result

<!-- BEGIN RESULTS -->
| | demofile.stdf | lot2.stdf |
|---|---:|---:|
| Test records (PRR) | 1,619 | 1,569 |
| Dies with coordinates | 1,456 | 1,456 |
| Records without coordinates | 0 | 0 |
| Dies tested more than once | 163 | 113 |
| Record pass rate | 85.1% | 88.5% |
| First-pass yield | 88.9% | 92.2% |
| Last-attempt yield | 94.6% | 95.4% |

First attempt to last attempt, in dies:

| | demofile.stdf | lot2.stdf |
|---|---:|---:|
| Pass to pass | 1,294 | 1,343 |
| Pass to fail | 0 | 0 |
| Pass to invalid | 0 | 0 |
| Fail to pass | 83 | 46 |
| Fail to fail | 79 | 67 |
| Fail to invalid | 0 | 0 |
| Invalid to pass | 0 | 0 |
| Invalid to fail | 0 | 0 |
| Invalid to invalid | 0 | 0 |
| Last-attempt passes minus first | +83 | +46 |

First-attempt failures by hard bin, as passed on the last attempt / failed first:

| Hard bin | demofile.stdf | lot2.stdf |
|---|---:|---:|
| 2 | 0 / 28 | 0 / 21 |
| 4 | 0 / 4 | 0 / 3 |
| 5 | 0 / 8 | 0 / 10 |
| 7 | 0 / 1 | 0 / 3 |
| 8 | 30 / 52 | 30 / 55 |
| 10 | 0 / 10 | 0 / 5 |
| 16 | 0 / 1 | none |
| 17 | 1 / 4 | none |
| 20 | 52 / 54 | 16 / 16 |

How the file marks its retests:

| | demofile.stdf | lot2.stdf |
|---|---:|---:|
| Records with a supersede flag (PART_FLG bit 0 or 1) | 0 | 0 |
| Unflagged repeats of an X/Y | 163 | 113 |
| Retest count in the wafer record (WRR) | 0 | 0 |
| Hard bin summary (HBR) agrees with | every record | every record |

Source files:

| File | Bytes | SHA-256 |
|---|---:|---|
| [demofile.stdf](https://github.com/cmars/pystdf/blob/2215079c00e2f7b4c0be133baef4bf2a70d25859/data/demofile.stdf) | 4,558,921 | `7f9e492c365239a33491dcdaf5bf43939f202536d2f945e10f1985d0254e8952` |
| [lot2.stdf](https://github.com/cmars/pystdf/blob/2215079c00e2f7b4c0be133baef4bf2a70d25859/data/lot2.stdf) | 4,418,001 | `e2a77df87fbf97c17e8e1a48bb4a702aa2307e1ce6abb41291022269af085958` |
<!-- END RESULTS -->

![Pass rate by record, by first attempt and by last attempt](../results/figures/retest_yield.png)

![First-attempt failures by hard bin, recovered or not](../results/figures/retest_recovery.png)

## Reading

- One file gives three different numbers. In demofile.stdf the last-attempt
  yield is 9.5 points above the record pass rate, and in lot2.stdf 6.9 points,
  so a yield is hard to compare until its counting rule is known.
- The bin summary in both files counts records, not dies. A yield worked out
  from it is the record pass rate, the lowest of the three.
- Every die that failed first was tested again. 83 of 162 passed on the last
  attempt in demofile.stdf and 46 of 113 in lot2.stdf.
- No die went from pass to fail, but almost none could have: across both
  files, only one die that passed first was tested again. The last-attempt
  yield could hardly have come out below the first-pass yield.
- Recovery is concentrated in two bins: 128 of the 129 recovered dies first
  failed in hard bin 8 or 20. In the other bins 1 of 98 recovered.
- Some of those other bins are too small to read on their own: bins 4, 7, 16
  and 17 hold 7, 4, 1 and 4 first failures over both files.
- Why bins 8 and 20 recover is not examined here. The files do not name their
  bins. They do log test results for about half of the parts, which this
  reader skips.
- Neither file marks its retests: no record has a supersede flag, and the
  wafer record's retest count is 0. They show only as a repeated X/Y, so here
  a retest is inferred, not declared.

## What the reader accepts

Required by the STDF V4 specification:

- **One MRR, last.** Every data stream has exactly one Master Results Record,
  and it is the last record ([STDF V4 specification](https://studylib.net/doc/29138335/stdf-v4-spec),
  p. 21). A file without one, or with anything after it, is refused.
- **WIR and WRR pairs match.** The two records around a wafer have the same
  HEAD_NUM and SITE_GRP ([V4-2007 text](https://www.roos.com/roos/documentation.nsf/3d6a93a7e05462cf85256a9c007dcaf3/92102f712ce51df48825783800832332/%24FILE/STDF%20Spec%20V4%202007.pdf#page=33),
  pp. 33 and 34). A pair whose SITE_GRP differs is refused.

Limits of this version of the reader:

- **One open wafer per head.** A second WIR on a head before its WRR is
  refused, even when it names another site group.
- **The WIR names the wafer.** The specification says a wafer ID in the WRR
  supersedes the one in the WIR (p. 34). This reader does not follow that
  yet: the summary shows both, but dies are grouped by the WIR's.
- **Unpaired wafer records are marked, not refused.** A WIR with no WRR on its
  head, or a WRR with no open WIR on its head, stays in the summary with
  `has_wrr` or `has_wir` false.
- **Retest-only files.** A file with an RDR reports no die yield, because the
  dies that passed first time are not in it. It is not merged with the file
  of the first pass.
- **Measurements are not read.** PTR and FTR records are skipped.

## Reproduce

Download the two files into `data/stdf/`, which git ignores:

```bash
mkdir -p data/stdf
base=https://raw.githubusercontent.com/cmars/pystdf/2215079c00e2f7b4c0be133baef4bf2a70d25859/data
curl -fL "$base/demofile.stdf" -o data/stdf/demofile.stdf
curl -fL "$base/lot2.stdf" -o data/stdf/lot2.stdf
make retest   # checks both SHA-256 values, writes results/retest.json and the figures
make report   # regenerates the tables above; does not need the files
```

For any other STDF V4 file, `uv run python -m wm811k.retest FILE.stdf` prints
the full summary as JSON.
