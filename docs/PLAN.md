# PLAN: wafer map defect pattern classification and SPC on WM-811K

Version 0.1 (2026-11-26). Acceptance criteria (AC) are fixed before any
result is seen. A criterion that is not met is reported as unmet, not
rewritten.

## 1. Question

Given a wafer bin map (pass / fail per die), can a small CNN name the
spatial defect pattern well enough that an engineer can go from the
pattern to a short list of candidate process steps? And, separately, does
a standard p-chart on lot fail rates say anything useful on this data, or
does overdispersion make it alarm on almost every lot?

## 2. Data

WM-811K (LSWMD.pkl), Wu, Jang and Chen, "Wafer Map Failure Pattern
Recognition and Similarity Ranking for Large-Scale Data Sets", IEEE Trans.
Semiconductor Manufacturing 28(1), 2015.

| Fact | Value | Source |
|---|---|---|
| Wafer maps | 811,457 | arXiv 2411.11029; checked again by `make prepare` (AC0) |
| Lots | about 46,393 | arXiv 2411.11029; counted by `make prepare` |
| Labeled maps | 172,950 | arXiv 2411.11029; checked by `make prepare` (AC0) |
| Classes | 9: none, Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch | Wu et al. 2015 |
| Per-class counts | not written here from memory; `make prepare` writes them to `results/data_summary.json` | AC0 |
| Download | Kaggle `qingyi/wm811k-wafer-map`, about 2.1 GB, one version (2018-02-26) | Kaggle API metadata, read 2026-11-26 |

License: the Kaggle mirror is marked CC0 by its uploader, who is not the
original rights holder. The original host (mirlab.org) was unreachable on
2026-11-26. Decision (project owner, 2026-11-26): the repo holds code (MIT)
and at most 10 example images drawn from the data; it never holds the
pickle or any converted array. The README states that the example images
are outside the MIT license and belong to the dataset's rights holders.

The pickle is untrusted input (unpickling runs code). It is read once, by
an allowlist unpickler, after its SHA-256 is checked, and converted to a
plain `.npz` that later steps read with `allow_pickle=False` (AC1).

## 3. Method

- Split: the dataset's own Training / Test label (Wu et al. 2015). A
  validation set (10 %, stratified, seeded) is carved from Training. Test
  is scored once per seed, after the configuration is chosen on
  validation.
- Input: each map resized to 64 x 64 by nearest neighbour (values stay in
  {0 off-wafer, 1 pass, 2 fail}; no interpolation invents half dies).
- Model: a small CNN trained from scratch on CPU.
- Imbalance ("none" is most of the labeled data): two settings with the
  same seeds, (a) plain cross entropy, (b) cross entropy weighted by
  inverse square root of class frequency. The setting is chosen by
  validation macro-F1, never by test.
- Baselines: majority class, and logistic regression on the flattened
  32 x 32 map, so the CNN number has something to be compared with.
- Seeds 42, 43, 44. Mean and standard deviation over seeds.
- SPC: per lot, n = dies on the wafers of the lot, d = fail dies. A
  standard p-chart (p-bar +/- 3 sigma_i) and a Laney p' chart (sigma
  scaled by the moving range of the z-scores) on all lots. WM-811K has no
  timestamps, so lots are plotted in lot-number order; the chart shows
  how the limits behave, not a real time series.

## 4. Acceptance criteria

| AC | Criterion | How it is checked |
|---|---|---|
| AC0 | `make prepare` reads the pickle, records its SHA-256 in `results/data_summary.json`, and fails unless total = 811,457 and labeled = 172,950. Per-class and split counts are written to the same file. | exit code; committed JSON |
| AC1 | The pickle is only ever opened by the allowlist unpickler; a pickle that calls `os.system` is refused. Every later step reads `.npz` with `allow_pickle=False`. | `tests/test_data.py` |
| AC2 | Test-set macro-F1 over 9 classes, mean over 3 seeds, is at least 0.80 for the chosen setting, and beats both baselines. Macro-F1 over the 8 defect classes (excluding none) is reported next to it. The 0.80 bar is set here before training, not taken from a paper. | `results/metrics_*.json` |
| AC3 | Per-class precision, recall, F1, and the 9 x 9 confusion matrix (counts and row-normalized) are written as JSON and PNG for every seed. | files exist; `tests/test_metrics.py` covers the code |
| AC4 | Both imbalance settings are reported on validation and test for every seed; the choice between them is made on validation only. | results JSON; README table |
| AC5 | Rerunning `make train SEED=42` from a clean clone gives a byte-identical metrics JSON (CPU, deterministic algorithms, fixed thread count). | manual rerun once, recorded in DEVLOG; `tests/test_train.py` checks the mechanism on synthetic data in CI |
| AC6 | SPC: both charts computed on all lots; report how many lots each flags as out of control, and for flagged lots the distribution of labeled defect patterns. Control limits match a hand-computed example. | `tests/test_spc.py`; `results/spc.json` |
| AC7 | README numbers come from the committed results JSON through a script, not typed by hand; a test fails when the README block is stale. | `tests/test_report.py` (added with the first results) |
| AC8 | At most 10 example images (one per class), generated by a script; README credits WM-811K and states they are outside the MIT license. | file count check in CI |
| AC9 | CI green on every push: tracked-files guard (no `.pkl`, `.npz`, weights), ruff, em dash check, pytest, commit-message hygiene. | GitHub Actions |

## 5. From pattern to process step (AE view)

The mapping from a spatial pattern to a process step is a hypothesis to
check against tool history and failure analysis, not a diagnosis. Sources
disagree (for example on whether Edge-Ring points to etch or to anneal), so
the README lists candidates with their source and does not pick one.

| Pattern | Candidate steps | Source |
|---|---|---|
| Center | CMP pressure or slurry flow, center-fed liquid or gas flow | Mixwafer paper, ASP-DAC 2023 (CUHK); globalsino compiled table |
| Donut | radial process steps (coat, CMP); often confused with Center | US5787190A; telecasterer notes |
| Edge-Ring | edge effects in etch or deposition; anneal temperature control | globalsino; secondary sources disagree |
| Edge-Loc | local contamination near the edge | ASP-DAC 2023 |
| Scratch | wafer handling, CMP | secondary sources |
| Random | particles, contamination | secondary sources |
| Near-full | gross excursion (tool or recipe failure) | secondary sources |

Confidence: medium for Center and Edge-Loc (peer-reviewed source), low for
the rest (secondary or vendor sources). To be replaced by textbook or
vendor application-note sources before the README states them.

## 6. Out of scope (v0.1)

Mixed-type patterns (MixedWM38), pretrained backbones, unlabeled-data
methods, a web demo. Each is a later version if v0.1 is met.

## 7. Resources

Disk on the development Mac had 7 GiB free on 2026-11-26. The zip, the
pickle and the `.npz` together need about 5 GiB; delete the zip after
`make prepare`. Data lives in `data/` inside this repo, which is outside
iCloud (`~/src/`) and gitignored.
