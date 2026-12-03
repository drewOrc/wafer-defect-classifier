# Model selection on a development split

Test has been scored for several variants already. From here on it is
sealed: every choice of model, loss, augmentation or setting is made on a
development split built from Training alone, and only the final winner is
scored on Test, once.

## Development split

`make dev` (`src/wm811k/dev.py`), for each of seeds 42, 43, 44:

1. Take the labeled Training wafers only. Test wafers are never loaded
   into the split, the model or the scores.
2. Join lots and die-count proxies into groups: a lot and every proxy it
   holds belong together, so no lot and no proxy is ever split. Training
   has 395 such groups.
3. Split the groups into five folds (`StratifiedGroupKFold`, fixed
   shuffle). Seeds 42, 43 and 44 score on folds 1, 2 and 3; each fold's
   products are absent from that run's training data. The fold is used
   for scoring only.
4. From the remaining lots, hold out 10% (whole lots) as the inner
   validation set, used only to pick the best epoch.
5. Train on the rest.

Product-proxy coverage is counted from step 5's training wafers only. By
construction every 'none' wafer in a fold is on a product its training
data never saw, which is where Test's false alarms are.

Why not plain lots: a first version held out 20% of lots. Training's
'none' wafers sit on a few heavily covered products, so that fold had
almost no 'none' wafer on a poorly covered product, and the baseline's
false-alarm rate there was 0.000. A constraint against a zero baseline
cannot tell candidates apart. The split was changed after scoring only
the baseline, before any candidate.

## Scores, mean ± std over the three seeds

- 8-defect macro-F1 on the development fold.
- 'none' false-alarm rate at a matched operating point: one threshold on
  P('none') that flags 80% of the fold's defect wafers as some defect.
- The same false-alarm rate by product-proxy coverage group.
- Recall of Center, Loc, Edge-Loc and Scratch, and their mean.

## Selection rule

Written before any candidate was scored on this split; the tolerance was
set together with the change of split.

1. A candidate is eligible only if its mean matched false-alarm rate is
   at most the baseline's plus 0.02 (fail dies plus radius, plain loss;
   2 percentage points allow for fold-to-fold noise).
2. Among eligible candidates, the highest mean 8-defect macro-F1 wins.
3. Candidates within 0.005 of the best macro-F1 count as tied; among
   them, the highest mean recall over Center, Loc, Edge-Loc and Scratch
   wins.

The rule exists so that a higher F1 that comes only from flagging fewer
wafers (fewer false alarms, more defects called 'none') does not count as
progress.

## Order of comparisons

Each step starts from the previous step's winner:

1. Fail dies plus radius, plain loss (baseline).
2. Plus geometric augmentation: 90-degree rotations and flips.
3. Plus focal loss or a class-balanced loss.
4. A small residual CNN.

## Results

<!-- BEGIN RESULTS -->
Development fold, mean ± std over seeds; 'none' flagged at 80% defect detection, overall and by the product-proxy coverage counted from each fold's training wafers.

| Candidate | Macro-F1 (8 defects) | 'none' flagged | Flagged, product not in Training | Flagged, in Training as defect wafers only | Flagged, in Training with 1 to 999 'none' wafers | Flagged, in Training with 1,000 or more 'none' wafers | Recall, Center / Loc / Edge-Loc / Scratch (mean) | Scratch recall |
|---|---|---|---|---|---|---|---|---|
| baseline (selected) | 0.703 ± 0.027 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | 0.000 ± 0.001 | 0.000 ± 0.000 | 0.497 ± 0.052 | 0.010 ± 0.017 |
<!-- END RESULTS -->
