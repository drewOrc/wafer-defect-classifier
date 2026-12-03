# Model selection on a development split

Test has been scored for several variants already. From here on it is
sealed: every choice of model, loss, augmentation or setting is made on a
development split built from Training alone, and only the final winner is
scored on Test, once.

## Development split

`make dev` (`src/wm811k/dev.py`), for each of seeds 42, 43, 44:

1. Take the labeled Training wafers only. Test wafers are never loaded
   into the split, the model or the scores.
2. Hold out 20% of Training as the development fold, as whole lots
   (`StratifiedGroupKFold`, seeded). It is used for scoring only.
3. From the remaining lots, hold out 10% (whole lots again) as the inner
   validation set, used only to pick the best epoch.
4. Train on the rest.

Product-proxy coverage (how many 'none' wafers each die-count proxy has) is
counted from step 4's training wafers only, never from the development
fold.

## Scores, mean ± std over the three seeds

- 8-defect macro-F1 on the development fold.
- 'none' false-alarm rate at a matched operating point: one threshold on
  P('none') that flags 80% of the fold's defect wafers as some defect.
- The same false-alarm rate by product-proxy coverage group.
- Recall of Center, Loc, Edge-Loc and Scratch, and their mean.

## Selection rule

Written before any candidate was scored on this split.

1. A candidate is eligible only if its mean matched false-alarm rate is
   not higher than the baseline's (fail dies plus radius, plain loss).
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
<!-- END RESULTS -->
