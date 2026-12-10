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
5. Longer training (30 epochs) with a cosine learning-rate schedule.

## Results

<!-- BEGIN RESULTS -->
Development fold, mean ± std over seeds; 'none' flagged at 80% defect detection, overall and by the product-proxy coverage counted from each fold's training wafers.

| Candidate | Macro-F1 (8 defects) | 'none' flagged | Flagged, product not in Training | Flagged, in Training as defect wafers only | Flagged, in Training with 1 to 999 'none' wafers | Flagged, in Training with 1,000 or more 'none' wafers | Recall, Center / Loc / Edge-Loc / Scratch (mean) | Scratch recall |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.546 ± 0.050 | 0.002 ± 0.001 | 0.002 ± 0.001 | n/a | n/a | n/a | 0.468 ± 0.062 | 0.003 ± 0.006 |
| augment | 0.578 ± 0.076 | 0.006 ± 0.007 | 0.006 ± 0.007 | n/a | n/a | n/a | 0.450 ± 0.051 | 0.017 ± 0.021 |
| augment_focal | 0.603 ± 0.042 | 0.002 ± 0.001 | 0.002 ± 0.001 | n/a | n/a | n/a | 0.478 ± 0.038 | 0.013 ± 0.015 |
| augment_inv_sqrt | 0.665 ± 0.051 | 0.020 ± 0.030 | 0.020 ± 0.030 | n/a | n/a | n/a | 0.526 ± 0.038 | 0.267 ± 0.074 |
| augment_inv_sqrt_residual | 0.787 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | n/a | 0.768 ± 0.009 | 0.613 ± 0.111 |
| augment_inv_sqrt_residual_long (selected) | 0.879 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | n/a | 0.888 ± 0.025 | 0.823 ± 0.117 |
| classical_svm | 0.754 ± 0.033 | 0.003 ± 0.004 | 0.003 ± 0.004 | n/a | n/a | n/a | 0.786 ± 0.039 | 0.690 ± 0.181 |
| classical_rf | 0.819 ± 0.056 | 0.001 ± 0.001 | 0.001 ± 0.001 | n/a | n/a | n/a | 0.687 ± 0.079 | 0.460 ± 0.233 |
<!-- END RESULTS -->

What the baseline shows on this split:

- Scratch recall is 0.00, 0.00 and 0.01 on three folds of 100 Scratch
  wafers each, so missing Scratch is not caused by a different test set.
- Even on products the run never trained on, the baseline flags only 0.2%
  of 'none' wafers at 80% defect detection. On Test, 'none' wafers of
  products not in Training are flagged at 25%. Product novelty alone does
  not reproduce Test's false alarms; how Test's 'none' wafers were picked
  (every wafer of most Test lots is labeled) is the likelier difference
  ([#7](https://github.com/drewOrc/wafer-defect-classifier/issues/7)).
  This split can therefore catch a candidate that adds false alarms, but
  cannot show whether one reduces Test's.

Step 2, rotation and flip augmentation (each training wafer turned by a
random multiple of 90 degrees and mirrored half the time):

- Eligible: false alarms 0.6% against the 2.2% limit.
- Selected: 8-defect macro-F1 0.578 against 0.546, but the gain is smaller
  than the fold-to-fold spread and holds on two of three folds (+0.06,
  -0.02, +0.06). Per class it is broad: F1 rises for Center, Donut,
  Edge-Loc, Edge-Ring and Loc; it falls for Near-full (9 to 18 wafers per
  fold) and Random.
- Mean recall over the four focus classes falls slightly (0.450 against
  0.468): Loc is found less often but more precisely, Center more often.
- Scratch stays near zero (0.017).
- The best epoch is the last or second to last on every fold, so ten
  epochs are probably too few with augmentation.

Step 3, loss on top of augmentation (focal loss with gamma 2, and cross
entropy weighted by the inverse square root of class frequency):

- Class-weighted loss is selected: 8-defect macro-F1 0.665 against 0.578
  for augmentation alone, higher on all three folds (0.72, 0.62, 0.65
  against 0.66, 0.51, 0.57). Scratch recall rises from 0.02 to 0.27, the
  first setting that finds Scratch at all; Loc and Edge-Ring F1 also rise.
- It passes the false-alarm limit narrowly: 2.0% against 2.18%, and one
  fold alone is at 5.4%. A rerun with other seeds could land on either
  side of the limit.
- Focal loss is eligible (0.2%) and better than augmentation alone (0.603)
  but below the class-weighted loss; Scratch stays near zero.

Step 4, a small residual CNN (four residual blocks, about 156k parameters
against 24k) with the step-3 training:

- Selected: 8-defect macro-F1 0.787 against 0.665, higher on all three
  folds (0.77, 0.78, 0.81), with a much smaller spread between folds.
- False alarms at 80% defect detection fall to 0.04% or less on every
  fold, well inside the limit.
- Scratch recall 0.61 (F1 0.70), from 0.27; Loc F1 0.74 from 0.55. Only
  Near-full falls (0.82 to 0.69, 9 to 18 wafers per fold).
- The best epoch is the last one on every fold, so ten epochs is likely
  still too few for this model.

Step 5, the step-4 model trained for 30 epochs instead of 10, with the
learning rate decayed along a cosine curve (only these two compared):

- Selected: 8-defect macro-F1 0.879 against 0.787, higher on all three
  folds (0.90, 0.88, 0.86 against 0.77, 0.78, 0.81).
- False alarms at 80% defect detection stay at 0.02% or less on every fold.
- Scratch recall 0.82 from 0.61; mean focus recall 0.89 from 0.77.
  Near-full is 0.71 to 0.86 F1 on folds of 9 to 10 wafers.
- The best epoch is now 26, 20 and 22, and inner-validation F1 is flat
  over the last epochs, so longer training is not expected to help further.
  This model is frozen as the final candidate for the single Test run.

Classical baseline (#12), outside the step order: 60 hand-crafted features
from the same fail-die input, then a classifier with library defaults and
balanced class weights, no tuning, trained on the same training wafers (the
inner validation wafers are unused).

- Features: fail density in 13 regions (four edge strips and the inner
  3 x 3 blocks of a 5 x 5 grid), the mean and standard deviation over 32
  angles of each Radon projection position resampled to 20 points, and
  seven values of the largest connected fail region (area, perimeter,
  centroid distance from the centre, major and minor axis, eccentricity,
  solidity). The groups follow public reimplementations of Wu, Jang and
  Chen (2015); the paper itself could not be opened, so its exact feature
  definitions were not checked.
- Neither classifier is selected: random forest 0.819 ± 0.056 and linear
  SVM 0.754 ± 0.033 against the CNN's 0.879 ± 0.018. Both pass the
  false-alarm limit.
- The CNN is ahead on every class except Near-full (random forest 0.93
  against 0.81, on 9 to 18 wafers per fold). The gap is widest on Scratch
  (0.60 and 0.48 against 0.82) and Loc (0.73 and 0.69 against 0.85).
- On Scratch the two fail differently: the SVM finds 69% but only 37% of
  its Scratch calls are right; the random forest is right 95% of the time
  but finds 46%.
- Hand-crafted features are not steadier than the CNN on Center, Edge-Ring
  or Scratch, so on this split the CNN's remaining errors are not a
  representation weakness that these features fix.

## Test, once

`make final-test` trained the frozen model on Training minus the inner
validation lots and scored Test once per seed (results/final/):

- 8-defect macro-F1 0.668 ± 0.002 (development split 0.879 ± 0.018;
  the earlier Test pick 0.436 ± 0.040).
- 'none' flagged at 80% defect detection 0.027 ± 0.001, against 0.227 ±
  0.053 for the earlier Test pick. The development split predicted 0.02%
  or less, so the gap to Test is smaller but not closed.
- Highest false-alarm group: products seen in Training only as defect
  wafers, 0.045. Products with 1,000 or more 'none' wafers: 0.005.
- Focus recall 0.62 (Center 0.66, Loc 0.57, Edge-Loc 0.68, Scratch 0.57).

No further model changes are scored on Test.

## Where Center and Loc go, development split

Confusion summed over the three folds (results/dev/, frozen model; Test
confusion is not used for this):

| True class | Wafers | Recall | Largest misses |
|---|---|---|---|
| Center | 2,981 | 0.976 | none 1.1%, Loc 0.7%, Random 0.4% |
| Loc | 972 | 0.864 | Edge-Loc 6.1%, none 3.1%, Center 3.0% |

On this split Loc is mostly confused with other defects (about 10%), not
with 'none' (3%), and Center is nearly solved. Test recall is 0.66 for
Center and 0.57 for Loc, so the development split does not reproduce
the Test misses. A change chosen to fix these development errors would
be selected on errors that are not the ones that cost Test, so none was
run. A split that holds out whole products, or a new batch of labeled
lots, is needed before Center and Loc work can be selected honestly.

## Drift check: latest Training lots held out

Test's lots all number 40,328 or more, at the late end of Training's
range, while the development split above already holds out products. As
a check for drift over lot order, `make late` trains the frozen model on
Training lots before 40,328 and scores every Training lot from 40,328 on
(26,156 wafers, 98% 'none'; results/late/). Not a selection split.

| | Center recall | Loc recall | 8-defect macro-F1 |
|---|---|---|---|
| Development split | 0.976 | 0.864 | 0.879 |
| Latest Training lots | 0.953 (129 wafers) | 0.799 (438) | 0.721 |
| Test | 0.66 | 0.57 | 0.668 |

Center recall barely moves and Loc drops about 6 points, so lot order
inside Training does not reproduce the Test misses. Macro-F1 falls mostly
because the held-out lots have few wafers of each defect against many
'none'. Taking 70% of the 'none' training wafers away should, if
anything, raise defect recall, so it does not hide a drop. The Test gap
looks specific to the Test partition (labeling or acquisition), which
this data cannot test; a new batch of labeled lots remains the way to
check it.
