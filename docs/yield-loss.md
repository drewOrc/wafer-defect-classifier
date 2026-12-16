# Yield loss by pattern

Which pattern should be worked on first? Counting wafers answers how often a
pattern appears, not how many dies it takes. `make yield-loss` ranks the
labeled patterns by dies.

## Definitions

- **Observed fail dies**: every fail die on the wafers with that label.
- **Net excess fail dies**: fail dies above what 'none' wafers of the same
  product would have. The baseline is the die-weighted fail rate of the
  'none' wafers with the same die count (the product proxy used in
  [shift-analysis.md](shift-analysis.md)), from the same split, and needs at
  least 30 of them. Wafers without a baseline are left out of the excess
  instead of being given an average one; the last column shows how many
  have one.
  For wafer i of product proxy p: excess_i = fail_i - rate_p x dies_i, where
  rate_p = (fail dies on 'none' wafers of p) / (dies on those wafers). A
  pattern's net excess is the sum over its wafers. Negative values are kept,
  not set to zero: clipping would count ordinary variation as loss. The
  ranking is the same either way.
- **Die-weighted fail rate**: fail dies over all dies, so large-die-count
  products are not compared with small ones by raw count.

The intervals redraw whole lots, not single wafers, because wafers of one lot
tend to fail alike. A lot drawn twice counts twice, and the minimum of 30 is
checked again in every resample. Counting each distinct wafer once towards
that minimum moves no interval bound by more than 0.1 points (a separate
check, not part of `make yield-loss`).

This is a description of the dataset's labels, made after the final model was
frozen and scored. It uses Test labels, uses no model output, and feeds
nothing back into model selection.

## Result

<!-- BEGIN RESULTS -->
118,595 labeled Test wafers; patterns are the dataset's labels, not model predictions. Shares of wafers and fail dies are of all defect-labeled wafers; shares of net excess are of those with a baseline.

| Pattern | Wafers | Share of wafers | Fail dies per wafer | Die-weighted fail rate | Share of fail dies | Share of net excess (95% interval) | Wafers with a baseline |
|---|---|---|---|---|---|---|---|
| Edge-Loc | 2,772 | 35.1% | 141 | 14.7% | 31.1% | 31.1% (28.0% to 34.6%) | 100% |
| Loc | 1,973 | 25.0% | 133 | 14.9% | 20.8% | 19.4% (17.3% to 21.6%) | 99% |
| Random | 257 | 3.3% | 397 | 43.5% | 8.1% | 16.6% (12.9% to 21.1%) | 100% |
| Near-full | 95 | 1.2% | 714 | 87.4% | 5.4% | 12.5% (10.0% to 15.0%) | 98% |
| Edge-Ring | 1,126 | 14.3% | 207 | 19.5% | 18.5% | 8.4% (6.4% to 10.6%) | 78% |
| Center | 832 | 10.5% | 119 | 12.7% | 7.9% | 4.7% (3.9% to 5.7%) | 100% |
| Donut | 146 | 1.8% | 243 | 25.2% | 2.8% | 4.3% (3.3% to 5.4%) | 97% |
| Scratch | 693 | 8.8% | 100 | 10.1% | 5.5% | 3.0% (2.6% to 3.5%) | 100% |

Intervals: 500 bootstrap resamples of the 4,953 Test lots, seed 42, baselines recomputed each time. Edge-Loc ranks first in 100.0% of them.

Edge-Ring has the most wafers without a baseline, which the intervals do not reflect. Giving every such wafer the overall 'none' fail rate moves it from 8.4% (rank 5) to 14.5% (rank 4); Edge-Loc is still first.

Wafers labeled 'none' hold 88% of the fail dies on labeled Test wafers, at a fail rate of 8.4%.

In Training only 8% of defect wafers have a baseline, so excess is not ranked there.
<!-- END RESULTS -->

![Pareto of observed and excess fail dies](../results/figures/yield_loss_pareto.png)

![How often against how bad](../results/figures/yield_loss_severity.png)

![Wafer yield by pattern](../results/figures/yield_by_pattern.png)

## Reading

- Edge-Loc comes first on both counts, because it is common: its loss per
  wafer is among the lower ones. Loc is second for the same reason.
- Random and Near-full are rare but severe. Together they are under 5% of
  the defect wafers and more than a quarter of the excess.
- The ranks below Edge-Loc are not all settled: the intervals of Loc and
  Random, Random and Near-full, Near-full and Edge-Ring, and Center and Donut
  overlap.
- Edge-Ring drops from third on observed fail dies to fourth or fifth on net
  excess. Which one depends on the fifth of its wafers that have no
  baseline, so its 8% is better read as a low estimate than as its place.
- Suggested order of attention on this data: Edge-Loc and Loc as the steady
  loss, Random and Near-full as rare events to catch early.

## What this cannot say

- Excess is an estimate against similar wafers, not loss caused by the
  pattern. Die count is a stand-in for the product, and different products
  can share it.
- 'none' means no labeled pattern, not a good wafer. Most fail dies are on
  'none' wafers, so this ranking covers only the smaller, patterned part of
  the loss.
- How wafers were picked for labeling shapes the mix. The ranking describes
  the labeled Test wafers, not a fab's production.
- Dies are counted equally; the dataset has no die value or cost.
