# SPC: what this analysis can and cannot say

## Lot number is not time

WM-811K records no timestamps. Lots are plotted in lot-number order, and
nothing shows that lot numbers follow production order. A control chart
is meant to be read in time order (runs, trends, shifts), so none of those
readings apply here. What remains is a cross-sectional view: which lots
have fail rates far from the rest.

## Why two charts

A p-chart assumes each die fails independently with the same probability,
so its limits shrink with the square root of n. A lot has thousands of
dies, which makes the limits very tight; real lots differ from each other
by more than binomial noise (tools, chambers, wafer position), so a plain
p-chart tends to flag a large share of lots.

The Laney p' chart measures that extra lot-to-lot variation from the data
(sigma_z) and widens the limits by it. Its assumptions:

- the extra variation is roughly the same for every lot;
- consecutive lots in plotting order are comparable, because sigma_z comes
  from moving ranges. With lot-number order that is an assumption, not a
  known fact.

## What the analysis can answer

- How many lots each chart flags, and how much the choice of chart
  changes that number.
- Which labeled defect patterns appear on the wafers of flagged lots.

## What it cannot answer

- When a process shifted, or whether it is in control now.
- Which tool or step caused a flagged lot; that needs tool history and
  failure analysis, which the dataset does not contain.
- Anything about unlabeled patterns: most wafers have no label, and the
  pattern mix covers labeled wafers only.
