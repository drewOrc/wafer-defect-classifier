# Validation-to-test drop

The plain-loss CNN scores 0.719 macro-F1 on validation and 0.406 on test.
This page collects the checks on why. "Product" here always means a
die-count product proxy: wafers with the same number of dies are treated as
one product. WM-811K has no real product identifier. How each number is computed:
[methodology.md](methodology.md#validation-to-test-drop).

## Coverage plot

![Test false-alarm rate per die-count proxy against its 'none' count in Training](../results/figures/none_coverage_vs_false_alarm.png)

Plain-loss CNN, flag rate averaged over seeds 42, 43, 44; 74 proxies with at
least 30 test 'none' wafers, holding 109,999 of the 110,701. The four
proxies with 1,000 or more Training 'none' wafers all sit near zero.
Proxies with no Training 'none' wafer spread from 0 to 0.9 (median 0.24),
so missing coverage does not by itself predict false alarms; the plot
shows a ceiling set by coverage more than a steady trend.

## Results

<!-- BEGIN RESULTS -->
Checks on the validation-to-test drop (WaferCNN, plain loss):

| Scored on | Macro-F1 (9) |
|---|---|
| Validation | 0.719 ± 0.035 |
| Test | 0.406 ± 0.023 |
| Test, rescored as if it had Training's class mix | 0.411 ± 0.041 |

Error rates by group ('none' flagged: share of true 'none' wafers predicted as a defect; defects right: share of defect wafers given the right class). Product is approximated by dies per wafer.

| Wafers | Count | 'none' flagged | Defects right |
|---|---|---|---|
| Validation, lots labeled in part | 3,813 | 0.014 ± 0.012 | 0.751 ± 0.036 |
| Validation, lots labeled in full | 1,620 | 0.014 ± 0.009 | 0.972 ± 0.006 |
| Test, all | 118,595 | 0.199 ± 0.032 | 0.415 ± 0.061 |
| Test, product not in Training | 28,541 | 0.142 ± 0.057 | 0.372 ± 0.076 |
| Test, in Training as defect wafers only | 43,037 | 0.270 ± 0.080 | 0.446 ± 0.037 |
| Test, in Training with 1 to 999 'none' wafers | 29,450 | 0.268 ± 0.031 | 0.456 ± 0.127 |
| Test, in Training with 1,000 or more 'none' wafers | 17,567 | 0.004 ± 0.003 | 0.306 ± 0.022 |

Training's 'none' wafers come from 132 products, but 66% of them from just 4; 70% of Training's defect wafers belong to products with no 'none' wafer in Training.

How the lots were labeled:

| | Training lots | Test lots |
|---|---|---|
| Lots | 5,809 | 4,953 |
| Median share of a lot's wafers labeled | 23% | 100% |
| Lots with every wafer labeled | 15% | 77% |
| Lots with no 'none' label | 71.5% | 0.3% |

Pattern strength (median score; higher means a clearer pattern):

| Pattern | Score | Training | Test | Test, found by CNN | Test, missed |
|---|---|---|---|---|---|
| Center | center (r < 0.3) minus outer (0.3 to 0.9) fail rate | 0.415 | 0.144 | 0.333 ± 0.104 | 0.141 ± 0.000 |
| Edge-Ring | edge (r >= 0.8) minus inner (r < 0.6) fail rate | 0.262 | 0.232 | 0.294 ± 0.026 | 0.176 ± 0.018 |

Intervention on product coverage (WaferCNN, plain loss; 'none' flagged and defects right as above):

| Training data | Extra 'none' (mean) | Validation macro-F1 | Test macro-F1 | 'none' flagged | 'none' flagged, products seen only as defects | Defects right |
|---|---|---|---|---|---|---|
| Labeled wafers only | 0 | 0.719 ± 0.035 | 0.406 ± 0.023 | 0.199 ± 0.032 | 0.270 ± 0.080 | 0.415 ± 0.061 |
| + unlabeled wafers of Training lots as 'none' | 59,957 | 0.528 ± 0.041 | 0.306 ± 0.019 | 0.004 ± 0.004 | 0.006 ± 0.007 | 0.151 ± 0.031 |
| + the same number of Training 'none' drawn again (control) | 59,957 | 0.720 ± 0.019 | 0.361 ± 0.024 | 0.301 ± 0.343 | 0.411 ± 0.444 | 0.355 ± 0.175 |

Same comparison at a matched operating point: each run's threshold on P('none') is set so it flags 80% of test defect wafers as some defect; cells are the share of true 'none' wafers flagged.

| Training data | Test, all | Test, product not in Training | Test, in Training as defect wafers only | Test, in Training with 1 to 999 'none' wafers | Test, in Training with 1,000 or more 'none' wafers |
|---|---|---|---|---|---|
| Labeled wafers only | 0.310 ± 0.046 | 0.218 ± 0.074 | 0.413 ± 0.092 | 0.433 ± 0.067 | 0.006 ± 0.005 |
| + unlabeled wafers of Training lots as 'none' | 0.204 ± 0.020 | 0.121 ± 0.044 | 0.312 ± 0.055 | 0.190 ± 0.051 | 0.106 ± 0.035 |
| + the same number of Training 'none' drawn again (control) | 0.417 ± 0.114 | 0.302 ± 0.255 | 0.579 ± 0.122 | 0.544 ± 0.100 | 0.006 ± 0.004 |

Input ablation (WaferCNN, plain loss, labeled data only; model selection on validation; 'none' flagged as above; matched: at 80% defect detection):

| Input | Validation macro-F1 | Test macro-F1 | 'none' flagged | 'none' flagged, products seen only as defects | 'none' flagged, matched | Center recall | Scratch recall |
|---|---|---|---|---|---|---|---|
| Raw 0/1/2 map | 0.719 ± 0.035 | 0.406 ± 0.023 | 0.199 ± 0.032 | 0.270 ± 0.080 | 0.310 ± 0.046 | 0.033 ± 0.003 | 0.000 ± 0.000 |
| Fail dies only, cropped to the wafer | 0.681 ± 0.033 | 0.398 ± 0.016 | 0.016 ± 0.025 | 0.020 ± 0.031 | 0.259 ± 0.141 | 0.076 ± 0.048 | 0.000 ± 0.000 |
| Fail dies plus a fixed radius channel | 0.731 ± 0.032 | 0.496 ± 0.036 | 0.009 ± 0.009 | 0.013 ± 0.014 | 0.227 ± 0.053 | 0.234 ± 0.167 | 0.000 ± 0.001 |
<!-- END RESULTS -->

## Reading

What the checks show:

- Class mix explains little: rescoring test with Training's class mix
  barely moves macro-F1.
- False alarms follow the product. Test 'none' wafers almost never get
  flagged when their product has many 'none' wafers in Training, and are
  flagged at a high rate otherwise. In every seed, products Training saw
  only as defect wafers are flagged more often than products it never
  saw. Training's 'none' wafers come mostly from
  a handful of products, and most of its defect wafers come from products
  with no 'none' wafer at all, so the proxy carries label information the
  CNN may be using. On the well-covered products it
  leans the other way and misses more real defects.
- That imbalance comes from how the splits were labeled: most Training
  lots have only some wafers labeled, most Test lots have every wafer
  labeled.
- Missed defects are weak patterns. Test wafers labeled Center have a much
  weaker center signature than Training's Center wafers, and the CNN finds
  the strong ones and misses the weak ones; Edge-Ring shows the same
  direction, less strongly.

The two intervention tables test the product explanation by retraining:

- At each run's default threshold, adding the unlabeled wafers of Training
  lots as 'none' removes almost all false alarms and most correct defect
  calls, on every product group alike. Read alone, that is a shift toward
  predicting 'none'.
- At a matched operating point (80% of defect wafers flagged), the same arm
  still flags fewer 'none' wafers than labeled-only training, 0.20 against
  0.31, lower in each of the three seeds. So it also ranks wafers better,
  not only moves the threshold.
- The gap between product groups narrows: products with 1 to 999 Training
  'none' wafers fall from 0.43 to 0.19, the well-covered products rise from
  0.01 to 0.11. That is the direction the product explanation predicts.
  But products Training saw only as defects fall by about 0.10, no more
  than products it never saw, so the gain is not specific to the products
  that lacked 'none' examples.
- The control (the same number of existing 'none' wafers drawn again)
  ranks worse than labeled-only training at the matched point and varies
  widely between seeds; repeating the same wafers this many times is a weak
  control.
- Validation drops in the unlabeled arm, so some of those wafers likely
  carry a pattern; the result mixes more product coverage with label
  noise.

The evidence fits product coverage playing a part in the false alarms, but
does not isolate it
([#3](https://github.com/drewOrc/wafer-defect-classifier/issues/3)).

The input ablation removes the wafer outline from what the CNN sees
([#8](https://github.com/drewOrc/wafer-defect-classifier/issues/8)). The
input is chosen on validation only, where fail dies plus a radius channel
scores highest; test was scored once per input:

- Test macro-F1 rises from 0.406 to 0.496, higher in every seed (0.467,
  0.536, 0.484 against 0.412, 0.381, 0.426). Center recall rises from 0.03
  to 0.23 but varies widely by seed; Scratch is still not found.
- At the matched operating point, false alarms fall from 0.31 to 0.23, lower
  in every seed. The extra penalty on products Training saw only as defects
  disappears: 0.25 there against 0.25 on products Training never saw (0.41
  against 0.22 with the raw map). That is what removing a product shortcut
  should do.
- The four well-covered proxies still sit near 0.01 while the others sit
  near 0.25 to 0.30, so the shortcut is not the whole story. The cropped
  map still shows die size through the blockiness of fail dies, so some
  product information remains in the input.
- Fail dies alone, without the radius channel, scores lower on validation
  and does not improve test macro-F1: the CNN needs to know where on the
  wafer a fail die sits, which the outline used to tell it.
- With the outline gone, the errors change kind. Per class, precision rises
  more than recall: Edge-Loc and Loc recall fall (0.60 to 0.40, 0.36 to
  0.22) and Near-full falls from 0.87 to 0.69 F1, while Center recall
  rises from 0.03 to 0.23. In the pooled confusion matrix
  (`results/figures/confusion_cnn_none_input_fail_radius_pooled.png`) most
  remaining errors are defects called 'none': 67% of Center, 64% of Loc,
  53% of Edge-Loc, 85% of Scratch. Donut is confused with Loc (41%).
