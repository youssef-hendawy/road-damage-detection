# Monitoring report

Source: `deploy/logs/predictions.csv`. Total predictions: 83.

## Per source

| Source | Images | Median latency (ms) | Mean top conf | No detections | Detections/image | Flagged for review | Median width (px) |
|---|---|---|---|---|---|---|---|
| untagged | 37 | 53.2 | 0.39 | 43% | 0.95 | 46% | 600 |
| test | 40 | 35.0 | 0.60 | 60% | 0.85 | 12% | 640 |
| alex | 3 | 66.0 | - | 100% | 0.00 | 0% | 900 |
| alex_low | 3 | 62.2 | 0.13 | 33% | 0.67 | 67% | 900 |

## Class mix (share of detections)

| Source | longitudinal_crack | transverse_crack | alligator_crack | pothole |
|---|---|---|---|---|
| untagged | 74% | 14% | 11% | 0% |
| test | 56% | 18% | 6% | 21% |
| alex | 0% | 0% | 0% | 0% |
| alex_low | 50% | 0% | 0% | 50% |

## Drift alerts (reference = `test`)

- [untagged] mean top confidence 0.39 vs 0.60 in reference (drop > 0.1).
- [untagged] share of longitudinal_crack: 74% vs 56% in reference.
- [untagged] share of pothole: 0% vs 21% in reference.
- [alex] only 3 images (< 20): too few to judge drift.
- [alex_low] only 3 images (< 20): too few to judge drift.

## Review queue

24 images are waiting in `deploy/review_queue` for a person to label them.

## Limits

- Alert rules are starting values chosen by us ({'conf_drop': 0.1, 'no_detection_gap': 0.2, 'class_share_gap': 0.15, 'size_ratio': 2.0}); they are not validated.
- Groups with fewer than 20 images are not compared.
- The log has no ground truth, so it shows how the model behaves, not how accurate it is.
