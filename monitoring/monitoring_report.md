# Monitoring report

Source: `deploy\logs\predictions.csv`. Total predictions: 69.

## Per source

| Source | Images | Median latency (ms) | Mean top conf | No detections | Detections/image | Flagged for review | Median width (px) |
|---|---|---|---|---|---|---|---|
| untagged | 29 | 53.2 | 0.40 | 48% | 0.72 | 38% | 600 |
| test | 40 | 35.0 | 0.60 | 60% | 0.85 | 12% | 640 |

## Class mix (share of detections)

| Source | longitudinal_crack | transverse_crack | alligator_crack | pothole |
|---|---|---|---|---|
| untagged | 67% | 24% | 10% | 0% |
| test | 56% | 18% | 6% | 21% |

## Drift alerts (reference = `test`)

- [untagged] mean top confidence 0.40 vs 0.60 in reference (drop > 0.1).
- [untagged] share of pothole: 0% vs 21% in reference.

## Review queue

16 images are waiting in `deploy\review_queue` for a person to label them.

## Limits

- Alert rules are starting values chosen by us ({'conf_drop': 0.1, 'no_detection_gap': 0.2, 'class_share_gap': 0.15, 'size_ratio': 2.0}); they are not validated.
- Groups with fewer than 20 images are not compared.
- The log has no ground truth, so it shows how the model behaves, not how accurate it is.
