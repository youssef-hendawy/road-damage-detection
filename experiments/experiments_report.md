# Extra experiments

## Leakage check

418 groups of 100 file numbers; 0 appear in more than one split.

| Split | Images | Near a training image by number | Similar picture in train | Left in the strict set |
|---|---|---|---|---|
| val | 4352 | 1220 | 9 | 3125 |
| test | 4371 | 1234 | 2 | 3136 |

Near = 20 file numbers or fewer. Similar = 12 or fewer of 256 hash bits differ. The hash finds likely copies, so check similar_pictures.csv by eye.

## Final model: full test set and strict test set

| Test set | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Full | 0.546 | 0.473 | 0.507 | 0.476 | 0.233 |
| Strict | 0.546 | 0.448 | 0.492 | 0.465 | 0.230 |

## Confidence threshold (validation set)

| Confidence | Precision | Recall | F1 |
|---|---|---|---|
| 0.10 | 0.335 | 0.583 | 0.425 |
| 0.15 | 0.43 | 0.523 | 0.471 |
| 0.20 | 0.515 | 0.471 | 0.489 |
| 0.25 | 0.593 | 0.429 | 0.494 |
| 0.30 | 0.66 | 0.384 | 0.481 |
| 0.40 | 0.762 | 0.299 | 0.422 |
| 0.50 | 0.842 | 0.213 | 0.331 |

## Baseline rerun (3 epochs, test set)

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Baseline | 0.388 | 0.324 | 0.353 | 0.298 | 0.127 |

## Tuning (5 epochs on 25% of the training images, validation set)

| Trial | Learning rate | Batch | Image size | Precision | Recall | mAP50 | Minutes |
|---|---|---|---|---|---|---|---|
| reference | 0.01 | 16 | 640 | 0.278 | 0.156 | 0.134 | 9.1 |
| lr_0.002 | 0.002 | 16 | 640 | 0.311 | 0.213 | 0.177 | 8.4 |
| lr_0.02 | 0.02 | 16 | 640 | 0.199 | 0.122 | 0.076 | 9.1 |
| batch_8 | 0.01 | 8 | 640 | 0.257 | 0.168 | 0.128 | 22.2 |
| imgsz_512 | 0.01 | 16 | 512 | 0.262 | 0.181 | 0.142 | 15.6 |

Best trial by mAP50: **lr_0.002**.

Each setting was changed alone, with one seed and short training, so small differences are not reliable. The final model (v1) was trained before this search and was not changed by it.
