# Error analysis (test subset)

1000 random test images (seed 42), confidence 0.25, IoU 0.5.

- True positives: 679
- False positives: 343
- Missed defects (false negatives): 898
- Wrong-class predictions (among the false positives): 25
- Images with at least one missed defect: 409
- Images without damage that got a false alarm: 21

## Missed defects by class

| Class | Defects | Missed | Missed share |
|---|---|---|---|
| longitudinal_crack | 777 | 434 | 56% |
| transverse_crack | 306 | 177 | 58% |
| alligator_crack | 280 | 140 | 50% |
| pothole | 214 | 147 | 69% |

## Missed defects by size

| Box size | Defects | Missed | Missed share |
|---|---|---|---|
| small (< 1% of image) | 726 | 514 | 71% |
| medium (1-5%) | 558 | 290 | 52% |
| large (> 5%) | 293 | 94 | 32% |

Sheets: false_negatives.png (most missed defects), false_positives.png (most confident false alarms on undamaged images), wrong_class.png.
Check the sheets before using them in a report: street photos can show people or plates.
