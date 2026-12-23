# EDA summary

Images: 28800. Images without damage: 11365 (39.5%).

## Boxes per class

| Class | Train | Val | Test | Median area (% of image) | Small boxes (< 1% of image) |
|---|---|---|---|---|---|
| longitudinal_crack | 13480 | 3021 | 3085 | 1.09 | 48% |
| transverse_crack | 5752 | 1295 | 1387 | 0.98 | 51% |
| alligator_crack | 5979 | 1081 | 1130 | 8.37 | 6% |
| pothole | 3748 | 657 | 778 | 0.52 | 68% |

## Images per country

| Country | With damage | Without damage |
|---|---|---|
| China_MotorBike | 1516 | 40 |
| Czech | 862 | 1423 |
| India | 2609 | 3579 |
| Japan | 6314 | 2092 |
| Norway | 2312 | 4231 |
| United_States | 3822 | 0 |

## Image size (px)

Width: median 640, min 256, max 640. Height: median 600, min 256, max 640.

Check `samples.png` before using it in a report: street photos can show people or number plates.
