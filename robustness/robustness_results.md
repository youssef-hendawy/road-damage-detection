# Robustness test

500 random test images (seed 42), the same images in every row. Labels are unchanged, except for the mirror image where they are mirrored too.

| Variant | Precision | Recall | mAP50 | mAP50-95 | mAP50 change |
|---|---|---|---|---|---|
| original | 0.563 | 0.488 | 0.487 | 0.235 | +0.000 |
| dark (brightness x0.5) | 0.543 | 0.467 | 0.470 | 0.227 | -0.017 |
| bright (brightness x1.6) | 0.542 | 0.416 | 0.419 | 0.198 | -0.068 |
| low contrast (x0.5) | 0.530 | 0.436 | 0.435 | 0.211 | -0.053 |
| blur (radius 1) | 0.522 | 0.430 | 0.422 | 0.196 | -0.066 |
| blur (radius 3) | 0.055 | 0.170 | 0.035 | 0.015 | -0.453 |
| noise (sigma 8) | 0.504 | 0.394 | 0.391 | 0.190 | -0.097 |
| noise (sigma 20) | 0.341 | 0.274 | 0.232 | 0.111 | -0.255 |
| half resolution | 0.471 | 0.388 | 0.376 | 0.169 | -0.111 |
| JPEG quality 75 | 0.560 | 0.485 | 0.486 | 0.235 | -0.001 |
| JPEG quality 40 | 0.498 | 0.397 | 0.415 | 0.196 | -0.072 |
| JPEG quality 15 | 0.396 | 0.230 | 0.219 | 0.100 | -0.268 |
| mirror image | 0.557 | 0.470 | 0.484 | 0.241 | -0.003 |

This is a synthetic test: it changes real photos on a computer, it does not replace photos taken in real dark, rain or glare, and it does not test camera angles other than the mirror image.
