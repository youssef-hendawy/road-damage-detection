"""EDA plots and a summary of the YOLO dataset.

Run from the 'final project' folder:   python deploy/eda.py
Output: eda/*.png and eda/eda_summary.md
"""
import argparse
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
SPLITS = ["train", "val", "test"]
SMALL = 0.01  # a box is "small" if it covers less than 1% of the image

p = argparse.ArgumentParser()
p.add_argument("--dataset", type=Path, default=Path("dataset"))
p.add_argument("--out", type=Path, default=Path("eda"))
args = p.parse_args()
if not (args.dataset / "labels").exists():
    raise SystemExit("Dataset not found. Run this from the 'final project' folder.")
args.out.mkdir(exist_ok=True)

class_counts = {s: Counter() for s in SPLITS}
areas = defaultdict(list)  # class id -> box areas as a fraction of the image
boxes_per_image = []
country_damaged, country_empty = Counter(), Counter()
widths, heights = [], []

for s in SPLITS:
    for lbl in sorted((args.dataset / "labels" / s).glob("*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        boxes_per_image.append(len(rows))
        country = lbl.stem.rsplit("_", 1)[0]
        (country_damaged if rows else country_empty)[country] += 1
        for r in rows:
            c = int(r[0])
            class_counts[s][c] += 1
            areas[c].append(float(r[3]) * float(r[4]))
        img = args.dataset / "images" / s / f"{lbl.stem}.jpg"
        if img.exists():
            with Image.open(img) as im:  # reads the header only
                widths.append(im.width)
                heights.append(im.height)

# 1. class counts per split
fig, ax = plt.subplots(figsize=(8, 4.5))
width = 0.27
for i, s in enumerate(SPLITS):
    ax.bar([k + i * width for k in range(4)], [class_counts[s][k] for k in range(4)], width, label=s)
ax.set_xticks([k + width for k in range(4)])
ax.set_xticklabels(NAMES, rotation=15)
ax.set_ylabel("Boxes")
ax.set_title("Boxes per class and split")
ax.legend()
fig.tight_layout()
fig.savefig(args.out / "class_counts.png", dpi=120)

# 2. box size and boxes per image
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
for c in range(4):
    if areas[c]:
        a.hist([v * 100 for v in areas[c]], bins=60, histtype="step", label=NAMES[c])
a.set_xscale("log")
a.set_xlabel("Box area (% of image, log scale)")
a.set_ylabel("Boxes")
a.set_title("Box size by class")
a.legend()
b.hist(boxes_per_image, bins=range(0, 16))
b.set_xlabel("Boxes in one image (0 = no damage)")
b.set_ylabel("Images")
b.set_title("Boxes per image")
fig.tight_layout()
fig.savefig(args.out / "box_size.png", dpi=120)

# 3. images per country
countries = sorted(set(country_damaged) | set(country_empty))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(countries, [country_damaged[c] for c in countries], label="with damage")
ax.bar(countries, [country_empty[c] for c in countries],
       bottom=[country_damaged[c] for c in countries], label="no damage")
ax.set_ylabel("Images")
ax.set_title("Images per country")
ax.tick_params(axis="x", rotation=20)
ax.legend()
fig.tight_layout()
fig.savefig(args.out / "countries.png", dpi=120)

# 4. image sizes
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.hist(widths, bins=40)
a.set_xlabel("Image width (px)")
b.hist(heights, bins=40)
b.set_xlabel("Image height (px)")
fig.suptitle("Image sizes after resizing (long side at most 640)")
fig.tight_layout()
fig.savefig(args.out / "image_sizes.png", dpi=120)

# 5. sample images with their boxes
rng = random.Random(42)
labels = sorted((args.dataset / "labels" / "train").glob("*.txt"))
rng.shuffle(labels)
fig, axes = plt.subplots(4, 3, figsize=(12, 15))
for c in range(4):
    shown = 0
    for lbl in labels:
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip() and l.split()[0] == str(c)]
        img_path = args.dataset / "images" / "train" / f"{lbl.stem}.jpg"
        if not rows or not img_path.exists():
            continue
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for r in rows:
            x, y, w, h = map(float, r[1:5])
            draw.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
                           outline="red", width=max(2, W // 150))
        axes[c][shown].imshow(im)
        axes[c][shown].set_title(NAMES[c])
        axes[c][shown].axis("off")
        shown += 1
        if shown == 3:
            break
    for k in range(shown, 3):
        axes[c][k].axis("off")
fig.tight_layout()
fig.savefig(args.out / "samples.png", dpi=100)

# summary
total_images = len(boxes_per_image)
empty = sum(n == 0 for n in boxes_per_image)
lines = ["# EDA summary", "",
         f"Images: {total_images}. Images without damage: {empty} ({empty / total_images:.1%}).", "",
         "## Boxes per class", "",
         "| Class | Train | Val | Test | Median area (% of image) | Small boxes (< 1% of image) |",
         "|---|---|---|---|---|---|"]
for c in range(4):
    a = areas[c]
    med = statistics.median(a) * 100 if a else 0
    small = sum(v < SMALL for v in a) / len(a) if a else 0
    lines.append(f"| {NAMES[c]} | " + " | ".join(str(class_counts[s][c]) for s in SPLITS) +
                 f" | {med:.2f} | {small:.0%} |")
lines += ["", "## Images per country", "", "| Country | With damage | Without damage |", "|---|---|---|"]
lines += [f"| {c} | {country_damaged[c]} | {country_empty[c]} |" for c in countries]
lines += ["", "## Image size (px)", "",
          f"Width: median {statistics.median(widths):.0f}, min {min(widths)}, max {max(widths)}. "
          f"Height: median {statistics.median(heights):.0f}, min {min(heights)}, max {max(heights)}.", "",
          "Check `samples.png` before using it in a report: street photos can show people or number plates.", ""]
(args.out / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nSaved to {args.out}/")
