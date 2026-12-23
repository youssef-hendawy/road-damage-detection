"""Error analysis on the test set: missed defects, false alarms, wrong class, and misses by box size.

Run from the 'final project' folder:
    python deploy/error_gallery.py --weights runs/yolov8n_50ep/weights/best.pt
Output: error_analysis/*.png and error_analysis/summary.md
Green boxes = ground truth, red boxes = model predictions.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
BUCKETS = [("small (< 1% of image)", 0.0, 0.01), ("medium (1-5%)", 0.01, 0.05), ("large (> 5%)", 0.05, 2.0)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(label_path, w, h):
    gts = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if line.strip():
                c, x, y, bw, bh = line.split()[:5]
                x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
                gts.append((int(c), (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return gts


def match(preds, gts, thr=0.5):
    """preds: [(cls, conf, box)], gts: [(cls, box)] -> tp, fp, fn, wrong_class, matched_gt_indices."""
    used, tp, fp = set(), [], []
    for pr in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = -1, 0.0
        for i, g in enumerate(gts):
            if i in used or g[0] != pr[0]:
                continue
            v = iou(pr[2], g[1])
            if v >= thr and v > best_iou:
                best, best_iou = i, v
        if best >= 0:
            used.add(best)
            tp.append(pr)
        else:
            fp.append(pr)
    fn = [g for i, g in enumerate(gts) if i not in used]
    wrong = [pr for pr in fp if any(g[0] != pr[0] and iou(pr[2], g[1]) >= thr for g in gts)]
    return tp, fp, fn, wrong, used


def draw_example(path, preds, gts, max_side=480):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, im.width // 160)
    for c, box in gts:
        d.rectangle(box, outline="lime", width=lw)
    for c, conf, box in preds:
        d.rectangle(box, outline="red", width=lw)
        d.text((box[0] + 3, box[1] + 3), f"{NAMES[c]} {conf:.2f}", fill="yellow")
    im.thumbnail((max_side, max_side))
    return im


def sheet(examples, out_path, cols=3):
    if not examples:
        return False
    rows = (len(examples) + cols - 1) // cols
    cell = 480
    canvas = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, im in enumerate(examples):
        canvas.paste(im, ((i % cols) * cell, (i // cols) * cell))
    canvas.save(out_path)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("runs/yolov8n_50ep/weights/best.pt"))
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--out", type=Path, default=Path("error_analysis"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--n", type=int, default=1000, help="number of random test images")
    p.add_argument("--examples", type=int, default=6, help="examples per sheet")
    args = p.parse_args()

    images = sorted((args.dataset / "images" / "test").glob("*.jpg"))
    if not images:
        raise SystemExit("No test images. Run from the 'final project' folder.")
    random.Random(42).shuffle(images)
    images = images[:args.n]
    args.out.mkdir(exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(str(args.weights))

    totals = Counter()
    gt_total, gt_missed = Counter(), Counter()
    bucket_total, bucket_missed = Counter(), Counter()
    fn_images, fp_images, wrong_images = [], [], []

    for n, path in enumerate(images, 1):  # one image at a time: a list would load all in memory
        r = model.predict(str(path), conf=args.conf, verbose=False)[0]
        if n % 200 == 0:
            print(f"{n}/{len(images)} images done")
        h, w = r.orig_shape
        preds = [(int(c), float(s), tuple(b)) for c, s, b in
                 zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        gts = load_gt(args.dataset / "labels" / "test" / f"{path.stem}.txt", w, h)
        tp, fp, fn, wrong, used = match(preds, gts)
        totals.update(tp=len(tp), fp=len(fp), fn=len(fn), wrong_class=len(wrong))
        for i, (c, box) in enumerate(gts):
            frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
            bucket = next(name for name, lo, hi in BUCKETS if lo <= frac < hi)
            gt_total[c] += 1
            bucket_total[bucket] += 1
            if i not in used:
                gt_missed[c] += 1
                bucket_missed[bucket] += 1
        if fn:
            fn_images.append((len(fn), path, preds, gts))
        if fp and not gts:
            fp_images.append((max(p[1] for p in fp), path, preds, gts))
        if wrong:
            wrong_images.append((max(p[1] for p in wrong), path, preds, gts))

    k = args.examples
    for name, items in (("false_negatives", fn_images), ("false_positives", fp_images),
                        ("wrong_class", wrong_images)):
        items.sort(key=lambda t: -t[0])
        ex = [draw_example(path, preds, gts) for _, path, preds, gts in items[:k]]
        if sheet(ex, args.out / f"{name}.png"):
            print("saved", args.out / f"{name}.png")

    lines = ["# Error analysis (test subset)", "",
             f"{len(images)} random test images (seed 42), confidence {args.conf}, IoU 0.5.", "",
             f"- True positives: {totals['tp']}", f"- False positives: {totals['fp']}",
             f"- Missed defects (false negatives): {totals['fn']}",
             f"- Wrong-class predictions (among the false positives): {totals['wrong_class']}",
             f"- Images with at least one missed defect: {len(fn_images)}",
             f"- Images without damage that got a false alarm: {len(fp_images)}", "",
             "## Missed defects by class", "", "| Class | Defects | Missed | Missed share |", "|---|---|---|---|"]
    for c in range(4):
        n = gt_total[c]
        lines.append(f"| {NAMES[c]} | {n} | {gt_missed[c]} | {gt_missed[c] / n:.0%} |" if n else
                     f"| {NAMES[c]} | 0 | 0 | - |")
    lines += ["", "## Missed defects by size", "", "| Box size | Defects | Missed | Missed share |", "|---|---|---|---|"]
    for name, _, _ in BUCKETS:
        n = bucket_total[name]
        lines.append(f"| {name} | {n} | {bucket_missed[name]} | {bucket_missed[name] / n:.0%} |" if n else
                     f"| {name} | 0 | 0 | - |")
    lines += ["", "Sheets: false_negatives.png (most missed defects), false_positives.png "
              "(most confident false alarms on undamaged images), wrong_class.png.",
              "Check the sheets before using them in a report: street photos can show people or plates.", ""]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
