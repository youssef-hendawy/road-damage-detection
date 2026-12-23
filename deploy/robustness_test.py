"""Robustness test: how much does accuracy change under darkness, glare, blur, noise, low
resolution, heavy JPEG compression and a mirror image? Uses labelled test images, so every
number is a real mAP, not a guess.

Run from the 'final project' folder:
    python deploy/robustness_test.py --weights runs/yolov8n_50ep/weights/best.pt
Output: robustness/robustness_results.md and .csv
"""
import argparse
import csv
import io
import random
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def noise(im, sigma=20):
    arr = np.asarray(im).astype(np.float32)
    rng = np.random.default_rng(0)
    return Image.fromarray(np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8))


def half_resolution(im):
    return im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BILINEAR)


def jpeg(quality):
    def apply(im):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return apply


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def flip_label_text(text):
    out = []
    for line in text.splitlines():
        if line.strip():
            c, x, y, w, h = line.split()[:5]
            out.append(f"{c} {1 - float(x):.6f} {y} {w} {h}")
    return "\n".join(out)


# name -> (image function, mirror the labels too)
VARIANTS = {
    "original": (lambda im: im, False),
    "dark (brightness x0.5)": (lambda im: ImageEnhance.Brightness(im).enhance(0.5), False),
    "bright (brightness x1.6)": (lambda im: ImageEnhance.Brightness(im).enhance(1.6), False),
    "low contrast (x0.5)": (lambda im: ImageEnhance.Contrast(im).enhance(0.5), False),
    "blur (radius 1)": (lambda im: im.filter(ImageFilter.GaussianBlur(1)), False),
    "blur (radius 3)": (lambda im: im.filter(ImageFilter.GaussianBlur(3)), False),
    "noise (sigma 8)": (lambda im: noise(im, 8), False),
    "noise (sigma 20)": (noise, False),
    "half resolution": (half_resolution, False),
    "JPEG quality 75": (jpeg(75), False),
    "JPEG quality 40": (jpeg(40), False),
    "JPEG quality 15": (jpeg(15), False),
    "mirror image": (lambda im: im.transpose(Image.FLIP_LEFT_RIGHT), True),
}


def build_variant(name, images, labels_dir, root):
    func, mirror = VARIANTS[name]
    folder = root / slug(name)
    img_dir, lbl_dir = folder / "images" / "val", folder / "labels" / "val"
    for d in (img_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)
    for path in images:
        func(Image.open(path).convert("RGB")).save(img_dir / path.name, quality=95)
        text = (labels_dir / f"{path.stem}.txt").read_text() if (labels_dir / f"{path.stem}.txt").exists() else ""
        (lbl_dir / f"{path.stem}.txt").write_text(flip_label_text(text) if mirror else text)
    yaml = folder / "data.yaml"
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(
        ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]))
    yaml.write_text(f"path: {folder.resolve().as_posix()}\ntrain: images/val\nval: images/val\nnames:\n{names}")
    return yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("runs/yolov8n_50ep/weights/best.pt"))
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--out", type=Path, default=Path("robustness"))
    p.add_argument("--n", type=int, default=500, help="random test images used for every variant")
    args = p.parse_args()

    images = sorted((args.dataset / "images" / "test").glob("*.jpg"))
    if not images:
        raise SystemExit("No test images. Run from the 'final project' folder.")
    random.Random(42).shuffle(images)
    images = images[:args.n]
    labels_dir = args.dataset / "labels" / "test"
    root = args.out / "data"
    shutil.rmtree(root, ignore_errors=True)

    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    results = []
    for name in VARIANTS:
        print("testing:", name)
        yaml = build_variant(name, images, labels_dir, root)
        m = model.val(data=str(yaml), split="val", imgsz=640, batch=16, workers=2, plots=False,
                      verbose=False, project=str(args.out / "val_runs"), name=slug(name),
                      exist_ok=True)
        results.append((name, float(m.box.mp), float(m.box.mr), float(m.box.map50), float(m.box.map)))

    base = results[0][3]
    args.out.mkdir(exist_ok=True)
    with open(args.out / "robustness_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "precision", "recall", "mAP50", "mAP50-95", "mAP50_change"])
        for n, pr, rc, a50, a in results:
            w.writerow([n, round(pr, 3), round(rc, 3), round(a50, 3), round(a, 3), round(a50 - base, 3)])
    lines = ["# Robustness test", "",
             f"{len(images)} random test images (seed 42), the same images in every row. Labels are "
             "unchanged, except for the mirror image where they are mirrored too.", "",
             "| Variant | Precision | Recall | mAP50 | mAP50-95 | mAP50 change |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {pr:.3f} | {rc:.3f} | {a50:.3f} | {a:.3f} | {a50 - base:+.3f} |"
              for n, pr, rc, a50, a in results]
    lines += ["", "This is a synthetic test: it changes real photos on a computer, it does not replace "
              "photos taken in real dark, rain or glare, and it does not test camera angles other than "
              "the mirror image.", ""]
    (args.out / "robustness_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
