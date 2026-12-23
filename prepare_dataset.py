"""Rebuild the cleaned dataset from the RDD2022 Kaggle copy.

This script was written in December 2026 from the rules in the data dictionary. It replaces the
original Kaggle notebooks. The split is read from split_groups.csv, which was extracted from the
dataset used for training, so every image goes to the same split as before.

Run from the project folder:
    python prepare_dataset.py --source "C:/path/to/kaggle/download" --out dataset_rebuilt
    python prepare_dataset.py --verify dataset        (only checks an existing dataset)
"""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image

GROUP = 100      # consecutive file numbers that always stay together
MAX_SIDE = 640
SPLITS = ("train", "val", "test")
EXPECTED = {"train": 20077, "val": 4352, "test": 4371}
HERE = Path(__file__).resolve().parent


def load_groups():
    with open(HERE / "split_groups.csv", newline="", encoding="utf-8") as f:
        return {(r["country"], int(r["block"])): r["split"] for r in csv.DictReader(f)}


def group_of(stem):
    country, number = stem.rsplit("_", 1)
    return country, int(number) // GROUP


def skip_reason(stem):
    if stem.startswith("augmented_image"):
        return "pre-augmented copy"
    if stem.startswith("China_Drone"):
        return "drone photo"
    return None


def label_for(image):
    """labels/ folder with the same layout as images/, or a .txt next to the image."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            p = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if p.exists():
                return p
    p = image.with_suffix(".txt")
    return p if p.exists() else None


def valid_label(text):
    for line in text.splitlines():
        if line.strip():
            v = line.split()
            if len(v) != 5 or v[0] not in ("0", "1", "2", "3"):
                return False
            if not all(0 <= float(x) <= 1 for x in v[1:]):
                return False
    return True


def build(source, out):
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Choose a new folder.")
    groups = load_groups()
    done, removed, hashes = Counter(), Counter(), set()
    files = sorted((p for p in source.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")),
                   key=lambda p: p.name)
    if not files:
        raise SystemExit(f"No JPG images in {source}")
    for img in files:
        why = skip_reason(img.stem)
        label = None if why else label_for(img)
        if not why:
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            if digest in hashes:
                why = "exact duplicate"
            elif label is None:
                why = "no label file"
            elif not valid_label(label.read_text()):
                why = "invalid label"
            elif group_of(img.stem) not in groups:
                why = "group not in split_groups.csv"
        if why:
            removed[why] += 1
            continue
        hashes.add(digest)
        split = groups[group_of(img.stem)]
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        with Image.open(img) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE))  # only shrinks, keeps proportions
            im.save(out / "images" / split / f"{img.stem}.jpg", quality=95)
        (out / "labels" / split / f"{img.stem}.txt").write_text(label.read_text())
        done[split] += 1
    (out / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        "  0: longitudinal_crack\n  1: transverse_crack\n  2: alligator_crack\n  3: pothole\n")
    print("Kept:", dict(done))
    print("Removed:", dict(removed))


def verify(folder):
    groups, ok, seen = load_groups(), True, {}
    for s in SPLITS:
        images = {p.stem for p in (folder / "images" / s).glob("*.jpg")}
        labels = {p.stem for p in (folder / "labels" / s).glob("*.txt")}
        wrong = [n for n in images if groups.get(group_of(n)) != s]
        twice = [n for n in images if n in seen]
        seen.update(dict.fromkeys(images, s))
        good = images == labels and not wrong and not twice and len(images) == EXPECTED[s]
        ok &= good
        print(f"{s}: {len(images)} images (expected {EXPECTED[s]}), {len(labels)} labels, "
              f"{len(wrong)} in the wrong split, {len(twice)} in two splits -> {'OK' if good else 'CHECK'}")
    print("RESULT:", "OK, no group is shared between splits" if ok else "PROBLEM, see above")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, default=Path("dataset_rebuilt"))
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.verify:
        raise SystemExit(0 if verify(a.verify) else 1)
    if not a.source:
        p.error("give --source (build) or --verify (check)")
    build(a.source, a.out)
