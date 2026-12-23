"""Send every image in a folder to the running API (fills logs/predictions.csv).

Examples (API must be running on port 8000):
  python deploy/upload_folder.py "dataset/images/test" --source test --limit 15 --random
  python deploy/upload_folder.py "C:/photos/alex" --source alex
  python deploy/upload_folder.py "C:/photos/clean_roads" --source clean
"""
import argparse
import random
from pathlib import Path

import requests

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
p.add_argument("--source", required=True, help="tag saved in the log: test / alex / clean ...")
p.add_argument("--limit", type=int, default=0, help="max images (0 = all)")
p.add_argument("--random", action="store_true", help="pick images at random (seed 42)")
p.add_argument("--url", default="http://127.0.0.1:8000/predict")
p.add_argument("--conf", type=float, default=0.25)
args = p.parse_args()

files = [f for f in sorted(args.folder.iterdir())
         if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if not files:
    raise SystemExit(f"No JPG/PNG images in {args.folder}")
if args.random:
    random.Random(42).shuffle(files)
if args.limit:
    files = files[:args.limit]

ok = flagged = 0
for f in files:
    name = f"{args.source}__{f.name}"  # the source tag travels in the filename
    try:
        with open(f, "rb") as fh:
            r = requests.post(args.url, params={"conf": args.conf},
                              files={"file": (name, fh, "image/jpeg")}, timeout=60)
    except requests.RequestException as e:
        raise SystemExit(f"Cannot reach the API ({e}). Is uvicorn running?")
    if r.status_code != 200:
        print(f"FAILED {f.name}: {r.status_code} {r.text[:120]}")
        continue
    d = r.json()
    ok += 1
    flagged += d["needs_review"]
    top = max((x["confidence"] for x in d["detections"]), default=0)
    print(f"{f.name}: {len(d['detections'])} detections, top conf {top:.2f}, "
          f"{d['latency_ms']} ms{'  <- review' if d['needs_review'] else ''}")

print(f"\nDone: {ok}/{len(files)} sent, {flagged} flagged for review.")
