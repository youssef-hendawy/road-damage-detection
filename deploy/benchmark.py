"""Compare inference speed and outputs of best.pt vs best.onnx on real test images.

Run from the 'final project' folder (the one that contains dataset/ and runs/):
    python deploy/benchmark.py
"""
import statistics
import time
from pathlib import Path

ROOT = Path.cwd()
IMAGES = sorted((ROOT / "dataset" / "images" / "test").glob("*.jpg"))[:200]
WEIGHTS = ROOT / "runs" / "yolov8n_50ep" / "weights"
CONF = 0.25
WARMUP = 10


def bench(model, images, device):
    for img in images[:WARMUP]:  # first calls are slow (loading, allocation)
        model.predict(str(img), conf=CONF, device=device, verbose=False)
    times, counts = [], []
    for img in images:
        start = time.perf_counter()
        result = model.predict(str(img), conf=CONF, device=device, verbose=False)[0]
        times.append((time.perf_counter() - start) * 1000)
        counts.append(len(result.boxes))
    times.sort()
    return {"median_ms": statistics.median(times),
            "p95_ms": times[int(len(times) * 0.95) - 1],
            "detections": sum(counts), "counts": counts}


def main():
    if not IMAGES:
        raise SystemExit("No test images found. Run this from the 'final project' folder.")
    from ultralytics import YOLO

    runs = [("best.pt on GPU", WEIGHTS / "best.pt", 0),
            ("best.pt on CPU", WEIGHTS / "best.pt", "cpu"),
            ("best.onnx (ONNX Runtime)", WEIGHTS / "best.onnx", "cpu")]
    results = {}
    print(f"{len(IMAGES)} test images, conf={CONF}\n")
    for name, path, device in runs:
        if not path.exists():
            print(f"{name}: file not found, skipped")
            continue
        model = YOLO(str(path), task="detect")
        results[name] = bench(model, IMAGES, device)
        r = results[name]
        print(f"{name:28s} median {r['median_ms']:6.1f} ms | p95 {r['p95_ms']:6.1f} ms "
              f"| total detections {r['detections']}")

    pt, onnx = results.get("best.pt on CPU"), results.get("best.onnx (ONNX Runtime)")
    if pt and onnx:
        same = sum(a == b for a, b in zip(pt["counts"], onnx["counts"]))
        print(f"\nSame number of detections per image (PT vs ONNX): {same}/{len(IMAGES)}")
    print("\nTimes include image reading, preprocessing and postprocessing (end to end).")


if __name__ == "__main__":
    main()
