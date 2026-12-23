"""Road damage detection API (decision support, not an automated authority).

Run:   uvicorn app:app --port 8000
Open:  http://127.0.0.1:8000
Docs:  http://127.0.0.1:8000/docs
"""
import csv
import io
import os
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

BASE = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE / "best.pt"))  # .pt or exported .onnx
DEVICE = os.environ.get("DEVICE", "")  # "" = automatic, "cpu" or "0" (first GPU)
REVIEW_THRESHOLD = float(os.environ.get("REVIEW_THRESHOLD", "0.40"))  # below this -> human review
POSSIBLE_CONF = 0.15  # weaker finds, down to this, are shown as "possible" and never as detections
TILE = 640  # large photos are also scanned in overlapping pieces, so thin cracks stay visible
MAX_BYTES = 10 * 1024 * 1024
LOG_FILE = BASE / "logs" / "predictions.csv"
REVIEW_DIR = BASE / "review_queue"
LOG_FIELDS = ["time_utc", "request_id", "filename", "width", "height", "detections",
              "max_conf", "min_conf", "latency_ms", "needs_review", "class_counts"]

DISCLAIMER = ("Decision support only: results must be checked by a qualified inspector "
              "before any repair decision.")

app = FastAPI(title="Road Damage Detection", version="1.1")
_model = None
_model_lock = threading.Lock()
_log_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise HTTPException(503, f"Model file not found: {MODEL_PATH}")
        from ultralytics import YOLO  # imported late so the server can start without it
        _model = YOLO(MODEL_PATH, task="detect")
    return _model


def run_model(image: Image.Image, conf: float):
    """Return a list of dicts: class_id, name, confidence, box [x1, y1, x2, y2] in pixels."""
    model = get_model()
    kwargs = {"device": DEVICE} if DEVICE else {}
    with _model_lock:  # one inference at a time on one model object
        result = model.predict(image, conf=conf, verbose=False, **kwargs)[0]
    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        detections.append({
            "class_id": class_id,
            "name": result.names[class_id],
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(float(v), 1) for v in box.xyxy[0].tolist()],
        })
    return detections


def overlap(a, b):
    """Shared area divided by the area of the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if w > 0 and h > 0 and small > 0 else 0.0


def starts(length):
    """Start positions of overlapping pieces that cover the whole side."""
    if length <= TILE:
        return [0]
    n = -(-(length - TILE) // (TILE // 2)) + 1
    return [round(i * (length - TILE) / (n - 1)) for i in range(n)]


def find_possible(image, detections, weak):
    """Weak finds from the full photo and from its pieces, without repeats of the detections."""
    found = list(weak)
    if max(image.size) > TILE * 1.25 and max(image.size) <= 5000:
        for y in starts(image.height):
            for x in starts(image.width):
                piece = image.crop((x, y, min(x + TILE, image.width), min(y + TILE, image.height)))
                for d in run_model(piece, POSSIBLE_CONF):
                    x1, y1, x2, y2 = d["box"]
                    d["box"] = [round(x1 + x, 1), round(y1 + y, 1), round(x2 + x, 1), round(y2 + y, 1)]
                    found.append(d)
    kept = []
    for d in sorted(found, key=lambda d: -d["confidence"]):
        if all(overlap(d["box"], k["box"]) < 0.5 for k in detections + kept):
            kept.append(d)
    return kept[:10]


def log_prediction(row: dict):
    with _log_lock:
        LOG_FILE.parent.mkdir(exist_ok=True)
        new_file = not LOG_FILE.exists()
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_file": Path(MODEL_PATH).name,
            "model_found": Path(MODEL_PATH).exists()}


@app.post("/predict")
def predict(file: UploadFile = File(...), conf: float = 0.25, scan: bool = False):
    if not 0.01 <= conf <= 0.99:
        raise HTTPException(422, "conf must be between 0.01 and 0.99")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # ultralytics changes Image.open, so other error types can appear here
        raise HTTPException(415, "File is not a valid image (use JPG or PNG)")

    start = time.perf_counter()
    found = run_model(image, min(conf, POSSIBLE_CONF) if scan else conf)
    detections = [d for d in found if d["confidence"] >= conf]
    possible = (find_possible(image, detections, [d for d in found if d["confidence"] < conf])
                if scan else [])
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    confs = [d["confidence"] for d in detections]
    needs_review = (
        len(detections) == 0 or len(possible) > 0
        or min(confs) < REVIEW_THRESHOLD
    )
    request_id = uuid.uuid4().hex[:12]
    if needs_review:  # keep the image so a person can label it and add it to retraining
        REVIEW_DIR.mkdir(exist_ok=True)
        image.save(REVIEW_DIR / f"{request_id}.jpg", quality=90)

    log_prediction({
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id, "filename": Path(file.filename or "").name,
        "width": image.width, "height": image.height, "detections": len(detections),
        "max_conf": max(confs, default=""), "min_conf": min(confs, default=""),
        "latency_ms": latency_ms, "needs_review": needs_review,
        "class_counts": dict(Counter(d["name"] for d in detections)),
    })
    return {
        "request_id": request_id,
        "image": {"width": image.width, "height": image.height},
        "detections": detections,
        "possible": possible,
        "latency_ms": latency_ms,
        "needs_review": needs_review,
        "review_threshold": REVIEW_THRESHOLD,
        "disclaimer": DISCLAIMER,
    }


@app.get("/stats")
def stats():
    """Simple monitoring summary read from the prediction log."""
    if not LOG_FILE.exists():
        return {"predictions": 0}
    with open(LOG_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    latencies = sorted(float(r["latency_ms"]) for r in rows)
    maxes = [float(r["max_conf"]) for r in rows if r["max_conf"]]
    return {
        "predictions": len(rows),
        "images_flagged_for_review": sum(r["needs_review"] == "True" for r in rows),
        "images_without_detections": sum(r["detections"] == "0" for r in rows),
        "latency_ms_median": latencies[len(latencies) // 2],
        "latency_ms_max": latencies[-1],
        "mean_top_confidence": round(sum(maxes) / len(maxes), 3) if maxes else None,
    }