# Road Damage Detection System

AI Platforms course project, Alexandria National University.

| Name | ID |
|---|---|
| Habiba Ahmed Muhammed | 2405617 |
| Ramez Bassem Muhammed | 2405601 |
| Youssef Hendawy Elsayed | 2405646 |
| Youssef Ahmed Adel | 2405602 |

Finds longitudinal cracks, transverse cracks, alligator cracks and potholes in a road photo
(YOLOv8n trained on RDD2022). Test set: mAP50 0.476, F1 0.507.
**Decision support only:** a qualified inspector must check results before any repair decision.

## Repository contents

| Path | What it is |
|---|---|
| `Road_Damage_Detection_Report.pdf` | Technical report (section 9: reproducibility guide) |
| `Project Proposal Road Damage Detection System.pdf` | Project proposal |
| `Data Dictionary and Augmentation Pipeline.pdf` | Data dictionary, labels and augmentation |
| `Drift and Retraining Plan.pdf` | Monitoring, drift, retraining and rollback plan |
| `prepare_dataset.py`, `split_groups.csv` | Data preparation and group split (no leakage) |
| `local_train.py`, `finish_experiments.py` | Training, baseline and tuning experiments |
| `models/v1/` | Saved model (`best.pt`, `best.onnx`), metrics and model card |
| `deploy/` | FastAPI service, web page, benchmark, robustness and monitoring scripts |
| `eda/`, `error_analysis/`, `robustness/`, `monitoring/` | EDA plots, error examples, robustness and monitoring reports |
| `runs/`, `experiments/`, `mlflow.db` | Training curves, experiment results and MLflow records |
| `demo_photos/` | Test-set photos for the demo, with the correct answers in `answers/` |

The dataset images are not in this repository (about 3 GB). See section 5 below.

---

# API and web page


## 1. Setup

Python 3.11 or newer. Use the same Python for everything (`python -m ...`), so the packages
are found. Run this from the project folder (the one that contains `deploy/`):

```
python -m pip install -r deploy/requirements.txt
```

Put the model next to `app.py`:

- `best.pt` (PyTorch weights, used by default), or
- `best.onnx` (exported model; see "Serve the ONNX model" below).

Folder layout:

```
deploy/
  app.py
  best.pt
  requirements.txt
  static/index.html
```

## 2. Run

```
cd deploy
python -m uvicorn app:app --port 8000
```

- Web page: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

The model is loaded on the first request, so the first prediction is slow (seconds). Later ones are fast.

### Serve the ONNX model (PowerShell)

```
$env:MODEL_PATH = "best.onnx"
$env:DEVICE = "cpu"
python -m uvicorn app:app --port 8000
```

Export it once with:
`python -c "from ultralytics import YOLO; YOLO(r'runs/yolov8n_50ep/weights/best.pt').export(format='onnx')"`

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `best.pt` next to `app.py` | model file (`.pt` or `.onnx`) |
| `DEVICE` | automatic | `cpu` or `0` (first GPU). Use `cpu` with ONNX |
| `REVIEW_THRESHOLD` | `0.40` | detections below this confidence flag the image for human review (an image with no detections is always flagged) |

## 3. API

| Method and path | Purpose |
|---|---|
| `POST /predict?conf=0.25` | detect damage in one image (form field `file`, JPG or PNG, up to 10 MB) |
| `GET /health` | service and model file status |
| `GET /stats` | monitoring summary from the prediction log |

Add `&scan=true` (the web page does) to also look for weak finds. The photo is scanned again in
overlapping 640 px pieces, and finds down to 0.15 are returned in `possible`, separate from
`detections`. They are hints for a person, and their accuracy was not measured. Report metrics use the
normal mode.

`conf` is the minimum confidence (0.01 to 0.99, default 0.25). Wrong input returns an error:
415 (not an image), 413 (larger than 10 MB), 422 (bad `conf`), 503 (model file missing).

### Example request

Command line (Windows, PowerShell):

```
curl.exe -X POST "http://127.0.0.1:8000/predict?conf=0.25" -F "file=@road.jpg"
```

Python:

```python
import requests

with open("road.jpg", "rb") as f:
    r = requests.post("http://127.0.0.1:8000/predict", params={"conf": 0.25}, files={"file": f})
print(r.json())
```

### Example response

The values below are illustrative; the structure is the real one.

```json
{
  "request_id": "3f9c2a1b7d40",
  "image": {"width": 640, "height": 640},
  "detections": [
    {"class_id": 0, "name": "longitudinal_crack", "confidence": 0.67, "box": [330.0, 150.2, 475.5, 640.0]},
    {"class_id": 0, "name": "longitudinal_crack", "confidence": 0.37, "box": [335.1, 90.4, 381.0, 150.9]}
  ],
  "latency_ms": 38.5,
  "needs_review": true,
  "review_threshold": 0.4,
  "disclaimer": "Decision support only: results must be checked by a qualified inspector before any repair decision."
}
```

`box` is `[x1, y1, x2, y2]` in pixels of the uploaded image. `class_id` 0 to 3 is longitudinal crack,
transverse crack, alligator crack, pothole. `needs_review` is true when any detection is below the
review threshold when nothing was detected, or when `possible` is not empty; those images are also saved in `review_queue/` for a person to label.

## 4. Logs and monitoring

Every request is appended to `logs/predictions.csv`. From the project folder (the one that contains
`deploy/`):

```
python deploy/monitor.py                      # monitoring and drift report
python deploy/upload_folder.py "photos" --source alex   # send a folder of images to the API
python deploy/benchmark.py                    # speed: PyTorch GPU, CPU and ONNX
```

### Experiment records (MLflow)

```
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 and choose the finished run `yolov8n_50ep` (30 epochs). The other run
with the same name is an earlier attempt that failed. If the artifacts tab is empty, the same files
are in `mlruns/1/` and `runs/yolov8n_50ep/`.

Retraining, approval and rollback: see `Drift and Retraining Plan.pdf`.

## 5. Dataset and extra experiments

```
python prepare_dataset.py --verify dataset       # check counts and that no group is in two splits
python prepare_dataset.py --source "C:/path/to/kaggle/download" --out dataset_rebuilt
python finish_experiments.py                     # leakage check, strict test, baseline, tuning
```

`prepare_dataset.py` was written from the documented cleaning rules and replaces the original Kaggle
notebooks. `split_groups.csv` holds the split that was used for training. The experiments need an
NVIDIA GPU with the CUDA build of PyTorch, except the leakage check. Results go to
`experiments/experiments_report.md` and to MLflow (experiment `road-damage-experiments`).

**Data licence.** RDD2022 (Arya et al., https://doi.org/10.6084/m9.figshare.21431547) is released on
figshare under CC BY 4.0. The authors' GitHub page states CC BY-SA 4.0 for its images. The Kaggle copy
we downloaded lists the licence as "Unknown". Credit the authors, and share any copy under CC BY-SA 4.0.
Our changes: files removed, images resized, new split. Checked on 21 December 2026.

## 6. Known limits

- Trained on RDD2022 only; performance on Egyptian roads has not been measured.
- Sensitive to blur, noise and low resolution; many small defects are missed (see the report).
- Latency in `/predict` includes model loading on the first request.
