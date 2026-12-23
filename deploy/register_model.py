"""Create a versioned model folder: models/<version>/ with the weights, metrics and a model card.

Run from the 'final project' folder:   python deploy/register_model.py --version v1
"""
import argparse
import datetime
import json
import shutil
from pathlib import Path

# Results of the v1 training run (30 epochs). Edit these values when you register a new version.
INFO = {
    "model": "YOLOv8n fine-tuned from COCO-pretrained weights",
    "classes": ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"],
    "training": {"epochs": 30, "image_size": 640, "batch": 16, "seed": 42,
                 "hardware": "RTX 4060 Laptop GPU", "optimizer": "auto (MuSGD)"},
    "data": {"source": "RDD2022 (Kaggle copy), augmented and drone images removed",
             "train_images": 20077, "val_images": 4352, "test_images": 4371,
             "split": "groups of 100 consecutive file numbers per country (approximation)"},
    "test_metrics": {"precision": 0.546, "recall": 0.473, "mAP50": 0.476, "mAP50-95": 0.233,
                     "per_class_mAP50": {"longitudinal_crack": 0.489, "transverse_crack": 0.453,
                                         "alligator_crack": 0.600, "pothole": 0.363}},
    "speed_ms_end_to_end": {"pytorch_gpu_median": 33.1, "pytorch_cpu_median": 73.7, "onnx_cpu_median": 57.7},
    "thresholds": {"display": 0.25, "review_below": 0.40, "f1_peak_on_validation": 0.234},
    "mlflow_run": "see mlflow.db (experiment 'runs')",
}

p = argparse.ArgumentParser()
p.add_argument("--version", required=True)
p.add_argument("--weights-dir", type=Path, default=Path("runs/yolov8n_50ep/weights"))
p.add_argument("--models-dir", type=Path, default=Path("models"))
args = p.parse_args()

target = args.models_dir / args.version
if target.exists():
    raise SystemExit(f"{target} already exists. A registered version is never overwritten.")
for name in ("best.pt", "best.onnx"):
    if not (args.weights_dir / name).exists():
        raise SystemExit(f"Missing {args.weights_dir / name}")
target.mkdir(parents=True)
for name in ("best.pt", "best.onnx"):
    shutil.copy(args.weights_dir / name, target / name)

record = dict(INFO, version=args.version, registered=datetime.date.today().isoformat())
(target / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
m = INFO["test_metrics"]
(target / "MODEL_CARD.md").write_text(f"""# Road damage detector {args.version}

Registered {record['registered']}. Decision support only: a qualified inspector decides on repairs.

- Model: {INFO['model']}
- Classes: {', '.join(INFO['classes'])}
- Training: {INFO['training']}
- Data: {INFO['data']}
- Test metrics (held-out test set): precision {m['precision']}, recall {m['recall']}, mAP50 {m['mAP50']}, mAP50-95 {m['mAP50-95']}
- Weakest class: pothole (mAP50 {m['per_class_mAP50']['pothole']})
- Thresholds: show detections above {INFO['thresholds']['display']}, flag for review below {INFO['thresholds']['review_below']}
- Known limits: not measured on Egyptian roads; split is approximate; one training run.

To serve this version: set MODEL_PATH to models/{args.version}/best.pt (or best.onnx).
To roll back: set MODEL_PATH to the previous version folder and restart the service.
""", encoding="utf-8")
print(f"Registered {args.version} in {target}")
