"""Local training on your own NVIDIA GPU.

Folder layout (put this file next to the dataset folder):
    project/
      local_train.py
      dataset/ images/{train,val,test}  labels/{train,val,test}  data.yaml

Run:  python local_train.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
EPOCHS = 30
MODEL = "yolov8n.pt"  # later: yolov8s.pt
RUN = "yolov8n_50ep"  # change with MODEL so runs do not overwrite
EXPECTED = {"train": 20077, "val": 4352, "test": 4371}
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def verify_dataset():
    ok = True
    for split, expected in EXPECTED.items():
        images = len(list((DATASET / "images" / split).glob("*.jpg")))
        labels = len(list((DATASET / "labels" / split).glob("*.txt")))
        flag = "OK" if images == labels == expected else "MISSING FILES"
        print(f"{split}: {images} images, {labels} labels (expected {expected}) {flag}")
        ok &= flag == "OK"
    return ok


def write_yaml():
    # absolute path, so it works wherever the folder is
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    path = ROOT / "data_local.yaml"
    path.write_text(f"path: {DATASET.as_posix()}\ntrain: images/train\n"
                    f"val: images/val\ntest: images/test\nnames:\n{names}")
    return path


def main():
    if not verify_dataset():
        raise SystemExit("Dataset is incomplete: extract ALL parts into the same folder.")
    yaml_path = write_yaml()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see your GPU (CUDA). Install the CUDA build "
                         "of PyTorch from pytorch.org, then run again.")
    print("GPU:", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    from ultralytics import YOLO
    model = YOLO(MODEL)
    model.train(data=str(yaml_path), epochs=EPOCHS, imgsz=640,
                batch=16,  # fixed: lower it to 8 if you still get memory errors
                patience=10, seed=42, workers=2, device=0,
                project=str(ROOT / "runs"), name=RUN, exist_ok=True)

    best = YOLO(str(ROOT / "runs" / RUN / "weights" / "best.pt"))
    metrics = best.val(data=str(yaml_path), split="test", device=0,
                       project=str(ROOT / "runs"), name=RUN + "_test", exist_ok=True)
    print("TEST precision, recall, mAP50, mAP50-95:", metrics.box.mean_results())


if __name__ == "__main__":  # required on Windows
    main()