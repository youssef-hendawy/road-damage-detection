"""Leakage check, baseline and tuning, all recorded in MLflow.

Run from the project folder:
    python finish_experiments.py            all steps (needs an NVIDIA GPU for steps 2 to 4)
    python finish_experiments.py leakage    only one step: leakage, strict, baseline, tune or report
Finished steps are kept in experiments/results.json, so you can stop and run it again.
The final model in models/v1 and runs/yolov8n_50ep is never changed.
"""
import argparse
import bisect
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUT = ROOT / "experiments"
FINAL = ROOT / "models" / "v1" / "best.pt"
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
NUMBER_GAP = 20   # strict test: drop images this close (by file number) to a training image
HASH_BITS = 12    # strict test: drop images whose 256-bit picture hash differs by this or less
BASELINE_EPOCHS = 3
TUNE_EPOCHS, TUNE_FRACTION = 5, 0.25
WORKERS = 0  # load images in the main process: slower, but needs much less memory
REFERENCE = {"lr0": 0.01, "batch": 16, "imgsz": 640}
TRIALS = {"reference": {}, "lr_0.002": {"lr0": 0.002}, "lr_0.02": {"lr0": 0.02},
          "batch_8": {"batch": 8}, "imgsz_512": {"imgsz": 512}}
RESULTS = OUT / "results.json"


def load():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save(key, value):
    r = load()
    r[key] = value
    RESULTS.write_text(json.dumps(r, indent=2))


def write_yaml(name, test="images/test"):
    path = OUT / name
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    path.write_text(f"path: {DATASET.as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"test: {test}\nnames:\n{names}", encoding="utf-8")
    return str(path)


# ---------- 1. leakage ----------
def picture_hash(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((17, 16)), dtype=np.int16)
    return np.frombuffer(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), dtype=np.uint64)


def step_leakage():
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    files = {s: sorted((DATASET / "images" / s).glob("*.jpg")) for s in ("train", "val", "test")}
    if not all(files.values()):
        raise SystemExit("Dataset not found next to this script.")
    blocks, train_numbers = defaultdict(set), defaultdict(list)
    for s, fs in files.items():
        for f in fs:
            c, n = f.stem.rsplit("_", 1)
            blocks[c, int(n) // 100].add(s)
            if s == "train":
                train_numbers[c].append(int(n))
    for v in train_numbers.values():
        v.sort()
    print("Reading pictures (a few minutes)...")
    with ThreadPoolExecutor(8) as ex:
        h = {s: np.stack(list(ex.map(picture_hash, fs))) for s, fs in files.items()}
    info = {"groups": len(blocks), "groups_in_two_splits": sum(len(b) > 1 for b in blocks.values())}
    rows = ["split,image,closest_train_image,hash_bits_different"]
    for s in ("val", "test"):
        near, similar, keep = 0, 0, []
        for f, code in zip(files[s], h[s]):
            c, n = f.stem.rsplit("_", 1)
            a, n = train_numbers[c], int(n)
            i = bisect.bisect(a, n)
            is_near = any(abs(a[j] - n) <= NUMBER_GAP for j in (i - 1, i) if 0 <= j < len(a))
            d = np.bitwise_count(h["train"] ^ code).sum(axis=1)
            j = int(d.argmin())
            is_similar = int(d[j]) <= HASH_BITS
            if is_similar:
                rows.append(f"{s},{f.name},{files['train'][j].name},{int(d[j])}")
            near += is_near
            similar += is_similar
            if not (is_near or is_similar):
                keep.append(f)
        (OUT / f"{s}_strict.txt").write_text("\n".join(p.as_posix() for p in keep), encoding="utf-8")
        info[s] = {"images": len(files[s]), "near_a_training_number": near,
                   "similar_picture_in_train": similar, "strict_images": len(keep)}
    (OUT / "similar_pictures.csv").write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps(info, indent=2))
    save("leakage", info)


# ---------- helpers for the GPU steps ----------
def scores(m):
    p, r, m50, m95 = (round(float(v), 4) for v in m.box.mean_results())
    return {"precision": p, "recall": r, "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "mAP50": m50, "mAP50-95": m95}


def log_mlflow(name, params, metrics, folder=None):
    import mlflow
    import mlflow.exceptions
    db = ROOT / "mlflow.db"
    uri = f"sqlite:///{db.as_posix()}"
    if db.exists() and not (OUT / "mlflow_backup.db").exists():
        shutil.copy(db, OUT / "mlflow_backup.db")
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "mlflow", "db", "upgrade", uri], check=True)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name("road-damage-experiments") is None:
        mlflow.create_experiment("road-damage-experiments", (ROOT / "mlruns" / "experiments").as_uri())
    mlflow.set_experiment("road-damage-experiments")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k.replace("-", "_"): v for k, v in metrics.items()})
        for f in ("args.yaml", "results.csv", "weights/best.pt"):
            if folder and (Path(folder) / f).exists():
                mlflow.log_artifact(str(Path(folder) / f))


def train(name, params, epochs, fraction, device, optimizer):
    from ultralytics import YOLO
    data = write_yaml("data.yaml")
    folder = OUT / "runs" / name
    log, best = folder / "results.csv", folder / "weights" / "best.pt"
    if log.exists() and best.exists():  # training finished before, only the evaluation is missing
        rows = [r.split(",") for r in log.read_text().strip().splitlines()[1:]]
        if len(rows) == epochs:
            print(f"{name}: already trained, using the saved weights")
            return YOLO(str(best)), folder, data, round(float(rows[-1][1]) / 60, 1)
    start = time.time()
    model = YOLO(str(ROOT / "yolov8n.pt"))
    model.train(data=data, epochs=epochs, fraction=fraction, seed=42, workers=WORKERS, device=device,
                optimizer=optimizer, project=str(OUT / "runs"), name=name, exist_ok=True,
                plots=False, **params)
    return YOLO(str(best)), folder, data, round((time.time() - start) / 60, 1)


# ---------- 2. final model on the strict test set, and confidence threshold ----------
def step_strict(device):
    if not (OUT / "test_strict.txt").exists():
        step_leakage()
    from ultralytics import YOLO
    import numpy as np
    kw = dict(device=device, workers=WORKERS, plots=False, project=str(OUT / "runs"), exist_ok=True)
    model = YOLO(str(FINAL))
    full = scores(model.val(data=write_yaml("data.yaml"), split="test", name="final_test", **kw))
    strict_yaml = write_yaml("data_strict.yaml", (OUT / "test_strict.txt").as_posix())
    strict = scores(model.val(data=strict_yaml, split="test", name="final_test_strict", **kw))
    v = model.val(data=write_yaml("data.yaml"), split="val", name="final_val", **kw).box
    x = np.linspace(0, 1, v.f1_curve.shape[1])
    sweep = {}
    for c in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        i = int(np.abs(x - c).argmin())
        sweep[f"{c:.2f}"] = {"precision": round(float(v.p_curve.mean(0)[i]), 3),
                             "recall": round(float(v.r_curve.mean(0)[i]), 3),
                             "f1": round(float(v.f1_curve.mean(0)[i]), 3)}
    value = {"full_test": full, "strict_test": strict, "threshold_sweep_val": sweep}
    log_mlflow("final_v1_full_test", {"model": "models/v1", "test_set": "full"}, full)
    log_mlflow("final_v1_strict_test", {"model": "models/v1", "test_set": "strict"}, strict)
    save("strict", value)


# ---------- 3. baseline ----------
def step_baseline(device):
    model, folder, data, minutes = train("baseline_3ep", {"batch": 16, "imgsz": 640},
                                         BASELINE_EPOCHS, 1.0, device, "auto")
    m = scores(model.val(data=data, split="test", device=device, workers=WORKERS, plots=False,
                         project=str(OUT / "runs"), name="baseline_test", exist_ok=True))
    log_mlflow("baseline_3ep", {"epochs": BASELINE_EPOCHS, "batch": 16, "imgsz": 640, "seed": 42,
                                "optimizer": "auto", "note": "rerun of the original Kaggle baseline",
                                "evaluated_on": "test"}, m, folder)
    save("baseline", dict(m, epochs=BASELINE_EPOCHS, minutes=minutes))


# ---------- 4. tuning (validation set only) ----------
def step_tune(device):
    for name, change in TRIALS.items():
        done = load().get("tuning", {})
        if "mAP50" in done.get(name, {}):
            continue
        params = {**REFERENCE, **change}
        print(f"\n=== tuning: {name} {params}")
        try:
            model, folder, data, minutes = train("tune_" + name, params, TUNE_EPOCHS,
                                                 TUNE_FRACTION, device, "SGD")
            m = scores(model.val(data=data, split="val", imgsz=params["imgsz"], device=device,
                                 workers=WORKERS, plots=False, project=str(OUT / "runs"),
                                 name="tune_val", exist_ok=True))
            log_mlflow("tune_" + name, {**params, "epochs": TUNE_EPOCHS, "fraction": TUNE_FRACTION,
                                        "optimizer": "SGD", "seed": 42, "evaluated_on": "val"}, m, folder)
            done[name] = {**params, **m, "minutes": minutes}
        except (RuntimeError, MemoryError, SystemError, OSError) as e:  # for example not enough memory
            print(f"{name} failed: {e}")
            done[name] = {**params, "error": (str(e).splitlines() or [type(e).__name__])[0][:200]}
        save("tuning", done)


# ---------- 5. report ----------
def step_report():
    r = load()
    L = ["# Extra experiments", ""]
    if "leakage" in r:
        k = r["leakage"]
        L += ["## Leakage check", "",
              f"{k['groups']} groups of 100 file numbers; {k['groups_in_two_splits']} appear in more than one split.", "",
              "| Split | Images | Near a training image by number | Similar picture in train | Left in the strict set |",
              "|---|---|---|---|---|"]
        L += [f"| {s} | {k[s]['images']} | {k[s]['near_a_training_number']} | "
              f"{k[s]['similar_picture_in_train']} | {k[s]['strict_images']} |" for s in ("val", "test")]
        L += ["", f"Near = {NUMBER_GAP} file numbers or fewer. Similar = {HASH_BITS} or fewer of 256 hash bits differ. "
              "The hash finds likely copies, so check similar_pictures.csv by eye.", ""]
    head = "| {} | Precision | Recall | F1 | mAP50 | mAP50-95 |"
    keys = ("precision", "recall", "f1", "mAP50", "mAP50-95")
    line = lambda n, d: f"| {n} | " + " | ".join(f"{d[x]:.3f}" for x in keys) + " |"
    if "strict" in r:
        L += ["## Final model: full test set and strict test set", "", head.format("Test set"), "|---|---|---|---|---|---|",
              line("Full", r["strict"]["full_test"]), line("Strict", r["strict"]["strict_test"]), "",
              "## Confidence threshold (validation set)", "", "| Confidence | Precision | Recall | F1 |", "|---|---|---|---|"]
        L += [f"| {c} | {d['precision']} | {d['recall']} | {d['f1']} |" for c, d in r["strict"]["threshold_sweep_val"].items()] + [""]
    if "baseline" in r:
        L += [f"## Baseline rerun ({r['baseline']['epochs']} epochs, test set)", "", head.format("Model"),
              "|---|---|---|---|---|---|", line("Baseline", r["baseline"]), ""]
    if "tuning" in r:
        good = {n: d for n, d in r["tuning"].items() if "mAP50" in d}
        L += [f"## Tuning ({TUNE_EPOCHS} epochs on {TUNE_FRACTION:.0%} of the training images, validation set)", "",
              "| Trial | Learning rate | Batch | Image size | Precision | Recall | mAP50 | Minutes |", "|---|---|---|---|---|---|---|---|"]
        for n, d in r["tuning"].items():
            tail = (f"{d['precision']:.3f} | {d['recall']:.3f} | {d['mAP50']:.3f} | {d['minutes']}"
                    if n in good else "failed | - | - | -")
            L.append(f"| {n} | {d['lr0']} | {d['batch']} | {d['imgsz']} | {tail} |")
        if good:
            L += ["", f"Best trial by mAP50: **{max(good, key=lambda n: good[n]['mAP50'])}**."]
        L += ["", "Each setting was changed alone, with one seed and short training, so small differences are not reliable. "
              "The final model (v1) was trained before this search and was not changed by it.", ""]
    (OUT / "experiments_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nReport: {OUT / 'experiments_report.md'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", nargs="?", default="all",
                   choices=["all", "leakage", "strict", "baseline", "tune", "report"])
    p.add_argument("--device", default="0", help="0 = first GPU, cpu = very slow")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.step in ("all", "strict", "baseline", "tune"):
        import torch
        from ultralytics import settings
        settings.update({"mlflow": False})  # runs are logged by this script instead
        if a.device != "cpu" and not torch.cuda.is_available():
            if a.step == "all" and "leakage" not in load():
                step_leakage()
                step_report()
            raise SystemExit("PyTorch cannot see the NVIDIA GPU. Install the CUDA build of PyTorch, then run again.")
        if a.device != "cpu":
            print("GPU:", torch.cuda.get_device_name(0))
    steps = {"leakage": step_leakage, "strict": lambda: step_strict(a.device),
             "baseline": lambda: step_baseline(a.device), "tune": lambda: step_tune(a.device)}
    for name, run in steps.items():
        if a.step == name or (a.step == "all" and (name == "tune" or name not in load())):
            print(f"\n##### {name}")
            run()
            step_report()
    if a.step == "report":
        step_report()


if __name__ == "__main__":  # required on Windows
    main()
