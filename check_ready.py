"""Check that the project is complete and that the model works. Changes nothing.

Run from the project folder:   python check_ready.py
"""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# photo in demo_photos -> what this model version (v1) should give at confidence 0.25
EXPECTED = {
    "01_transverse_crack": {"transverse_crack"}, "02_transverse_crack": {"transverse_crack"},
    "03_longitudinal_cracks": {"longitudinal_crack"}, "04_alligator_crack": {"alligator_crack"},
    "05_alligator_crack": {"alligator_crack"}, "06_two_types": {"longitudinal_crack", "transverse_crack"},
    "07_pothole": {"pothole"}, "08_pothole": {"pothole"}, "09_pothole_not_sure": set(),
    "10_good_road": set(), "11_good_road": set(), "12_missed_crack": set(),
}
FILES = {
    "1 Data": ["Project Proposal Road Damage Detection System.pdf", "Data Dictionary and Augmentation Pipeline.pdf",
               "prepare_dataset.py", "split_groups.csv", "eda/eda_summary.md", "eda/class_counts.png"],
    "2 Model": ["local_train.py", "models/v1/best.pt", "models/v1/metrics.json", "mlflow.db",
                "error_analysis/summary.md"],
    "3 Deploy": ["models/v1/best.onnx", "deploy/app.py", "deploy/static/index.html", "deploy/requirements.txt",
                 "deploy/benchmark.py", "robustness/robustness_results.md", "README.md"],
    "4 MLOps": ["models/v1/MODEL_CARD.md", "deploy/monitor.py", "monitoring/monitoring_report.md",
                "Drift and Retraining Plan.pdf"],
    "5 Report": ["Road_Damage_Detection_Report.pdf", "START_HERE.md"],
}
problems = []


def check(ok, text):
    print(f"  [{'OK' if ok else 'MISSING'}] {text}")
    if not ok:
        problems.append(text)


def main():
    print("Checking files")
    for part, names in FILES.items():
        gone = [n for n in names if not (ROOT / n).exists()]
        check(not gone, f"{part}: all files" if not gone else f"{part}: {', '.join(gone)}")

    print("Checking the dataset split")
    spec = importlib.util.spec_from_file_location("prepare_dataset", ROOT / "prepare_dataset.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    check(prep.verify(ROOT / "dataset"), "dataset counts and split")

    print("Checking the model on demo_photos")
    from PIL import Image
    sys.path.insert(0, str(ROOT / "deploy"))
    import app
    for name, want in EXPECTED.items():
        path = ROOT / "demo_photos" / f"{name}.jpg"
        if not path.exists():
            check(False, f"demo_photos/{name}.jpg")
            continue
        got = {d["name"] for d in app.run_model(Image.open(path).convert("RGB"), 0.25)}
        check(got == want, f"{name}: {', '.join(sorted(got)) or 'nothing found'}"
              + ("" if got == want else f" (expected {', '.join(sorted(want)) or 'nothing'})"))

    print("Checking the experiments")
    f = ROOT / "experiments" / "results.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    for key, text in (("leakage", "leakage check"), ("strict", "strict test and threshold"), ("baseline", "baseline")):
        check(key in r, text)
    good = [n for n, d in r.get("tuning", {}).items() if "mAP50" in d]
    check(len(good) >= 4, f"tuning: {len(good)} of 5 trials finished")
    runs = set()
    if (ROOT / "mlflow.db").exists():
        db = sqlite3.connect(f"file:{(ROOT / 'mlflow.db').as_posix()}?mode=ro", uri=True)
        runs = {x[0] for x in db.execute("select name from runs where status = 'FINISHED'")}
        db.close()
    check("baseline_3ep" in runs, "baseline recorded in MLflow")

    print("\n" + "=" * 60)
    if problems:
        print(f"NOT READY YET: {len(problems)} thing(s) left")
        for p in problems:
            print("  -", p)
    else:
        print("READY: code, model and experiments are complete.")
        print("Still to check by hand: final report and slides, team names, live demo.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
