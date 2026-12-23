"""Monitoring and drift report built from deploy/logs/predictions.csv.

Run from the 'final project' folder:
    python deploy/monitor.py
    python deploy/monitor.py --reference test      (which source is the "normal" one)
Output: monitoring/monitoring_report.md + plots in monitoring/
"""
import argparse
import ast
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
MIN_IMAGES = 20  # below this, a comparison is too noisy to call drift
# Starting alert rules. They are our own choices, not standards: tune them with more data.
RULES = {"conf_drop": 0.10, "no_detection_gap": 0.20, "class_share_gap": 0.15, "size_ratio": 2.0}

p = argparse.ArgumentParser()
p.add_argument("--logs", type=Path, default=Path("deploy/logs/predictions.csv"))
p.add_argument("--review-dir", type=Path, default=Path("deploy/review_queue"))
p.add_argument("--out", type=Path, default=Path("monitoring"))
p.add_argument("--reference", default="test", help="source tag treated as normal traffic")
args = p.parse_args()

if not args.logs.exists():
    raise SystemExit(f"No log file at {args.logs}. Run from 'final project' and upload images first.")

by_source = defaultdict(list)
with open(args.logs, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        name = row["filename"]
        source = name.split("__")[0] if "__" in name else "untagged"
        row["counts"] = ast.literal_eval(row["class_counts"]) if row["class_counts"] else {}
        by_source[source].append(row)


def summarize(rows):
    n = len(rows)
    tops = [float(r["max_conf"]) for r in rows if r["max_conf"]]
    classes = Counter()
    for r in rows:
        classes.update(r["counts"])
    total = sum(classes.values())
    return {
        "n": n,
        "latency_median": statistics.median(float(r["latency_ms"]) for r in rows),
        "top_conf_mean": statistics.mean(tops) if tops else None,
        "no_detection_rate": sum(r["detections"] == "0" for r in rows) / n,
        "detections_per_image": sum(int(r["detections"]) for r in rows) / n,
        "review_rate": sum(r["needs_review"] == "True" for r in rows) / n,
        "width_median": statistics.median(int(r["width"]) for r in rows),
        "class_share": {c: classes[c] / total if total else 0.0 for c in NAMES},
        "tops": tops,
    }


stats = {s: summarize(rows) for s, rows in by_source.items()}
ref = stats.get(args.reference)

alerts = []
if ref is None:
    alerts.append(f"Reference source '{args.reference}' not found in the log; no drift comparison.")
elif ref["n"] < MIN_IMAGES:
    alerts.append(f"Reference has only {ref['n']} images (< {MIN_IMAGES}); drift checks are unreliable.")
else:
    for s, st in stats.items():
        if s == args.reference:
            continue
        if st["n"] < MIN_IMAGES:
            alerts.append(f"[{s}] only {st['n']} images (< {MIN_IMAGES}): too few to judge drift.")
            continue
        if st["top_conf_mean"] is not None and ref["top_conf_mean"] is not None \
                and ref["top_conf_mean"] - st["top_conf_mean"] > RULES["conf_drop"]:
            alerts.append(f"[{s}] mean top confidence {st['top_conf_mean']:.2f} vs "
                          f"{ref['top_conf_mean']:.2f} in reference (drop > {RULES['conf_drop']}).")
        if abs(st["no_detection_rate"] - ref["no_detection_rate"]) > RULES["no_detection_gap"]:
            alerts.append(f"[{s}] images with no detections: {st['no_detection_rate']:.0%} vs "
                          f"{ref['no_detection_rate']:.0%} in reference.")
        for c in NAMES:
            gap = st["class_share"][c] - ref["class_share"][c]
            if abs(gap) > RULES["class_share_gap"]:
                alerts.append(f"[{s}] share of {c}: {st['class_share'][c]:.0%} vs "
                              f"{ref['class_share'][c]:.0%} in reference.")
        ratio = max(st["width_median"], ref["width_median"]) / max(1, min(st["width_median"], ref["width_median"]))
        if ratio > RULES["size_ratio"]:
            alerts.append(f"[{s}] median image width {st['width_median']:.0f}px vs "
                          f"{ref['width_median']:.0f}px in reference (input-size shift).")

args.out.mkdir(exist_ok=True)

# plots
fig, ax = plt.subplots(figsize=(8, 4.5))
for s, st in stats.items():
    if st["tops"]:
        ax.hist(st["tops"], bins=10, range=(0, 1), alpha=0.5, label=f"{s} (n={st['n']})")
ax.axvline(0.40, color="red", linestyle="--", label="review threshold 0.40")
ax.set_xlabel("Top confidence per image")
ax.set_ylabel("Images")
ax.legend()
fig.tight_layout()
fig.savefig(args.out / "confidence_by_source.png", dpi=120)

fig, ax = plt.subplots(figsize=(8, 4.5))
width = 0.8 / max(1, len(stats))
for i, (s, st) in enumerate(stats.items()):
    ax.bar([k + i * width for k in range(len(NAMES))], [st["class_share"][c] for c in NAMES],
           width, label=s)
ax.set_xticks([k + 0.4 - width / 2 for k in range(len(NAMES))])
ax.set_xticklabels(NAMES, rotation=15)
ax.set_ylabel("Share of detections")
ax.legend()
fig.tight_layout()
fig.savefig(args.out / "class_mix_by_source.png", dpi=120)

# markdown report
review_files = len(list(args.review_dir.glob("*.jpg"))) if args.review_dir.exists() else 0
lines = ["# Monitoring report", "",
         f"Source: `{args.logs}`. Total predictions: {sum(s['n'] for s in stats.values())}.", "",
         "## Per source", "",
         "| Source | Images | Median latency (ms) | Mean top conf | No detections | Detections/image | Flagged for review | Median width (px) |",
         "|---|---|---|---|---|---|---|---|"]
for s, st in stats.items():
    conf = f"{st['top_conf_mean']:.2f}" if st["top_conf_mean"] is not None else "-"
    lines.append(f"| {s} | {st['n']} | {st['latency_median']:.1f} | {conf} | "
                 f"{st['no_detection_rate']:.0%} | {st['detections_per_image']:.2f} | "
                 f"{st['review_rate']:.0%} | {st['width_median']:.0f} |")
lines += ["", "## Class mix (share of detections)", "",
          "| Source | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
for s, st in stats.items():
    lines.append(f"| {s} | " + " | ".join(f"{st['class_share'][c]:.0%}" for c in NAMES) + " |")
lines += ["", f"## Drift alerts (reference = `{args.reference}`)", ""]
lines += [f"- {a}" for a in alerts] if alerts else ["- No alert triggered."]
lines += ["", "## Review queue", "",
          f"{review_files} images are waiting in `{args.review_dir}` for a person to label them.", "",
          "## Limits", "",
          f"- Alert rules are starting values chosen by us ({RULES}); they are not validated.",
          f"- Groups with fewer than {MIN_IMAGES} images are not compared.",
          "- The log has no ground truth, so it shows how the model behaves, not how accurate it is.", ""]
(args.out / "monitoring_report.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nSaved to {args.out}/")
