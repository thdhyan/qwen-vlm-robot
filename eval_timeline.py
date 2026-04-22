#!/usr/bin/env python3
"""Score existing timeline_<mode>.json files against manual annotations.

Usage:
  python eval_timeline.py --annotations path/to/*.annotations.json \
                          --results-dir benchmark_results/timeline_<ts>/

Emits per-mode accuracy, per-skill accuracy, and a confusion matrix, printed
to stdout and written as eval_report.json inside the results dir.
"""

import argparse
import json
import sys
from pathlib import Path


def load_annotations(path: Path) -> dict[int, str]:
    data = json.loads(path.read_text())
    out: dict[int, str] = {}
    for row in data.get("annotations", []):
        label = row.get("label")
        if label:
            out[int(row["window_idx"])] = label
    return out


def score_mode(predictions: list[dict], ann: dict[int, str], skills: list[str]) -> dict:
    matched = []
    for p in predictions:
        gt = ann.get(int(p["window_idx"]))
        if gt is None:
            continue
        matched.append((gt, p["predicted_skill"]))

    n = len(matched)
    if n == 0:
        return {"n_labeled": 0}

    correct = sum(1 for gt, pr in matched if gt == pr)
    by_skill = {s: {"n": 0, "correct": 0} for s in skills}
    confusion = {s: {t: 0 for t in skills} for s in skills}
    for gt, pr in matched:
        if gt in by_skill:
            by_skill[gt]["n"] += 1
            if gt == pr:
                by_skill[gt]["correct"] += 1
        if gt in confusion and pr in confusion[gt]:
            confusion[gt][pr] += 1

    return {
        "n_labeled": n,
        "n_correct": correct,
        "accuracy": round(correct / n, 4),
        "per_skill": {
            s: {
                "n": v["n"],
                "correct": v["correct"],
                "accuracy": round(v["correct"] / v["n"], 4) if v["n"] else None,
            }
            for s, v in by_skill.items()
        },
        "confusion": confusion,
    }


def print_confusion(title: str, confusion: dict[str, dict[str, int]]) -> None:
    skills = list(confusion.keys())
    col_w = max(14, max((len(s) for s in skills), default=0) + 2)
    print(f"\n  {title}")
    header = " " * col_w + "".join(f"{s[:col_w-1]:>{col_w}}" for s in skills)
    print("  " + header)
    for gt in skills:
        row = f"{gt:<{col_w}}" + "".join(f"{confusion[gt][pr]:>{col_w}d}" for pr in skills)
        print("  " + row)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True)
    p.add_argument("--results-dir", required=True,
                   help="Directory containing timeline_<mode>.json files")
    p.add_argument("--out", default=None, help="Report JSON (default: <results-dir>/eval_report.json)")
    args = p.parse_args()

    ann_path = Path(args.annotations).resolve()
    results_dir = Path(args.results_dir).resolve()
    out_path = Path(args.out).resolve() if args.out else (results_dir / "eval_report.json")

    if not ann_path.exists():
        print(f"ERROR: annotations not found: {ann_path}", file=sys.stderr)
        return 1
    if not results_dir.is_dir():
        print(f"ERROR: results dir not found: {results_dir}", file=sys.stderr)
        return 1

    ann = load_annotations(ann_path)
    if not ann:
        print("ERROR: no labeled annotations in JSON", file=sys.stderr)
        return 1

    mode_files = sorted(results_dir.glob("timeline_*.json"))
    if not mode_files:
        print(f"ERROR: no timeline_*.json files in {results_dir}", file=sys.stderr)
        return 1

    print(f"[eval] annotations={ann_path.name}  ({len(ann)} labeled)")
    print(f"[eval] results={results_dir.name}")
    print(f"[eval] modes found: {len(mode_files)}")

    report = {
        "annotations": str(ann_path),
        "results_dir": str(results_dir),
        "n_annotated_windows": len(ann),
        "modes": {},
    }

    model_key = None
    skills: list[str] = []

    print("\n" + "=" * 60)
    print(f"{'mode':<24s} {'acc':>8s} {'n':>6s}")
    print("=" * 60)

    for mode_file in mode_files:
        data = json.loads(mode_file.read_text())
        mode = data.get("mode", mode_file.stem.replace("timeline_", ""))
        model_key = model_key or data.get("model")
        skills = data.get("skills", skills)
        preds = data.get("predictions", [])
        metrics = score_mode(preds, ann, skills)
        report["modes"][mode] = metrics

        n = metrics.get("n_labeled", 0)
        if n == 0:
            print(f"{mode:<24s} {'--':>8s} {0:>6d}")
            continue
        acc = metrics["accuracy"]
        print(f"{mode:<24s} {acc:>8.1%} {n:>6d}")

    # Per-skill + confusion for each mode
    for mode, m in report["modes"].items():
        if not m.get("n_labeled"):
            continue
        print("\n" + "-" * 60)
        print(f"mode: {mode}   overall={m['accuracy']:.1%} ({m['n_correct']}/{m['n_labeled']})")
        print("  per-skill:")
        for s, v in m["per_skill"].items():
            if v["n"] == 0:
                print(f"    {s:<20s}  n=0")
                continue
            print(f"    {s:<20s}  acc={v['accuracy']:.1%}  ({v['correct']}/{v['n']})")
        print_confusion("confusion (rows=ground truth, cols=prediction):", m["confusion"])

    report["model"] = model_key
    report["skills"] = skills
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[eval] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
