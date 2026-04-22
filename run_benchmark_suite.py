#!/usr/bin/env python3
"""Run run_video_timeline across multiple models and aggregate accuracy.

Each model is launched as a separate Python subprocess so GPU memory is
freed between runs. After all runs complete, per-mode accuracy is gathered
from each summary.json and printed/saved as a comparison table.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


DEFAULT_MODELS = ["gemma4-e2b", "gemma4-e4b", "qwen3-4b", "qwen3-8b"]
DEFAULT_MODES = ["rgb_5f_5hz", "rgb_15f_30hz", "yolo_pose_15f_30hz", "yolo_both", "text_only"]


def run_one(
    python_bin: str, model: str, video: Path, annotations: Path,
    out_dir: Path, modes: list[str], device: str, max_new_tokens: int,
    ref_source: str = "ai_generated",
) -> int:
    cmd = [
        python_bin, "run_video_timeline.py",
        "--video", str(video),
        "--model", model,
        "--device", device,
        "--annotations", str(annotations),
        "--modes", ",".join(modes),
        "--output-dir", str(out_dir),
        "--max-new-tokens", str(max_new_tokens),
        "--ref-source", ref_source,
    ]
    print(f"\n[suite] running {model}\n[suite] cmd: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    return proc.returncode


def aggregate(suite_dir: Path, models: list[str], modes: list[str]) -> dict:
    """Read per-model summary.json files and build a {model: {mode: acc}} table."""
    table: dict[str, dict[str, float | None]] = {}
    n_labeled: int | None = None
    for model in models:
        sumfile = suite_dir / model / "summary.json"
        per_mode: dict[str, float | None] = {m: None for m in modes}
        if sumfile.exists():
            data = json.loads(sumfile.read_text())
            n_labeled = data.get("n_annotated_windows", n_labeled)
            for m in modes:
                met = (data.get("per_mode_accuracy") or {}).get(m) or {}
                if met.get("n_labeled"):
                    per_mode[m] = met["accuracy"]
        table[model] = per_mode
    return {"n_labeled": n_labeled, "table": table}


def render_markdown_table(models: list[str], modes: list[str], table: dict[str, dict]) -> str:
    headers = ["model"] + modes
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for m in models:
        row = [m]
        for mode in modes:
            v = table[m].get(mode)
            row.append("--" if v is None else f"{v:.1%}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_csv(models: list[str], modes: list[str], table: dict[str, dict]) -> str:
    lines = ["model," + ",".join(modes)]
    for m in models:
        row = [m]
        for mode in modes:
            v = table[m].get(mode)
            row.append("" if v is None else f"{v:.4f}")
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


def cross_tab(dirs: list[Path], models: list[str], modes: list[str]) -> int:
    """Combine multiple suite dirs into one (model) x (mode x ref_source) table.

    Each dir must already contain per-model summary.json files. ref_source is
    read from each summary.json.
    """
    col_labels: list[str] = []
    # {model: {col_label: acc}}
    table: dict[str, dict[str, float | None]] = {m: {} for m in models}
    suite_meta: list[dict] = []
    n_labeled: int | None = None

    for d in dirs:
        if not d.exists():
            print(f"[cross-tab] WARNING: missing dir {d}")
            continue
        # Infer ref_source from first summary.json
        ref_src = None
        for model in models:
            sf = d / model / "summary.json"
            if sf.exists():
                data = json.loads(sf.read_text())
                ref_src = data.get("ref_source")
                n_labeled = data.get("n_annotated_windows", n_labeled)
                if ref_src is not None:
                    break
        suite_meta.append({"dir": str(d), "ref_source": ref_src})

        for mode in modes:
            label = f"{mode}/{ref_src or d.name}"
            col_labels.append(label)
            for model in models:
                sf = d / model / "summary.json"
                acc: float | None = None
                if sf.exists():
                    data = json.loads(sf.read_text())
                    met = (data.get("per_mode_accuracy") or {}).get(mode) or {}
                    if met.get("n_labeled"):
                        acc = met["accuracy"]
                table[model][label] = acc

    headers = ["model"] + col_labels
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for model in models:
        row = [model]
        for label in col_labels:
            v = table[model].get(label)
            row.append("--" if v is None else f"{v:.1%}")
        lines.append("| " + " | ".join(row) + " |")
    md = "\n".join(lines)

    csv_lines = ["model," + ",".join(col_labels)]
    for model in models:
        row = [model]
        for label in col_labels:
            v = table[model].get(label)
            row.append("" if v is None else f"{v:.4f}")
        csv_lines.append(",".join(row))

    out_dir = Path("benchmark_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_ref_source.md").write_text(
        f"# Reference-source ablation: (model) x (mode x ref_source)\n\n"
        f"suites: {[s['dir'] for s in suite_meta]}\n\n"
        f"labeled windows: {n_labeled}\n\n"
        + md + "\n"
    )
    (out_dir / "ablation_ref_source.csv").write_text("\n".join(csv_lines) + "\n")
    print("\n" + "=" * 60)
    print(f"CROSS-TAB ({n_labeled} labeled windows)")
    print("=" * 60)
    print(md)
    print(f"\n[cross-tab] wrote: {out_dir}/ablation_ref_source.{{md,csv}}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video")
    p.add_argument("--annotations")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--ref-source", default="ai_generated",
                   choices=["none", "ai_generated", "real", "real_video"],
                   help="Reference source for every run in this suite.")
    p.add_argument("--compare-dirs", default=None,
                   help="Comma-separated list of suite dirs to cross-tab into "
                        "one markdown/csv table of (model) x (mode x ref_source). "
                        "When set, skip running and just aggregate.")
    args = p.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.compare_dirs:
        dirs = [Path(d).resolve() for d in args.compare_dirs.split(",") if d.strip()]
        return cross_tab(dirs, models, modes)

    if not args.video or not args.annotations:
        print("ERROR: --video and --annotations required (or use --compare-dirs)", file=sys.stderr)
        return 1
    video = Path(args.video).resolve()
    ann = Path(args.annotations).resolve()
    if not video.exists():
        print(f"ERROR: video not found: {video}", file=sys.stderr)
        return 1
    if not ann.exists():
        print(f"ERROR: annotations not found: {ann}", file=sys.stderr)
        return 1

    if args.output_dir:
        suite_dir = Path(args.output_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suite_dir = Path("benchmark_results") / f"suite_{ts}"
    suite_dir.mkdir(parents=True, exist_ok=True)

    print(f"[suite] video={video}")
    print(f"[suite] annotations={ann}")
    print(f"[suite] models={models}")
    print(f"[suite] modes={modes}")
    print(f"[suite] output={suite_dir}")

    failures: list[str] = []
    for model in models:
        out_dir = suite_dir / model
        if (out_dir / "summary.json").exists():
            print(f"[suite] {model}: summary.json exists, skipping rerun")
            continue
        rc = run_one(args.python_bin, model, video, ann, out_dir, modes,
                     args.device, args.max_new_tokens, ref_source=args.ref_source)
        if rc != 0:
            print(f"[suite] {model} FAILED rc={rc}")
            failures.append(model)
            if not args.continue_on_error:
                break

    agg = aggregate(suite_dir, models, modes)
    md = render_markdown_table(models, modes, agg["table"])
    csv = render_csv(models, modes, agg["table"])

    (suite_dir / "comparison.md").write_text(
        f"# Model x Inference Mode Accuracy\n\n"
        f"video: `{video}`\n\n"
        f"annotations: `{ann}` ({agg['n_labeled']} labeled windows)\n\n"
        + md + "\n"
    )
    (suite_dir / "comparison.csv").write_text(csv)
    (suite_dir / "comparison.json").write_text(json.dumps({
        "video": str(video),
        "annotations": str(ann),
        "n_labeled": agg["n_labeled"],
        "models": models,
        "modes": modes,
        "table": agg["table"],
        "failures": failures,
    }, indent=2))

    print("\n" + "=" * 60)
    print(f"COMPARISON ({agg['n_labeled']} labeled windows)")
    print("=" * 60)
    print(md)
    if failures:
        print(f"\n[suite] FAILED: {failures}")

    print(f"\n[suite] wrote: {suite_dir}/comparison.{{md,csv,json}}")
    return 1 if failures and not args.continue_on_error else 0


if __name__ == "__main__":
    sys.exit(main())
