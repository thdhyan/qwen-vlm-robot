"""Write benchmark results to JSON and CSV files."""

import json
import csv
import os
from pathlib import Path
from datetime import datetime

from benchmark.metrics import (
    TrialResult,
    compute_accuracy,
    compute_confusion_matrix,
    compute_spatial_accuracy,
    compute_latency_stats,
    summarize_by_axis,
)
from benchmark.benchmark_config import BenchmarkConfig


def write_results(
    results: list,
    config: BenchmarkConfig,
    skills: list,
    spatial_pairs: list,
    output_dir: str,
) -> Path:
    """
    Write benchmark results to a timestamped subfolder inside output_dir.

    Creates:
      <output_dir>/<timestamp>/results_raw.json
      <output_dir>/<timestamp>/summary.json
      <output_dir>/<timestamp>/confusion_matrices/{model}_{mode}.csv

    Returns the Path of the timestamped subfolder.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. results_raw.json
    # ------------------------------------------------------------------
    raw_records = [vars(r) for r in results]
    raw_payload = {
        "benchmark_name": config.name,
        "config": _config_to_dict(config),
        "results": raw_records,
    }
    _write_json(run_dir / "results_raw.json", raw_payload)

    # ------------------------------------------------------------------
    # 2. summary.json
    # ------------------------------------------------------------------
    summary = {
        "overall_accuracy": compute_accuracy(results),
        "n_trials": len(results),
        "by_model": summarize_by_axis(results, "model_key"),
        "by_mode": summarize_by_axis(results, "inference_mode"),
        "by_skill_config": summarize_by_axis(results, "skill_image_config"),
        "spatial_accuracy": compute_spatial_accuracy(results, spatial_pairs),
        "latency_stats": compute_latency_stats(results),
    }
    _write_json(run_dir / "summary.json", summary)

    # ------------------------------------------------------------------
    # 3. confusion_matrices/ — one CSV per (model, mode) combo
    # ------------------------------------------------------------------
    cm_dir = run_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)

    # Collect unique (model_key, inference_mode) combos
    combos = sorted({(r.model_key, r.inference_mode) for r in results})
    for model_key, inference_mode in combos:
        subset = [
            r for r in results
            if r.model_key == model_key and r.inference_mode == inference_mode
        ]
        matrix, labels = compute_confusion_matrix(subset, skills)

        safe_model = _safe_filename(model_key)
        safe_mode = _safe_filename(inference_mode)
        csv_path = cm_dir / f"{safe_model}_{safe_mode}.csv"

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Header row: empty corner cell + skill labels
            writer.writerow([""] + labels)
            for i, label in enumerate(labels):
                writer.writerow([label] + list(matrix[i]))

    return run_dir


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, data) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _json_default(obj):
    """Fallback serializer for numpy types and other non-JSON-native objects."""
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _safe_filename(s: str) -> str:
    """Replace characters that are unsafe in filenames with underscores."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def _config_to_dict(config: BenchmarkConfig) -> dict:
    """Convert BenchmarkConfig to a plain dict for JSON serialisation."""
    try:
        import dataclasses
        return dataclasses.asdict(config)
    except Exception:
        return {k: str(v) for k, v in vars(config).items()}
