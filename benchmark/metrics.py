"""Benchmark metrics: accuracy, confusion matrix, spatial accuracy, latency."""

from dataclasses import dataclass
import numpy as np
from collections import defaultdict


@dataclass
class TrialResult:
    trial_id: int
    model_key: str
    inference_mode: str
    skill_image_config: str
    ground_truth_skill: str
    predicted_skill: str
    raw_response: str
    correct: bool
    latency_ms: float
    repetition_idx: int
    timestamp: str


def compute_accuracy(results: list) -> float:
    """Compute overall accuracy as correct / total."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results)


def compute_confusion_matrix(results: list, skills: list) -> tuple:
    """
    Compute confusion matrix over provided skill labels.

    Returns (matrix, labels) where matrix[i][j] is the count of trials
    where ground_truth == labels[i] and predicted == labels[j].
    """
    labels = list(skills)
    idx = {s: i for i, s in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n), dtype=int)

    for r in results:
        gt = r.ground_truth_skill
        pred = r.predicted_skill
        if gt in idx and pred in idx:
            matrix[idx[gt]][idx[pred]] += 1

    return matrix, labels


def compute_spatial_accuracy(results: list, spatial_pairs: list) -> dict:
    """
    For each (a, b) spatial pair, filter results where ground_truth is
    either member and compute accuracy.

    Returns:
        {
            "overall": float,
            "pairs": {
                "{a}_vs_{b}": {"accuracy": float, "n_trials": int},
                ...
            }
        }
    """
    pairs_out = {}
    all_spatial_results = []

    for a, b in spatial_pairs:
        pair_results = [r for r in results if r.ground_truth_skill in (a, b)]
        all_spatial_results.extend(pair_results)
        n = len(pair_results)
        acc = compute_accuracy(pair_results) if n > 0 else 0.0
        pairs_out[f"{a}_vs_{b}"] = {"accuracy": acc, "n_trials": n}

    # Deduplicate for overall (a trial may appear in multiple pairs)
    seen_ids = set()
    unique_spatial = []
    for r in all_spatial_results:
        if r.trial_id not in seen_ids:
            seen_ids.add(r.trial_id)
            unique_spatial.append(r)

    overall = compute_accuracy(unique_spatial) if unique_spatial else 0.0

    return {"overall": overall, "pairs": pairs_out}


def compute_latency_stats(results: list) -> dict:
    """Return mean, median, p95, p99 latency statistics in milliseconds."""
    if not results:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

    latencies = np.array([r.latency_ms for r in results], dtype=float)
    return {
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }


def summarize_by_axis(results: list, axis: str) -> dict:
    """
    Group results by axis field (model_key, inference_mode, or skill_image_config).

    Returns:
        {group_value: {"accuracy": float, "n_trials": int, "mean_latency_ms": float}}
    """
    if axis not in ("model_key", "inference_mode", "skill_image_config"):
        raise ValueError(f"Unknown axis: {axis!r}. Must be one of model_key, inference_mode, skill_image_config.")

    groups = defaultdict(list)
    for r in results:
        groups[getattr(r, axis)].append(r)

    summary = {}
    for group_val, group_results in groups.items():
        latencies = [r.latency_ms for r in group_results]
        summary[group_val] = {
            "accuracy": compute_accuracy(group_results),
            "n_trials": len(group_results),
            "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        }

    return summary
