#!/usr/bin/env python3
"""Run VLM benchmark for human motion intent classification."""

import argparse
import sys
from pathlib import Path

from benchmark.benchmark_config import BenchmarkConfig, generate_trials
from benchmark.runner import BenchmarkRunner
from benchmark.results_writer import write_results
from benchmark.skills_loader import load_skills


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run VLM benchmark for human motion intent classification."
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="Path to benchmark config JSON file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all trials without running inference, then exit.",
    )
    parser.add_argument(
        "--models",
        metavar="MODEL[,MODEL...]",
        help="Comma-separated list of model keys to run (overrides config).",
    )
    parser.add_argument(
        "--modes",
        metavar="MODE[,MODE...]",
        help="Comma-separated list of inference modes to run (overrides config).",
    )
    parser.add_argument(
        "--skill-configs",
        metavar="CFG[,CFG...]",
        help="Comma-separated list of skill image configs to run (overrides config).",
    )
    parser.add_argument(
        "--device",
        metavar="DEVICE",
        help="Device override: cpu or cuda (overrides config).",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help="Output directory override (overrides config).",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        return 1

    config = BenchmarkConfig.from_json(str(config_path))

    # ------------------------------------------------------------------
    # Apply CLI overrides
    # ------------------------------------------------------------------
    if args.models:
        config.models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.modes:
        config.inference_modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.skill_configs:
        config.skill_image_configs = [c.strip() for c in args.skill_configs.split(",") if c.strip()]

    if args.device:
        config.device = args.device

    if args.output_dir:
        config.output_dir = args.output_dir

    # ------------------------------------------------------------------
    # Print config summary
    # ------------------------------------------------------------------
    trials = generate_trials(config)
    skills = load_skills(
        config.skills_json,
        filter_names=config.skill_filter,
        active_only=True,
    )
    total_inferences = len(trials) * len(skills)

    print("=" * 60)
    print(f"Benchmark : {config.name}")
    if getattr(config, "description", None):
        print(f"Desc      : {config.description}")
    print(f"Models    : {len(config.models)}  -> {config.models}")
    print(f"Modes     : {len(config.inference_modes)}  -> {config.inference_modes}")
    print(f"Img cfgs  : {len(config.skill_image_configs)}  -> {config.skill_image_configs}")
    print(f"Reps      : {config.repetitions}")
    print(f"Skills    : {len(skills)}")
    print(f"Trials    : {len(trials)} combos  x  {len(skills)} skills  =  {total_inferences} inferences")
    print(f"Device    : {config.device}")
    print(f"Output    : {config.output_dir}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    runner = BenchmarkRunner(config)

    if args.dry_run:
        runner.run(dry_run=True)
        return 0

    results = runner.run()

    if not results:
        print("No results produced. Exiting.")
        return 0

    # Collect spatial pairs from skills for metrics
    spatial_pairs = []
    seen_pairs = set()
    for skill in skills:
        sp = skill.spatial_pair
        if sp:
            key = tuple(sorted((skill.name, sp)))
            if key not in seen_pairs:
                seen_pairs.add(key)
                spatial_pairs.append((skill.name, sp))

    skill_names = [s.name for s in skills]

    out_dir = write_results(
        results,
        config,
        skill_names,
        spatial_pairs,
        output_dir=config.output_dir,
    )

    # ------------------------------------------------------------------
    # Print summary stats
    # ------------------------------------------------------------------
    from benchmark.metrics import (
        compute_accuracy,
        summarize_by_axis,
        compute_latency_stats,
    )

    overall_acc = compute_accuracy(results)
    latency = compute_latency_stats(results)

    print()
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Overall accuracy : {overall_acc:.1%}  ({sum(r.correct for r in results)}/{len(results)})")
    print(f"Latency (mean)   : {latency['mean_ms']:.0f} ms")
    print(f"Latency (p95)    : {latency['p95_ms']:.0f} ms")

    print("\nBy model:")
    for group, stats in summarize_by_axis(results, "model_key").items():
        print(f"  {group:30s}  acc={stats['accuracy']:.1%}  n={stats['n_trials']}")

    print("\nBy inference mode:")
    for group, stats in summarize_by_axis(results, "inference_mode").items():
        print(f"  {group:30s}  acc={stats['accuracy']:.1%}  n={stats['n_trials']}")

    print("\nBy skill image config:")
    for group, stats in summarize_by_axis(results, "skill_image_config").items():
        print(f"  {group:30s}  acc={stats['accuracy']:.1%}  n={stats['n_trials']}")

    print(f"\nResults written to: {out_dir}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
