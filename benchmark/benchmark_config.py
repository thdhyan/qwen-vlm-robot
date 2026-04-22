"""Benchmark configuration dataclasses and trial generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from benchmark.model_registry import MODEL_MAP


@dataclass
class BenchmarkTrial:
    model_key: str
    inference_mode: str
    skill_image_config: str
    repetition_idx: int


@dataclass
class BenchmarkConfig:
    name: str
    description: str
    output_dir: str
    video_source: str
    depth_source: Optional[str]
    repetitions: int
    models: list[str]
    inference_modes: list[str]
    skill_image_configs: list[str]
    skills_json: str
    skill_filter: Optional[list[str]]
    device: str
    max_new_tokens: int = 32

    @classmethod
    def from_json(cls, path: str) -> "BenchmarkConfig":
        """Load a BenchmarkConfig from a JSON file and validate model keys."""
        with open(path, "r") as fh:
            data = json.load(fh)

        unknown = [m for m in data.get("models", []) if m not in MODEL_MAP]
        if unknown:
            raise ValueError(
                f"Unknown model key(s) in {path}: {unknown}. "
                f"Valid keys: {list(MODEL_MAP)}"
            )

        return cls(
            name=data["name"],
            description=data.get("description", ""),
            output_dir=data["output_dir"],
            video_source=data["video_source"],
            depth_source=data.get("depth_source"),
            repetitions=data["repetitions"],
            models=data["models"],
            inference_modes=data["inference_modes"],
            skill_image_configs=data["skill_image_configs"],
            skills_json=data["skills_json"],
            skill_filter=data.get("skill_filter"),
            device=data.get("device", "cuda"),
            max_new_tokens=data.get("max_new_tokens", 32),
        )


def generate_trials(config: BenchmarkConfig) -> list[BenchmarkTrial]:
    """Generate the cross-product of models × inference_modes × skill_image_configs × repetitions."""
    trials: list[BenchmarkTrial] = []
    for model_key in config.models:
        for mode in config.inference_modes:
            for skill_cfg in config.skill_image_configs:
                for rep in range(config.repetitions):
                    trials.append(
                        BenchmarkTrial(
                            model_key=model_key,
                            inference_mode=mode,
                            skill_image_config=skill_cfg,
                            repetition_idx=rep,
                        )
                    )
    return trials
