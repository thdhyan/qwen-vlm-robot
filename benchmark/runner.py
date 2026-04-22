"""Main benchmark runner: iterates model x mode x skill_config cross-product."""

import time
import torch
from datetime import datetime
from pathlib import Path

from benchmark.benchmark_config import BenchmarkConfig, generate_trials
from benchmark.metrics import TrialResult
from benchmark.model_registry import load_model
from benchmark.skills_loader import load_skills, get_reference_images, get_active_skill_names
from benchmark.prompt_builder import InferenceMode, build_prompt, build_messages
from benchmark.inference_modes import prepare_frames


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results: list[TrialResult] = []

        skills_json = config.skills_json
        filter_names = config.skill_filter
        self.skills = load_skills(skills_json, filter_names=filter_names, active_only=True)
        self.skill_names = [s.name for s in self.skills]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, dry_run: bool = False) -> list[TrialResult]:
        """Main benchmark loop.

        If dry_run is True, all trials are printed and an empty list is returned.
        Otherwise, runs inference for every trial and returns TrialResult list.
        """
        config = self.config
        trials = generate_trials(config)
        total_trials = len(trials) * len(self.skills)

        if dry_run:
            print(f"[DRY RUN] {len(trials)} trial combos x {len(self.skills)} skills = {total_trials} inferences")
            for t in trials:
                print(
                    f"  model={t.model_key}  mode={t.inference_mode}"
                    f"  img_cfg={t.skill_image_config}  rep={t.repetition_idx}"
                )
            return []

        # Determine whether any YOLO mode is needed
        yolo_modes = {InferenceMode.YOLO_POSE_15F_30HZ, InferenceMode.YOLO_TEXT_RGB, InferenceMode.YOLO_BOTH}
        needs_yolo = any(InferenceMode(m) in yolo_modes for m in config.inference_modes)

        yolo_estimator = None
        if needs_yolo:
            try:
                from benchmark.yolo_pose import YoloPoseEstimator
                yolo_estimator = YoloPoseEstimator(device=config.device)
                print(f"[runner] YOLO estimator loaded.")
            except Exception as exc:
                print(f"[runner] WARNING: Could not load YOLO estimator: {exc}")

        processor = None
        model = None
        current_model_key = None

        trial_num = 0

        for trial in trials:
            # ---- Model loading / caching --------------------------------
            if trial.model_key != current_model_key:
                if model is not None:
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                print(f"[runner] Loading model: {trial.model_key} on {config.device}")
                processor, model = load_model(trial.model_key, device=config.device)
                current_model_key = trial.model_key

            mode = InferenceMode(trial.inference_mode)

            # ---- Prepare frames once per trial --------------------------
            start_frame = trial.repetition_idx * 30
            frames, frame_meta = prepare_frames(
                mode,
                config.video_source,
                depth_source=getattr(config, "depth_source", None),
                yolo_estimator=yolo_estimator,
                start_frame=start_frame,
            )

            # ---- Per-skill inference ------------------------------------
            for skill in self.skills:
                trial_num += 1

                ref_images = get_reference_images(
                    skill,
                    trial.skill_image_config,
                    skills_root=str(Path(config.skills_json).parent),
                )

                # Build prompt — frames passed via extra_context
                extra_context = {"frames": frames, **frame_meta}
                content = build_prompt(
                    self.skill_names,
                    mode,
                    ref_images,
                    extra_context=extra_context,
                )
                messages = build_messages(content)

                raw_response, latency_ms = self._run_inference(
                    processor, model, messages, config.max_new_tokens
                )

                predicted = self._match_skill(raw_response, self.skill_names)
                correct = predicted == skill.name

                result = TrialResult(
                    trial_id=trial_num,
                    model_key=trial.model_key,
                    inference_mode=trial.inference_mode,
                    skill_image_config=trial.skill_image_config,
                    ground_truth_skill=skill.name,
                    predicted_skill=predicted,
                    raw_response=raw_response,
                    correct=correct,
                    latency_ms=latency_ms,
                    repetition_idx=trial.repetition_idx,
                    timestamp=datetime.now().isoformat(),
                )
                self.results.append(result)

                print(
                    f"[{trial_num}/{total_trials}] model={trial.model_key}"
                    f" mode={trial.inference_mode}"
                    f" config={trial.skill_image_config}"
                    f" skill={skill.name}"
                    f" -> {predicted}"
                    f" ({latency_ms:.0f}ms)"
                    + (" OK" if correct else " WRONG")
                )

        return self.results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_inference(self, processor, model, messages: list, max_new_tokens: int) -> tuple:
        """Run a single VLM inference round.

        Returns (raw_response: str, latency_ms: float).
        """
        t0 = time.perf_counter()

        text_input = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Collect all images from message content for vision models
        images = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        img = item.get("image")
                        if img is not None:
                            images.append(img)

        if images:
            inputs = processor(
                text=[text_input],
                images=images,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
        else:
            inputs = processor(
                text=[text_input],
                return_tensors="pt",
                padding=True,
            ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        # Decode only the newly generated tokens
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, input_len:]
        raw_response = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return raw_response, latency_ms

    def _match_skill(self, response: str, skills: list) -> str:
        """Match VLM response to a skill name.

        Priority:
          1. Exact match (case-insensitive)
          2. Substring match (longest skill name first to avoid false short matches)
          3. Fallback: "standing still"
        """
        response_lower = response.lower().strip()

        # Exact match
        for skill in skills:
            if skill.lower() == response_lower:
                return skill

        # Substring match — prefer longest skill name
        for skill in sorted(skills, key=len, reverse=True):
            if skill.lower() in response_lower:
                return skill

        return "standing still"
