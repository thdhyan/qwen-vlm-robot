#!/usr/bin/env python3
"""
Vision Language Model (VLM) skill classifier using Qwen/Gemma.

Pipeline:
1. Frame capture @ sample_rate FPS
2. Build dynamic prompt with skill list
3. Query VLM (Qwen-VL or Gemma-2-Vision) with prompt
4. Parse VLM response for skill confidence scores
5. Ranked skill predictions
"""

import cv2
import numpy as np
import json
import re
from dataclasses import dataclass
from typing import Callable, Optional
import time
from pathlib import Path

try:
    import torch
    from transformers import (
        AutoProcessor,
        AutoModelForVision2Seq,
        Qwen2_5_VLImageProcessor,
    )
except ImportError as e:
    print(f"Warning: transformers/torch not installed. Install: pip install transformers torch")
    print(f"Error: {e}")


@dataclass
class SkillMatch:
    skill_name: str
    confidence: float
    embedding: np.ndarray | None = None


@dataclass
class FrameData:
    timestamp: float
    frame: np.ndarray
    camera_info: dict | None = None


class QwenGemmaPromptClassifier:
    """
    Uses Qwen-VL or Gemma-2-Vision to classify skills via natural language prompts.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        sample_rate: int = 5,
        device: str = "cpu",
        max_tokens: int = 256,
    ):
        """
        Args:
            model_name: HuggingFace model ID
                - "Qwen/Qwen2.5-VL-7B-Instruct" (recommended)
                - "google/gemma-2-9b-it" (alternative)
            sample_rate: FPS for frame capture
            device: "cpu" or "cuda"
            max_tokens: Max tokens in VLM response
        """
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.device = device
        self.max_tokens = max_tokens
        self.last_capture_time: float | None = None

        self._load_vlm()
        self.skill_list = []

    def _load_vlm(self):
        """Load Vision Language Model."""
        try:
            print(f"Loading {self.model_name}...")
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                device_map=self.device,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True,
            )
            self.model.eval()
            print(f"✓ {self.model_name} loaded")
        except Exception as e:
            print(f"Error loading VLM: {e}")
            self.model = None
            self.processor = None

    def _build_skill_prompt(self, skills: list[str]) -> str:
        """
        Build a structured prompt asking VLM to classify skills.

        Args:
            skills: List of skill names

        Returns:
            Formatted prompt string
        """
        skills_str = ", ".join(skills)
        prompt = f"""Analyze this image and classify which skill(s) the person is performing.

Available skills: {skills_str}

For each skill, provide a confidence score from 0.0 to 1.0.
Format your response as JSON like this:
{{"skills": {{"skill_name": 0.8, "another_skill": 0.3}}}}

Only include skills with confidence > 0.1. Be strict in your assessment."""

        return prompt

    def set_skills(self, skills: list[str]):
        """Cache skill list for this session."""
        self.skill_list = skills
        print(f"Set {len(skills)} skills for classification")

    def get_frame(self, cap_fn: Callable, camera_info_fn: Optional[Callable] = None) -> FrameData:
        """Capture frame @ sample_rate FPS."""
        if self.last_capture_time is None:
            self.last_capture_time = time.monotonic()

        now = time.monotonic()
        elapsed = now - self.last_capture_time

        if elapsed < 1.0 / self.sample_rate:
            time.sleep(1.0 / self.sample_rate - elapsed)

        frame = cap_fn()
        self.last_capture_time = time.monotonic()

        if camera_info_fn:
            return FrameData(
                timestamp=now,
                frame=frame,
                camera_info=camera_info_fn(),
            )
        return FrameData(timestamp=now, frame=frame)

    def _query_vlm(self, frame: np.ndarray, prompt: str) -> str:
        """
        Query VLM with frame and prompt.

        Args:
            frame: RGB frame [H, W, 3]
            prompt: Text prompt

        Returns:
            VLM response text
        """
        if self.model is None:
            return "{}"

        try:
            with torch.no_grad():
                # Prepare inputs
                inputs = self.processor(
                    text=prompt,
                    images=frame,
                    return_tensors="pt",
                ).to(self.device)

                # Generate response
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                )

                response = self.processor.decode(outputs[0], skip_special_tokens=True)
            return response
        except Exception as e:
            print(f"Error querying VLM: {e}")
            return "{}"

    def _parse_vlm_response(self, response: str) -> dict:
        """
        Parse VLM response to extract skill confidence scores.

        Args:
            response: VLM text response

        Returns:
            Dict mapping skill_name -> confidence
        """
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                data = json.loads(json_str)

                # Handle nested "skills" key
                if "skills" in data and isinstance(data["skills"], dict):
                    return data["skills"]
                return data
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"Error parsing VLM response: {e}")

        return {}

    def predict_skills(
        self,
        frame: np.ndarray,
        skill_list: list[str],
    ) -> list[SkillMatch]:
        """
        Predict skills using VLM prompt-based classification.

        Args:
            frame: RGB frame
            skill_list: List of skill names to classify

        Returns:
            Sorted list of SkillMatch
        """
        if not skill_list or self.model is None:
            return []

        # Build prompt
        prompt = self._build_skill_prompt(skill_list)

        # Query VLM
        response = self._query_vlm(frame, prompt)
        print(f"VLM Response: {response[:100]}...")

        # Parse response
        confidence_dict = self._parse_vlm_response(response)

        # Build matches
        matches = []
        for skill in skill_list:
            # Get confidence from VLM response or default to 0
            confidence = confidence_dict.get(skill, 0.0)
            if isinstance(confidence, (int, float)):
                confidence = float(confidence)
            else:
                confidence = 0.0

            matches.append(SkillMatch(skill_name=skill, confidence=confidence))

        return sorted(matches, key=lambda x: x.confidence, reverse=True)


def run_pipeline(
    cap_fn,
    camera_info_fn=None,
    skills=None,
    max_frames=16,
    model_name="Qwen/Qwen2.5-VL-7B-Instruct",
):
    """
    Main pipeline entry point.
    """
    if skills is None:
        skills = []

    classifier = QwenGemmaPromptClassifier(model_name=model_name)
    classifier.set_skills(skills)

    cap = cap_fn()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Pipeline ready. Analyzing {max_frames} frames.")
    print(f"Model: {model_name}")
    print(f"Skills: {skills}")

    try:
        frame_idx = 0
        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame_data = classifier.get_frame(lambda: cap.read()[0], camera_info_fn)
            matches = classifier.predict_skills(frame_data.frame, skills)

            if not matches:
                print(f"[{frame_idx}] NO SKILL DETECTED")
            else:
                for i, m in enumerate(matches[:3]):
                    if m.confidence > 0.1:
                        print(f"[{frame_idx}] {m.skill_name}: {m.confidence:.4f} (Top {i+1})")

            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Completed analysis for {frame_idx} frames.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Qwen/Gemma VLM skill classifier"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        choices=["Qwen/Qwen2.5-VL-7B-Instruct", "google/gemma-2-9b-it"],
        help="Vision Language Model to use"
    )
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--skills-file", type=str, default="skills.txt")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()

    try:
        with open(args.skills_file, 'r') as f:
            skills = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: Skills file not found at {args.skills_file}")
        exit(1)

    print(f"Loaded {len(skills)} skills from {args.skills_file}")

    run_pipeline(
        cap_fn=lambda: cv2.VideoCapture(0),
        camera_info_fn=None,
        skills=skills,
        max_frames=args.max_frames,
        model_name=args.model,
    )
