#!/usr/bin/env python3
"""
CLIP-based skill classifier with frame-window aggregation.

Pipeline:
1. Frame capture @ sample_rate FPS
2. CLIP image encoding → per-frame embeddings
3. Cosine similarity against skill embeddings
4. Window aggregation (mean | vote | max) across N frames
5. Ranked skill predictions
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Literal
from pathlib import Path

try:
    import torch
    from transformers import CLIPProcessor, CLIPModel
    DEPS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: transformers/torch not installed. pip install transformers torch")
    print(f"Error: {e}")
    DEPS_AVAILABLE = False
    CLIPProcessor = CLIPModel = torch = None


AggregationStrategy = Literal["mean", "vote", "max"]


@dataclass
class SkillMatch:
    skill_name: str
    confidence: float


@dataclass
class FrameScores:
    """Per-frame cosine similarity scores for all skills."""
    scores: dict[str, float]  # skill_name -> cosine similarity


# ── Aggregation functions ────────────────────────────────────────────────────

def _agg_max(window: list[FrameScores], skills: list[str]) -> dict[str, float]:
    """Max confidence across all frames in window."""
    return {
        skill: max(fs.scores.get(skill, 0.0) for fs in window)
        for skill in skills
    }


def _agg_mean(window: list[FrameScores], skills: list[str]) -> dict[str, float]:
    """Mean confidence across all frames in window."""
    return {
        skill: float(np.mean([fs.scores.get(skill, 0.0) for fs in window]))
        for skill in skills
    }


def _agg_vote(window: list[FrameScores], skills: list[str], threshold: float = 0.25) -> dict[str, float]:
    """
    Vote: confidence = fraction of frames where skill was top-1 and above threshold.
    Returns value in [0, 1].
    """
    vote_counts: dict[str, int] = {skill: 0 for skill in skills}
    for fs in window:
        if not fs.scores:
            continue
        top_skill = max(fs.scores, key=lambda k: fs.scores[k])
        if fs.scores[top_skill] >= threshold:
            vote_counts[top_skill] += 1
    n = len(window)
    return {skill: vote_counts[skill] / n for skill in skills}


_AGG_FNS = {
    "max": _agg_max,
    "mean": _agg_mean,
    "vote": _agg_vote,
}

# ────────────────────────────────────────────────────────────────────────────


class CLIPSkillClassifier:
    def __init__(
        self,
        window_size: int = 8,
        aggregation: AggregationStrategy = "max",
        device: str = "cpu",
    ):
        """
        Args:
            window_size: Number of frames to aggregate over.
            aggregation: Strategy — "mean" | "vote" | "max".
            device: "cpu" or "cuda".
        """
        if aggregation not in _AGG_FNS:
            raise ValueError(f"Unknown aggregation: {aggregation!r}. Choose from {list(_AGG_FNS)}")

        self.window_size = window_size
        self.aggregation = aggregation
        self.device = device
        self._window: list[FrameScores] = []
        self._skill_embeddings: dict[str, np.ndarray] = {}

        self._load_clip()

    def _load_clip(self):
        if not DEPS_AVAILABLE or CLIPModel is None:
            print("Error: transformers/torch not available")
            self.model = self.processor = None
            return
        try:
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model.eval()
            print(f"CLIP loaded on {self.device}")
        except Exception as e:
            print(f"Error loading CLIP: {e}")
            self.model = self.processor = None

    def precompute_skill_embeddings(self, skills: list[str]):
        """Encode skill names via CLIP text encoder. Call once before inference."""
        if self.model is None:
            return
        print(f"Encoding {len(skills)} skills...")
        with torch.no_grad():
            for skill in skills:
                inputs = self.processor(text=[skill], return_tensors="pt").to(self.device)
                feat = self.model.get_text_features(**inputs)
                emb = feat[0].cpu().numpy().flatten()
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                self._skill_embeddings[skill] = emb.astype(np.float32)
        print(f"Encoded {len(self._skill_embeddings)} skills")

    def _encode_frame(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame → normalized 512-d CLIP image embedding."""
        if self.model is None:
            return np.zeros(512, dtype=np.float32)
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                inputs = self.processor(images=[rgb], return_tensors="pt").to(self.device)
                feat = self.model.get_image_features(**inputs)
                emb = feat[0].cpu().numpy().flatten()
                emb = emb / (np.linalg.norm(emb) + 1e-8)
            return emb.astype(np.float32)
        except Exception as e:
            print(f"Error encoding frame: {e}")
            return np.zeros(512, dtype=np.float32)

    def _score_frame(self, frame_emb: np.ndarray) -> FrameScores:
        """Cosine similarity between frame embedding and all skill embeddings."""
        scores = {
            skill: float(np.dot(frame_emb, emb))
            for skill, emb in self._skill_embeddings.items()
        }
        return FrameScores(scores=scores)

    def push_frame(self, frame: np.ndarray):
        """Encode frame, score against skills, add to rolling window."""
        emb = self._encode_frame(frame)
        fs = self._score_frame(emb)
        self._window.append(fs)
        if len(self._window) > self.window_size:
            self._window.pop(0)

    def predict(self) -> list[SkillMatch]:
        """
        Aggregate current window → ranked skill matches.
        Returns empty list if window empty or no skills loaded.
        """
        if not self._window or not self._skill_embeddings:
            return []

        skills = list(self._skill_embeddings.keys())
        aggregated = _AGG_FNS[self.aggregation](self._window, skills)
        matches = [SkillMatch(skill_name=k, confidence=v) for k, v in aggregated.items()]
        return sorted(matches, key=lambda x: x.confidence, reverse=True)

    def reset_window(self):
        self._window.clear()


# ── Pipeline ─────────────────────────────────────────────────────────────────

def run_pipeline(
    source: str | int = 0,
    skills_file: str = "skills.txt",
    max_frames: int = 64,
    sample_every: int = 6,
    window_size: int = 8,
    aggregation: AggregationStrategy = "max",
    device: str = "auto",
):
    """
    Args:
        source: Video file path or camera index.
        skills_file: Path to newline-separated skill names.
        max_frames: Max frames to process (after sampling).
        sample_every: Process 1 of every N frames.
        window_size: Frames per aggregation window.
        aggregation: "mean" | "vote" | "max".
        device: "cpu" | "cuda" | "auto".
    """
    if device == "auto":
        device = "cuda" if (DEPS_AVAILABLE and torch and torch.cuda.is_available()) else "cpu"

    skills_path = Path(skills_file)
    if not skills_path.exists():
        print(f"Error: skills file not found: {skills_file}")
        return
    skills = [l.strip() for l in skills_path.read_text().splitlines() if l.strip()]
    print(f"Skills ({len(skills)}): {skills}")

    classifier = CLIPSkillClassifier(
        window_size=window_size,
        aggregation=aggregation,
        device=device,
    )
    classifier.precompute_skill_embeddings(skills)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: cannot open source: {source}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Source: {source} | total frames: {total} | fps: {fps:.1f}")
    print(f"Aggregation: {aggregation} | window: {window_size} | sample every: {sample_every}")

    frame_idx = processed = 0
    try:
        while processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                classifier.push_frame(frame)
                processed += 1

                # Print prediction each time window is full
                if len(classifier._window) >= window_size:
                    matches = classifier.predict()
                    top3 = matches[:3]
                    scores_str = " | ".join(f"{m.skill_name}: {m.confidence:.3f}" for m in top3)
                    print(f"[frame {frame_idx:4d}] {scores_str}")

            frame_idx += 1
    finally:
        cap.release()

    # Final prediction over remaining window
    print("\n── Final prediction ──")
    for i, m in enumerate(classifier.predict(), 1):
        print(f"  {i}. {m.skill_name}: {m.confidence:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CLIP skill classifier with frame aggregation")
    parser.add_argument("--source", default="0", help="Video file path or camera index (default: 0)")
    parser.add_argument("--skills-file", default="skills.txt")
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--sample-every", type=int, default=6, help="Process 1 of every N frames")
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument(
        "--aggregation",
        default="max",
        choices=["mean", "vote", "max"],
        help="Frame aggregation strategy (default: max)",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    run_pipeline(
        source=source,
        skills_file=args.skills_file,
        max_frames=args.max_frames,
        sample_every=args.sample_every,
        window_size=args.window_size,
        aggregation=args.aggregation,
        device=args.device,
    )
