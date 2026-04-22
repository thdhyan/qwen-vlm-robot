#!/usr/bin/env python3
"""
Rolling 1-second buffer VLM skill classifier using Qwen3-VL or Gemma4.

Pipeline:
1. Capture frames into rolling 1-second buffer
2. Every inference_interval seconds: sample frames from buffer
3. Query VLM (Qwen3-VL or Gemma4) with video frames + skill prompt
4. Parse forced skill name from response
5. Visualize buffer frames + prediction in OpenCV window
"""

import cv2
import numpy as np
import time
import threading
import argparse
from collections import deque
from pathlib import Path
from PIL import Image

try:
    import torch
    from transformers import (
        AutoProcessor,
        Qwen3VLForConditionalGeneration,
        Gemma4ForConditionalGeneration,
    )
    HAS_TRANSFORMERS = True
except ImportError as e:
    print(f"Warning: {e}")
    HAS_TRANSFORMERS = False


MODEL_MAP = {
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-VL-8B-Instruct",
        "cls": "Qwen3VLForConditionalGeneration",
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-VL-4B-Instruct",
        "cls": "Qwen3VLForConditionalGeneration",
    },
    "gemma4-e4b": {
        "hf_id": "google/gemma-4-e4b-it",
        "cls": "Gemma4ForConditionalGeneration",
    },
    "gemma4-e2b": {
        "hf_id": "google/gemma-4-e2b-it",
        "cls": "Gemma4ForConditionalGeneration",
    },
}


class RollingFrameBuffer:
    """Thread-safe rolling buffer of (timestamp, PIL.Image) tuples."""

    def __init__(self, maxlen: int):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, frame_bgr: np.ndarray, timestamp: float):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        with self._lock:
            self._buf.append((timestamp, pil))

    def get_frames(self) -> list:
        with self._lock:
            return [pil for _, pil in self._buf]

    def get_bgr_frames(self) -> list:
        with self._lock:
            return [
                cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                for _, pil in self._buf
            ]

    def __len__(self):
        with self._lock:
            return len(self._buf)

    @property
    def maxlen(self):
        return self._buf.maxlen


class VLMSkillClassifier:
    """VLM-based skill classifier using Qwen3-VL or Gemma4."""

    def __init__(self, model_key: str, device: str, max_tokens: int = 32):
        self.model_key = model_key
        self.device = device
        self.max_tokens = max_tokens
        self.model = None
        self.processor = None
        self._load()

    def _load(self):
        if not HAS_TRANSFORMERS:
            print("transformers not available")
            return

        cfg = MODEL_MAP[self.model_key]
        hf_id = cfg["hf_id"]
        cls_name = cfg["cls"]

        print(f"Loading {hf_id} ...")
        try:
            self.processor = AutoProcessor.from_pretrained(
                hf_id, trust_remote_code=True
            )

            ModelCls = (
                Qwen3VLForConditionalGeneration
                if cls_name == "Qwen3VLForConditionalGeneration"
                else Gemma4ForConditionalGeneration
            )
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = ModelCls.from_pretrained(
                hf_id,
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
            )
            self.model.eval()
            print(f"Model ready: {hf_id}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.processor = None

    def _build_prompt(self, skills: list) -> str:
        skills_str = " | ".join(skills)
        return (
            "You are analyzing a 1-second video clip of a person.\n"
            "You MUST respond with EXACTLY ONE skill from this list:\n"
            f"{skills_str}\n\n"
            "Look at all frames carefully. Respond with only the skill name. "
            "No explanation, no extra words — just one skill name from the list above."
        )

    def predict(self, frames: list, skills: list) -> str:
        """Predict skill from list of PIL frames. Returns matched skill name."""
        if not frames or self.model is None:
            return "no model"

        # Sample up to 8 frames evenly
        if len(frames) > 8:
            indices = [int(i * len(frames) / 8) for i in range(8)]
            frames = [frames[i] for i in indices]

        prompt = self._build_prompt(skills)

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            with torch.no_grad():
                device = next(self.model.parameters()).device
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(device)

                input_len = inputs["input_ids"].shape[-1]

                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                )

                new_tokens = outputs[:, input_len:]
                response = self.processor.batch_decode(
                    new_tokens, skip_special_tokens=True
                )[0].strip()

            print(f"[VLM raw] {response!r}")
            return self._match_skill(response, skills)

        except Exception as e:
            print(f"Inference error: {e}")
            return "error"

    def _match_skill(self, response: str, skills: list) -> str:
        """Best-effort match of VLM response to a known skill."""
        r = response.lower().strip()

        # Exact match
        for s in skills:
            if r == s.lower():
                return s

        # Substring match (longest first to prefer specifics)
        for s in sorted(skills, key=len, reverse=True):
            if s.lower() in r:
                return s

        # First word of response vs start of skill
        first = r.split()[0] if r else ""
        for s in skills:
            if s.lower().startswith(first):
                return s

        return response[:40] if response else "unknown"


class Visualizer:
    """OpenCV window showing rolling buffer frames + skill prediction."""

    WINDOW = "Skill Classifier"
    THUMB_H = 120
    PANEL_W = 700
    PANEL_H = 380

    def __init__(self):
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW, self.PANEL_W, self.PANEL_H)
        self.history: list = []  # list of (ts, skill_str)
        self.max_history = 8

    def update(
        self,
        frames_bgr: list,
        current_skill: str,
        buffer_fill: float,
        fps: float,
    ) -> bool:
        """Render one frame. Returns False if window should close."""
        canvas = np.zeros((self.PANEL_H, self.PANEL_W, 3), dtype=np.uint8)

        self._draw_frame_strip(canvas, frames_bgr)
        self._draw_separator(canvas)
        self._draw_prediction(canvas, current_skill, buffer_fill, fps)
        self._draw_history(canvas)

        cv2.imshow(self.WINDOW, canvas)
        key = cv2.waitKey(1) & 0xFF
        visible = cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE)
        return key != ord("q") and visible >= 1

    def _draw_frame_strip(self, canvas: np.ndarray, frames: list):
        if not frames:
            cv2.putText(canvas, "buffer empty", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1)
            return

        n = min(5, len(frames))
        step = max(1, len(frames) // n)
        sampled = frames[::step][:n]
        x = 4
        for f in sampled:
            h, w = f.shape[:2]
            fw = int(w * self.THUMB_H / h)
            if x + fw > self.PANEL_W:
                break
            thumb = cv2.resize(f, (fw, self.THUMB_H))
            canvas[4 : 4 + self.THUMB_H, x : x + fw] = thumb
            x += fw + 4

    def _draw_separator(self, canvas: np.ndarray):
        y = self.THUMB_H + 8
        cv2.line(canvas, (0, y), (self.PANEL_W, y), (60, 60, 60), 1)

    def _draw_prediction(
        self, canvas: np.ndarray, skill: str, fill: float, fps: float
    ):
        y0 = self.THUMB_H + 60
        # Large skill text
        cv2.putText(
            canvas, skill.upper(),
            (20, y0),
            cv2.FONT_HERSHEY_DUPLEX, 1.8,
            (0, 255, 80), 3, cv2.LINE_AA,
        )
        # Status bar
        status = f"FPS {fps:.1f}   Buffer {fill * 100:.0f}%"
        cv2.putText(
            canvas, status,
            (20, y0 + 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (160, 160, 160), 1, cv2.LINE_AA,
        )

    def _draw_history(self, canvas: np.ndarray):
        y_start = self.THUMB_H + 155
        cv2.putText(canvas, "History:", (20, y_start - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
        for i, (_, skill) in enumerate(reversed(self.history[-self.max_history:])):
            alpha = max(0.25, 1.0 - i * 0.1)
            col = (int(180 * alpha), int(180 * alpha), int(180 * alpha))
            cv2.putText(
                canvas, f"  {skill}",
                (20, y_start + 16 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                col, 1, cv2.LINE_AA,
            )

    def add_prediction(self, skill: str):
        self.history.append((time.monotonic(), skill))

    def close(self):
        cv2.destroyAllWindows()


def run(args):
    # Load skills list
    skills_path = Path(args.skills_file)
    if not skills_path.exists():
        print(f"Skills file not found: {skills_path}")
        return
    skills = [l.strip() for l in skills_path.read_text().splitlines() if l.strip()]
    print(f"Skills ({len(skills)}): {skills}")

    # Open video source
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Cannot open: {args.source}")
        return

    # Rolling buffer: fps * buffer_secs frames
    buf_maxlen = max(2, int(args.fps * args.buffer_secs))
    print(f"Buffer: {buf_maxlen} frames @ {args.fps} FPS = {args.buffer_secs}s")
    buffer = RollingFrameBuffer(maxlen=buf_maxlen)

    # Load VLM
    classifier = VLMSkillClassifier(
        model_key=args.model,
        device=args.device,
    )

    viz = None if args.no_display else Visualizer()

    current_skill = "warming up..."
    skill_lock = threading.Lock()
    running = threading.Event()
    running.set()

    # --- Inference thread (runs every inference_interval seconds) ---
    def inference_loop():
        nonlocal current_skill
        while running.is_set():
            frames = buffer.get_frames()
            if frames:
                t0 = time.monotonic()
                skill = classifier.predict(frames, skills)
                dt = time.monotonic() - t0
                with skill_lock:
                    current_skill = skill
                if viz:
                    viz.add_prediction(skill)
                print(f"[SKILL] {skill}  ({dt:.2f}s)")
            time.sleep(args.inference_interval)

    inf_thread = threading.Thread(target=inference_loop, daemon=True)
    inf_thread.start()

    # --- Capture + display loop ---
    capture_interval = 1.0 / args.fps
    last_capture = 0.0
    frame_count = 0
    fps_ts = time.monotonic()
    fps_count = 0
    display_fps = 0.0

    print("Running — press 'q' in window to quit.")
    try:
        while running.is_set():
            ret, frame = cap.read()
            if not ret:
                if not isinstance(src, int):  # loop video file
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            now = time.monotonic()

            # Push to buffer at target FPS
            if now - last_capture >= capture_interval:
                buffer.push(frame, now)
                last_capture = now
                frame_count += 1

            # Display FPS
            fps_count += 1
            if now - fps_ts >= 1.0:
                display_fps = fps_count / (now - fps_ts)
                fps_count = 0
                fps_ts = now

            if viz:
                bgr_frames = buffer.get_bgr_frames()
                fill = len(buffer) / buffer.maxlen
                with skill_lock:
                    skill_now = current_skill
                alive = viz.update(bgr_frames, skill_now, fill, display_fps)
                if not alive:
                    break

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        running.clear()
        cap.release()
        if viz:
            viz.close()
        print(f"Done. Captured {frame_count} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-VL / Gemma4 rolling 1-second skill classifier"
    )
    parser.add_argument(
        "--model", default="qwen3-8b", choices=list(MODEL_MAP.keys()),
        help="VLM backend: qwen3-8b | qwen3-4b | gemma4-e4b | gemma4-e2b"
    )
    parser.add_argument(
        "--source", default="clips/skills/rgb_20260410_111210.mp4",
        help="Video source: integer for webcam index, path for file"
    )
    parser.add_argument(
        "--fps", type=int, default=5,
        help="Frames per second pushed into rolling buffer"
    )
    parser.add_argument(
        "--buffer-secs", type=float, default=1.0,
        help="Duration of rolling buffer in seconds"
    )
    parser.add_argument(
        "--skills-file", default="skills.txt",
        help="Path to newline-delimited skills list"
    )
    parser.add_argument(
        "--device", default="cuda", choices=["cpu", "cuda"],
        help="Inference device"
    )
    parser.add_argument(
        "--inference-interval", type=float, default=1.0,
        help="Seconds between VLM inference calls"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Headless mode — no OpenCV window"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
