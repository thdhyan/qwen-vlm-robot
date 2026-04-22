#!/usr/bin/env python3
"""Sliding-window VLM skill timeline over a single input video.

For each window, runs the configured set of inference modes through a single
VLM model and writes per-mode predictions JSON + an annotated MP4 with the
predicted skill overlaid on every frame in the window.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from benchmark.model_registry import load_model
from benchmark.prompt_builder import InferenceMode, build_messages
from benchmark.skills_loader import load_skills


# Window/stride defaults (in source-video frames).
DEFAULT_WINDOW_FRAMES = 30   # 1.0s @ 30 FPS
DEFAULT_STRIDE_FRAMES = 30   # non-overlapping
DEFAULT_TARGET_SKILLS = ["left wave", "right wave", "standing still"]
_MODE_PREFIXES = {
    InferenceMode.RGB_5F_5HZ: "You are given 5 RGB frames spanning 1 second of video at 5 FPS.\n",
    InferenceMode.RGB_15F_30HZ: "You are given 15 RGB frames spanning 0.5 seconds of video at 30 FPS.\n",
    InferenceMode.RGBD_15F_30HZ: (
        "You are given interleaved RGB and colorized-depth frames (15 of each) at 30 FPS. "
        "Depth frames use a standard jet colormap: blue=near, red=far.\n"
    ),
    InferenceMode.YOLO_POSE_15F_30HZ: (
        "You are given interleaved RGB and pose skeleton frames. "
        "Skeleton frames show detected human joints as colored lines on black background.\n"
    ),
    InferenceMode.YOLO_TEXT_RGB: (
        "You are given 15 RGB frames at 30 FPS plus detected human-pose joint positions.\n"
        "{yolo_text}\n"
    ),
    InferenceMode.YOLO_BOTH: (
        "You are given RGB frames, pose skeleton frames, and joint position data.\n"
        "{yolo_text}\n"
    ),
    InferenceMode.TEXT_ONLY: (
        "You are given only detected human pose joint positions (no images).\n"
        "{yolo_text}\n"
    ),
}

_BASE_PROMPT = (
    "Classify the action shown in the frames above as ONE of the following "
    "skills. Pay careful attention to LEFT vs RIGHT when applicable.\n\n"
    "Available skills:\n"
    "{skills_str}\n\n"
    "Respond with ONLY the skill name (exactly as written above). "
    "No explanation."
)


def build_labeled_prompt(
    skill_names: list[str],
    mode: InferenceMode,
    refs_by_skill: dict[str, list[Image.Image]],
    frames: list[Image.Image],
    yolo_text: str = "",
) -> list[dict]:
    """Assemble a content list where each reference image is prefixed by its
    skill name, so the model is told which ref belongs to which action."""
    content: list[dict] = []

    any_refs = any(len(refs_by_skill.get(n, [])) for n in skill_names)
    if any_refs:
        content.append({"type": "text", "text": "Reference images, labeled by skill:"})
        for name in skill_names:
            imgs = refs_by_skill.get(name, [])
            if not imgs:
                continue
            content.append({"type": "text", "text": f"[Reference — {name}]"})
            for im in imgs:
                content.append({"type": "image", "image": im})

    prefix = _MODE_PREFIXES[mode]
    if "{yolo_text}" in prefix:
        prefix = prefix.format(yolo_text=yolo_text or "<no pose detected>")

    if frames:
        content.append({"type": "text", "text": prefix + "Query video frames below:"})
        content.append({"type": "video", "video": frames})
    else:
        content.append({"type": "text", "text": prefix})

    content.append({"type": "text", "text": _BASE_PROMPT.format(
        skills_str=" | ".join(skill_names)
    )})
    return content


DEFAULT_MODES = [
    "rgb_5f_5hz",
    "rgb_15f_30hz",
    "yolo_pose_15f_30hz",
    "yolo_both",
    "text_only",
]


# ---------------------------------------------------------------------------
# Frame extraction (window-relative, mirrors benchmark.inference_modes)
# ---------------------------------------------------------------------------

def _read_frames_at(cap: cv2.VideoCapture, indices: list[int]) -> list[Image.Image]:
    out: list[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out.append(Image.fromarray(rgb))
    return out


def _window_indices(start: int, n_frames: int, target_fps: float, source_fps: float, win_size: int) -> list[int]:
    """Return source-frame indices to sample within [start, start+win_size)."""
    step = max(1, round(source_fps / target_fps))
    indices = [start + step * i for i in range(n_frames)]
    end = start + win_size
    return [i for i in indices if i < end]


def prepare_window_frames(
    mode: InferenceMode,
    cap: cv2.VideoCapture,
    source_fps: float,
    start_frame: int,
    win_size: int,
    yolo_estimator,
    depth_cap: cv2.VideoCapture | None = None,
) -> tuple[list[Image.Image], dict, list[Image.Image]]:
    """Returns (frames_for_vlm, extra_context, rgb_frames_for_overlay).

    rgb_frames_for_overlay is the underlying RGB sample sequence used for
    overlay rendering (always returned even when the VLM sees pose/text only).
    """
    if mode == InferenceMode.RGB_5F_5HZ:
        idx = _window_indices(start_frame, 5, 5.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        return rgb, {}, rgb

    if mode == InferenceMode.RGB_15F_30HZ:
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        return rgb, {}, rgb

    if mode == InferenceMode.RGBD_15F_30HZ:
        if depth_cap is None:
            raise ValueError("RGBD_15F_30HZ requires --depth-video")
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        depth = _read_frames_at(depth_cap, idx)
        interleaved = _interleave(rgb, depth)
        return interleaved, {}, rgb

    if mode == InferenceMode.YOLO_TEXT_RGB:
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        yolo_text = _text_from_middle(rgb, yolo_estimator)
        return rgb, {"yolo_text": yolo_text}, rgb

    if mode == InferenceMode.YOLO_POSE_15F_30HZ:
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        sticks = _render_pose_frames(rgb, yolo_estimator)
        interleaved = _interleave(rgb, sticks)
        return interleaved, {}, rgb

    if mode == InferenceMode.YOLO_BOTH:
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        sticks = _render_pose_frames(rgb, yolo_estimator)
        interleaved = _interleave(rgb, sticks)
        yolo_text = _text_from_middle(rgb, yolo_estimator)
        return interleaved, {"yolo_text": yolo_text}, rgb

    if mode == InferenceMode.TEXT_ONLY:
        idx = _window_indices(start_frame, 15, 30.0, source_fps, win_size)
        rgb = _read_frames_at(cap, idx)
        yolo_text = _text_from_middle(rgb, yolo_estimator)
        return [], {"yolo_text": yolo_text}, rgb

    raise ValueError(f"Unsupported mode: {mode}")


def _interleave(a: list[Image.Image], b: list[Image.Image]) -> list[Image.Image]:
    out: list[Image.Image] = []
    for x, y in zip(a, b):
        out.append(x)
        out.append(y)
    return out


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _render_pose_frames(rgb_frames: list[Image.Image], yolo_estimator) -> list[Image.Image]:
    out: list[Image.Image] = []
    for pil in rgb_frames:
        pose = yolo_estimator.estimate(_pil_to_bgr(pil))
        w, h = pil.size
        if pose is not None:
            out.append(yolo_estimator.render_stick_figure(pose, w, h))
        else:
            out.append(Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)))
    return out


def _text_from_middle(rgb_frames: list[Image.Image], yolo_estimator) -> str:
    if not rgb_frames:
        return ""
    mid = rgb_frames[len(rgb_frames) // 2]
    pose = yolo_estimator.estimate(_pil_to_bgr(mid))
    if pose is None:
        return ""
    return yolo_estimator.format_joints_text(pose)


# ---------------------------------------------------------------------------
# Reference image loading (uses the explicit reference_image path from JSON)
# ---------------------------------------------------------------------------

REF_MAX_SIDE = 1024  # cap reference image long side; huge phone photos OOM the VLM


def load_reference_image(skill_base: Path, ref_rel: str | None) -> list[Image.Image]:
    """Load a single reference image. ref_rel is relative to the skill folder.

    Images with a long side > REF_MAX_SIDE are downscaled (aspect-preserved)
    so raw-phone reference shots don't OOM the VLM encoder.
    """
    if not ref_rel:
        return []
    path = (skill_base / ref_rel).resolve()
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        img = Image.open(path).convert("RGB")
        img.load()
        w, h = img.size
        m = max(w, h)
        if m > REF_MAX_SIDE:
            scale = REF_MAX_SIDE / m
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return [img]
    except Exception:
        return []


REF_SOURCES = ("none", "ai_generated", "real", "real_video")
REF_VIDEO_FRAMES = 5  # frames extracted per skill reference video


def build_skill_references(skills, ref_source: str = "ai_generated") -> dict[str, list[Image.Image]]:
    """Eager-load reference images per ref_source.

    none         → {} (text-only prompt)
    ai_generated → skill.reference_image (single AI image)
    real         → skill.real_image (single real photo)
    real_video   → skill.real_video (N frames evenly sampled)
    """
    if ref_source == "none":
        return {}
    if ref_source not in REF_SOURCES:
        raise ValueError(f"ref_source must be one of {REF_SOURCES}, got {ref_source!r}")

    refs: dict[str, list[Image.Image]] = {}
    for s in skills:
        if ref_source == "ai_generated":
            refs[s.name] = load_reference_image(s.base_path, s.reference_image)
        elif ref_source == "real":
            refs[s.name] = load_reference_image(s.base_path, s.real_image)
        elif ref_source == "real_video":
            refs[s.name] = load_reference_video(s.base_path, getattr(s, "real_video", None), REF_VIDEO_FRAMES)
    return refs


def load_reference_video(skill_base: Path, vid_rel: str | None, n_frames: int) -> list[Image.Image]:
    """Extract n_frames evenly spaced from a reference skill video.

    Applies the same REF_MAX_SIDE downscale as images so frame size stays
    manageable for the VLM encoder.
    """
    if not vid_rel:
        return []
    path = (skill_base / vid_rel).resolve()
    if not path.exists() or path.stat().st_size == 0:
        return []
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    n = min(n_frames, total)
    if n == 1:
        idxs = [0]
    else:
        step = (total - 1) / (n - 1)
        idxs = [round(i * step) for i in range(n)]
    out: list[Image.Image] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, bgr = cap.read()
        if not ret:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        w, h = img.size
        m = max(w, h)
        if m > REF_MAX_SIDE:
            scale = REF_MAX_SIDE / m
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        out.append(img)
    cap.release()
    return out


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def run_inference(processor, model, messages: list, max_new_tokens: int) -> tuple[str, float]:
    t0 = time.perf_counter()
    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    images: list[Image.Image] = []
    videos: list[list[Image.Image]] = []
    for msg in messages:
        for item in msg.get("content", []):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image":
                img = item.get("image")
                if img is not None:
                    images.append(img)
            elif item.get("type") == "video":
                vid = item.get("video")
                if vid:
                    videos.append(list(vid))

    proc_kwargs = {"text": [text_input], "return_tensors": "pt", "padding": True}
    if images:
        proc_kwargs["images"] = images
    if videos:
        proc_kwargs["videos"] = videos
    inputs = processor(**proc_kwargs).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )

    input_len = inputs["input_ids"].shape[1]
    decoded = processor.batch_decode(
        output_ids[:, input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0].strip()

    return decoded, (time.perf_counter() - t0) * 1000.0


def match_skill(response: str, skills: list[str]) -> str:
    r = response.lower().strip()
    for s in skills:
        if s.lower() == r:
            return s
    for s in sorted(skills, key=len, reverse=True):
        if s.lower() in r:
            return s
    return "standing still"


# ---------------------------------------------------------------------------
# Annotated video writer
# ---------------------------------------------------------------------------

class AnnotatedWriter:
    """Re-render the input video with a banner of (mode, predicted_skill).

    If `with_yolo` is True, every output frame is rendered as a side-by-side
    panel (raw | skeleton-on-black) so the viewer sees exactly what the VLM
    received for that mode.
    """

    def __init__(
        self, out_path: Path, width: int, height: int, fps: float,
        banner_h: int = 60, with_yolo: bool = False,
    ):
        self.banner_h = banner_h
        self.with_yolo = with_yolo
        self.width = width
        self.height = height
        canvas_w = width * 2 if with_yolo else width
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            str(out_path), fourcc, fps, (canvas_w, height + banner_h)
        )
        self.canvas_w = canvas_w

    def write(
        self, frame_bgr: np.ndarray, label: str, sublabel: str = "",
        skeleton_bgr: np.ndarray | None = None,
    ) -> None:
        canvas = np.zeros((self.height + self.banner_h, self.canvas_w, 3), dtype=np.uint8)
        canvas[: self.height, : self.width, :] = frame_bgr
        if self.with_yolo:
            if skeleton_bgr is None:
                skeleton_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            canvas[: self.height, self.width : self.width * 2, :] = skeleton_bgr
            cv2.line(canvas, (self.width, 0), (self.width, self.height), (80, 80, 80), 1)

        cv2.rectangle(
            canvas, (0, self.height),
            (self.canvas_w, self.height + self.banner_h),
            (32, 32, 32), -1,
        )
        cv2.putText(
            canvas, label, (10, self.height + 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA,
        )
        if sublabel:
            cv2.putText(
                canvas, sublabel, (10, self.height + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
            )
        self.writer.write(canvas)

    def close(self) -> None:
        self.writer.release()


# ---------------------------------------------------------------------------
# Main timeline loop
# ---------------------------------------------------------------------------

def _load_annotations(path: Path) -> dict[int, str]:
    """Parse annotate_video.py output; return {window_idx -> label} for labeled rows."""
    data = json.loads(path.read_text())
    out: dict[int, str] = {}
    for row in data.get("annotations", []):
        label = row.get("label")
        if label:
            out[int(row["window_idx"])] = label
    return out


def _mode_accuracy(predictions: list[dict], skills: list[str]) -> dict:
    """Compute accuracy + per-skill accuracy + confusion matrix for a mode."""
    annotated = [p for p in predictions if p.get("ground_truth")]
    n = len(annotated)
    if n == 0:
        return {"n_labeled": 0}

    correct_total = sum(1 for p in annotated if p["correct"])
    by_skill: dict[str, dict[str, int]] = {s: {"n": 0, "correct": 0} for s in skills}
    confusion: dict[str, dict[str, int]] = {s: {t: 0 for t in skills} for s in skills}
    for p in annotated:
        gt = p["ground_truth"]
        pr = p["predicted_skill"]
        if gt in by_skill:
            by_skill[gt]["n"] += 1
            if p["correct"]:
                by_skill[gt]["correct"] += 1
        if gt in confusion and pr in confusion[gt]:
            confusion[gt][pr] += 1

    return {
        "n_labeled": n,
        "n_correct": correct_total,
        "accuracy": round(correct_total / n, 4),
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


def run_timeline(
    video_path: Path,
    out_dir: Path,
    skills_json: Path,
    target_skills: list[str],
    modes: list[str],
    model_key: str,
    device: str,
    window_frames: int,
    stride_frames: int,
    max_new_tokens: int,
    annotations_path: Path | None = None,
    ref_source: str = "ai_generated",
    depth_video_path: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load skills (filtered to target_skills, must be active)
    all_skills = load_skills(
        str(skills_json), filter_names=target_skills, active_only=True,
    )
    skill_names = [s.name for s in all_skills]
    if not skill_names:
        print(f"ERROR: no active skills matched filter {target_skills}", file=sys.stderr)
        sys.exit(1)

    # Load annotations (optional)
    annotations: dict[int, str] = {}
    if annotations_path is not None:
        annotations = _load_annotations(annotations_path)
        print(f"[timeline] loaded {len(annotations)} annotated windows from {annotations_path}")

    refs_by_skill = build_skill_references(all_skills, ref_source=ref_source)
    print(f"[timeline] ref_source={ref_source}; reference images loaded:")
    if refs_by_skill:
        for n, imgs in refs_by_skill.items():
            print(f"  {n}: {len(imgs)} image(s)" + (f"  size={imgs[0].size}" if imgs else ""))
    else:
        print("  (none — text-only prompt)")

    # Probe the source video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")

    depth_cap = None
    needs_depth = any(m == "rgbd_15f_30hz" for m in modes)
    if needs_depth:
        if depth_video_path is None:
            # Infer sibling depth video (rgb_*.mp4 → depth_*.mp4)
            inferred = video_path.with_name(video_path.name.replace("rgb_", "depth_", 1))
            if inferred.exists():
                depth_video_path = inferred
        if depth_video_path is None or not depth_video_path.exists():
            raise IOError("rgbd mode requested but no depth video found; pass --depth-video")
        depth_cap = cv2.VideoCapture(str(depth_video_path))
        if not depth_cap.isOpened():
            raise IOError(f"cannot open depth video {depth_video_path}")
        print(f"[timeline] depth video: {depth_video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Build the window list up-front
    starts = list(range(0, max(1, total_frames - window_frames + 1), stride_frames))
    print(
        f"[timeline] video={video_path.name} fps={source_fps:.1f} frames={total_frames} "
        f"size={width}x{height}\n"
        f"[timeline] {len(starts)} windows of {window_frames} frames "
        f"(stride={stride_frames}) x {len(modes)} modes = {len(starts)*len(modes)} inferences"
    )

    # ---- Print the prompt for each mode (once, at startup) ---------------
    print("\n" + "=" * 70)
    print("PROMPTS (text portion only — multimodal payload also includes video/images):")
    print("=" * 70)
    for m in modes:
        mode_enum = InferenceMode(m)
        content = build_labeled_prompt(
            skill_names, mode_enum, refs_by_skill,
            frames=[], yolo_text="<YOLO joints text inserted here>",
        )
        n_imgs = sum(1 for c in content if c.get("type") == "image")
        n_vids = sum(1 for c in content if c.get("type") == "video")
        print(f"\n--- mode: {m}  (payload when run: +video, {n_imgs} ref images) ---")
        for c in content:
            if c.get("type") == "text":
                print(c["text"])
    print("=" * 70 + "\n")

    # Load model + (optional) YOLO
    print(f"[timeline] loading model {model_key} on {device}")
    processor, model = load_model(model_key, device=device)

    yolo_estimator = None
    needs_yolo = any(
        m in {"yolo_pose_15f_30hz", "yolo_both", "text_only", "yolo_text_rgb"}
        for m in modes
    )
    if needs_yolo:
        from benchmark.yolo_pose import YoloPoseEstimator
        yolo_estimator = YoloPoseEstimator(device=device)
        print("[timeline] YOLO estimator ready")

    # Prepare per-mode outputs
    writers: dict[str, AnnotatedWriter] = {}
    timelines: dict[str, list[dict]] = {m: [] for m in modes}
    output_fps = source_fps  # write the same temporal density as the source

    yolo_overlay_modes = {"yolo_pose_15f_30hz", "yolo_both", "text_only"}
    for m in modes:
        out_path = out_dir / f"annotated_{m}.mp4"
        with_yolo = (m in yolo_overlay_modes) and (yolo_estimator is not None)
        writers[m] = AnnotatedWriter(out_path, width, height, output_fps, with_yolo=with_yolo)

    # Pre-cache window frames (BGR) for overlay rendering — re-read every
    # window since we don't store the whole video in memory.
    overlay_cap = cv2.VideoCapture(str(video_path))

    for w_i, start in enumerate(starts, 1):
        end = start + window_frames
        t_start = start / source_fps
        t_end = end / source_fps

        # Predict for each mode
        for mode_str in modes:
            mode = InferenceMode(mode_str)
            frames_vlm, extra, _rgb_overlay = prepare_window_frames(
                mode, cap, source_fps, start, window_frames, yolo_estimator,
                depth_cap=depth_cap,
            )

            content = build_labeled_prompt(
                skill_names, mode, refs_by_skill,
                frames=frames_vlm, yolo_text=extra.get("yolo_text", ""),
            )
            messages = build_messages(content)

            try:
                raw, latency_ms = run_inference(processor, model, messages, max_new_tokens)
                pred = match_skill(raw, skill_names)
            except Exception as exc:
                raw = f"<error: {exc!r}>"
                latency_ms = 0.0
                pred = "standing still"

            gt = annotations.get(w_i - 1)
            entry = {
                "window_idx": w_i - 1,
                "start_frame": start,
                "end_frame": min(end, total_frames),
                "start_time_s": round(t_start, 3),
                "end_time_s": round(t_end, 3),
                "predicted_skill": pred,
                "raw_response": raw,
                "latency_ms": round(latency_ms, 1),
            }
            if gt is not None:
                entry["ground_truth"] = gt
                entry["correct"] = (pred == gt)
            timelines[mode_str].append(entry)

            print(
                f"[{w_i}/{len(starts)}] t={t_start:5.2f}-{t_end:5.2f}s "
                f"mode={mode_str:20s} -> {pred:14s} ({latency_ms:5.0f}ms)  raw={raw[:30]!r}"
            )

        # After all modes for this window have a prediction, overlay and write
        # window-frames-worth of source frames per mode.
        overlay_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        window_bgr_frames: list[np.ndarray] = []
        for _ in range(end - start):
            ret, bgr = overlay_cap.read()
            if not ret:
                break
            window_bgr_frames.append(bgr)

        # Compute per-frame YOLO skeleton once per window (used by all
        # yolo-overlay modes).
        skeleton_bgrs: list[np.ndarray] = []
        if yolo_estimator is not None and any(m in yolo_overlay_modes for m in modes):
            for bgr in window_bgr_frames:
                pose = yolo_estimator.estimate(bgr)
                if pose is None:
                    skeleton_bgrs.append(np.zeros_like(bgr))
                else:
                    stick = yolo_estimator.render_stick_figure(pose, bgr.shape[1], bgr.shape[0])
                    skeleton_bgrs.append(cv2.cvtColor(np.array(stick), cv2.COLOR_RGB2BGR))

        for mode_str in modes:
            pred = timelines[mode_str][-1]["predicted_skill"]
            label = f"{pred}"
            sub = f"mode={mode_str}  t={t_start:.2f}-{t_end:.2f}s  model={model_key}"
            w_obj = writers[mode_str]
            for i, bgr in enumerate(window_bgr_frames):
                skel = skeleton_bgrs[i] if (w_obj.with_yolo and i < len(skeleton_bgrs)) else None
                w_obj.write(bgr, label, sub, skeleton_bgr=skel)

    cap.release()
    overlay_cap.release()
    if depth_cap is not None:
        depth_cap.release()
    for w in writers.values():
        w.close()

    # Persist per-mode timelines + a combined summary
    per_mode_accuracy: dict[str, dict] = {}
    for m, tl in timelines.items():
        mode_metrics = _mode_accuracy(tl, skill_names) if annotations else None
        per_mode_accuracy[m] = mode_metrics or {}
        payload = {
            "video": str(video_path),
            "model": model_key,
            "mode": m,
            "ref_source": ref_source,
            "skills": skill_names,
            "window_frames": window_frames,
            "stride_frames": stride_frames,
            "source_fps": source_fps,
            "predictions": tl,
        }
        if mode_metrics:
            payload["metrics"] = mode_metrics
        with open(out_dir / f"timeline_{m}.json", "w") as fh:
            json.dump(payload, fh, indent=2)

    summary = {
        "video": str(video_path),
        "model": model_key,
        "modes": modes,
        "ref_source": ref_source,
        "skills": skill_names,
        "window_frames": window_frames,
        "stride_frames": stride_frames,
        "source_fps": source_fps,
        "n_windows": len(starts),
        "annotations_source": str(annotations_path) if annotations_path else None,
        "n_annotated_windows": len(annotations),
        "per_mode_accuracy": per_mode_accuracy,
        "outputs": {
            m: {
                "video": f"annotated_{m}.mp4",
                "timeline": f"timeline_{m}.json",
            }
            for m in modes
        },
    }
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    if annotations:
        print("\n" + "=" * 60)
        print(f"ACCURACY (vs {annotations_path.name}, {len(annotations)} labeled windows)")
        print("=" * 60)
        for m in modes:
            met = per_mode_accuracy.get(m) or {}
            if met.get("n_labeled"):
                print(
                    f"  {m:24s}  acc={met['accuracy']:.1%}  "
                    f"({met['n_correct']}/{met['n_labeled']})"
                )

    print(f"\n[timeline] wrote results to {out_dir}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="Input RGB video")
    p.add_argument("--skills-json", default="skills/skills.json")
    p.add_argument("--target-skills", default=",".join(DEFAULT_TARGET_SKILLS))
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--window-frames", type=int, default=DEFAULT_WINDOW_FRAMES)
    p.add_argument("--stride-frames", type=int, default=DEFAULT_STRIDE_FRAMES)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--output-dir", default=None,
                   help="Output dir (default: benchmark_results/timeline_<ts>)")
    p.add_argument("--annotations", default=None,
                   help="Optional path to annotations JSON from annotate_video.py. "
                        "When provided, per-window ground truth + correctness are "
                        "written into each timeline_<mode>.json and per-mode "
                        "accuracy is summarized in summary.json.")
    p.add_argument("--depth-video", default=None,
                   help="Optional depth video path (colorized .mp4). Required "
                        "when running rgbd_15f_30hz. If omitted, the timeline "
                        "tries the rgb_*→depth_* sibling filename next to --video.")
    p.add_argument("--ref-source", default="ai_generated",
                   choices=list(REF_SOURCES),
                   help="Which reference image to inject per skill: "
                        "none (text-only), ai_generated (reference_image), "
                        "real (real_image).")
    args = p.parse_args()

    target_skills = [s.strip() for s in args.target_skills.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("benchmark_results") / f"timeline_{ts}"

    run_timeline(
        video_path=Path(args.video).resolve(),
        out_dir=out_dir.resolve(),
        skills_json=Path(args.skills_json).resolve(),
        target_skills=target_skills,
        modes=modes,
        model_key=args.model,
        device=args.device,
        window_frames=args.window_frames,
        stride_frames=args.stride_frames,
        max_new_tokens=args.max_new_tokens,
        annotations_path=Path(args.annotations).resolve() if args.annotations else None,
        ref_source=args.ref_source,
        depth_video_path=Path(args.depth_video).resolve() if args.depth_video else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
