"""Frame extraction and preparation for each inference mode."""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from enum import Enum

from benchmark.prompt_builder import InferenceMode


def extract_rgb_frames(
    video_path: str, n_frames: int, fps: float
) -> list[Image.Image]:
    """Extract n_frames from a video at the target fps rate.

    Calculates source frame indices based on the ratio of the source video fps
    to the requested fps, then reads exactly those frames.

    Args:
        video_path: Path to the source video file.
        n_frames: Number of frames to extract.
        fps: Desired sampling rate in Hz.

    Returns:
        List of PIL RGB images (length <= n_frames depending on video length).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # How many source frames to skip between each sample
    step = max(1, round(source_fps / fps))

    frames: list[Image.Image] = []
    current_index = 0
    target_indices = [step * i for i in range(n_frames)]

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_pos = 0

    for target in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    cap.release()
    return frames


def extract_depth_frames(
    depth_video_path: str, n_frames: int, fps: float
) -> list[Image.Image]:
    """Extract n_frames from a colorized depth video at the target fps rate.

    Identical sampling logic to extract_rgb_frames; depth frames are assumed
    to already be colorized (e.g. via cv2.applyColorMap or equivalent).

    Args:
        depth_video_path: Path to the colorized depth video file.
        n_frames: Number of frames to extract.
        fps: Desired sampling rate in Hz.

    Returns:
        List of PIL RGB images converted from the depth video.
    """
    cap = cv2.VideoCapture(depth_video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open depth video: {depth_video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / fps))

    frames: list[Image.Image] = []
    target_indices = [step * i for i in range(n_frames)]

    for target in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    cap.release()
    return frames


def interleave_frames(
    rgb_frames: list[Image.Image], other_frames: list[Image.Image]
) -> list[Image.Image]:
    """Interleave two frame lists: [rgb[0], other[0], rgb[1], other[1], ...].

    Truncates to the shorter of the two lists.

    Args:
        rgb_frames: Primary (RGB) frames.
        other_frames: Secondary frames (depth, pose skeletons, etc.).

    Returns:
        Interleaved list of PIL images.
    """
    result: list[Image.Image] = []
    for r, o in zip(rgb_frames, other_frames):
        result.append(r)
        result.append(o)
    return result


def prepare_frames(
    mode: InferenceMode,
    video_source: str,
    depth_source: str | None = None,
    yolo_estimator=None,
    start_frame: int = 0,
) -> tuple[list[Image.Image], dict]:
    """Dispatch frame preparation to the correct logic for each inference mode.

    Args:
        mode: Which inference mode to prepare frames for.
        video_source: Path to the primary (RGB) video file.
        depth_source: Path to the depth video file (required for RGBD mode).
        yolo_estimator: YoloPoseEstimator instance (required for YOLO modes).
        start_frame: Source frame index to begin extraction from, allowing
            different trials/repetitions to be drawn from the same video.

    Returns:
        Tuple of (frames_for_vlm, extra_context) where frames_for_vlm is the
        list of PIL images to pass in the "video" content field, and
        extra_context is a dict that may contain "yolo_text".

    Raises:
        ValueError: If required sources/estimators are not provided for a mode.
    """
    if mode == InferenceMode.RGB_5F_5HZ:
        frames = _extract_from(video_source, n_frames=5, fps=5.0, start=start_frame)
        return frames, {}

    elif mode == InferenceMode.RGB_15F_30HZ:
        frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        return frames, {}

    elif mode == InferenceMode.RGBD_15F_30HZ:
        if depth_source is None:
            raise ValueError("depth_source is required for RGBD_15F_30HZ mode")
        rgb_frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        depth_frames = _extract_depth_from(depth_source, n_frames=15, fps=30.0, start=start_frame)
        frames = interleave_frames(rgb_frames, depth_frames)
        return frames, {}

    elif mode == InferenceMode.YOLO_POSE_15F_30HZ:
        if yolo_estimator is None:
            raise ValueError("yolo_estimator is required for YOLO_POSE_15F_30HZ mode")
        rgb_frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        stick_frames = _render_pose_frames(rgb_frames, yolo_estimator)
        frames = interleave_frames(rgb_frames, stick_frames)
        return frames, {}

    elif mode == InferenceMode.YOLO_TEXT_RGB:
        if yolo_estimator is None:
            raise ValueError("yolo_estimator is required for YOLO_TEXT_RGB mode")
        rgb_frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        yolo_text = _text_from_middle_frame(rgb_frames, yolo_estimator)
        return rgb_frames, {"yolo_text": yolo_text}

    elif mode == InferenceMode.TEXT_ONLY:
        if yolo_estimator is None:
            raise ValueError("yolo_estimator is required for TEXT_ONLY mode")
        rgb_frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        yolo_text = _text_from_middle_frame(rgb_frames, yolo_estimator)
        return [], {"yolo_text": yolo_text}

    elif mode == InferenceMode.YOLO_BOTH:
        if yolo_estimator is None:
            raise ValueError("yolo_estimator is required for YOLO_BOTH mode")
        rgb_frames = _extract_from(video_source, n_frames=15, fps=30.0, start=start_frame)
        stick_frames, yolo_text = _render_all_and_middle_text(rgb_frames, yolo_estimator)
        frames = interleave_frames(rgb_frames, stick_frames)
        return frames, {"yolo_text": yolo_text}

    else:
        raise ValueError(f"Unknown inference mode: {mode}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _open_cap_at(video_path: str, start_frame: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    return cap


def _extract_from(
    video_path: str, n_frames: int, fps: float, start: int = 0
) -> list[Image.Image]:
    """Extract frames starting at `start` source frame index."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / fps))

    frames: list[Image.Image] = []
    target_indices = [start + step * i for i in range(n_frames)]

    for target in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    cap.release()
    return frames


def _extract_depth_from(
    depth_video_path: str, n_frames: int, fps: float, start: int = 0
) -> list[Image.Image]:
    """Extract depth frames starting at `start` source frame index."""
    cap = cv2.VideoCapture(depth_video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open depth video: {depth_video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / fps))

    frames: list[Image.Image] = []
    target_indices = [start + step * i for i in range(n_frames)]

    for target in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    cap.release()
    return frames


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to OpenCV BGR ndarray."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _render_pose_frames(
    rgb_frames: list[Image.Image], yolo_estimator
) -> list[Image.Image]:
    """Run YOLO on each frame and render stick figures."""
    stick_frames: list[Image.Image] = []
    for pil in rgb_frames:
        bgr = _pil_to_bgr(pil)
        pose = yolo_estimator.estimate(bgr)
        if pose is not None:
            w, h = pil.size
            stick = yolo_estimator.render_stick_figure(pose, w, h)
        else:
            # Black placeholder if no person detected
            w, h = pil.size
            stick = Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))
        stick_frames.append(stick)
    return stick_frames


def _text_from_middle_frame(
    rgb_frames: list[Image.Image], yolo_estimator
) -> str:
    """Run YOLO on the middle frame and return formatted joints text."""
    if not rgb_frames:
        return ""
    mid = rgb_frames[len(rgb_frames) // 2]
    bgr = _pil_to_bgr(mid)
    pose = yolo_estimator.estimate(bgr)
    if pose is None:
        return ""
    return yolo_estimator.format_joints_text(pose)


def _render_all_and_middle_text(
    rgb_frames: list[Image.Image], yolo_estimator
) -> tuple[list[Image.Image], str]:
    """Render stick figures for all frames; extract text from middle frame."""
    stick_frames = _render_pose_frames(rgb_frames, yolo_estimator)
    yolo_text = _text_from_middle_frame(rgb_frames, yolo_estimator)
    return stick_frames, yolo_text
