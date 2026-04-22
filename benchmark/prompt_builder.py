"""Mode-specific prompt templates and message construction for VLM benchmarking."""

from enum import Enum
from PIL import Image


class InferenceMode(str, Enum):
    RGB_5F_5HZ = "rgb_5f_5hz"
    RGB_15F_30HZ = "rgb_15f_30hz"
    RGBD_15F_30HZ = "rgbd_15f_30hz"
    YOLO_POSE_15F_30HZ = "yolo_pose_15f_30hz"
    YOLO_TEXT_RGB = "yolo_text_rgb"
    YOLO_BOTH = "yolo_both"
    TEXT_ONLY = "text_only"


_MODE_PREFIXES = {
    InferenceMode.RGB_5F_5HZ: (
        "You are given 5 RGB frames spanning 1 second of video at 5 FPS.\n"
    ),
    InferenceMode.RGB_15F_30HZ: (
        "You are given 15 RGB frames spanning 0.5 seconds of video at 30 FPS.\n"
    ),
    InferenceMode.RGBD_15F_30HZ: (
        "You are given interleaved RGB and Depth frames (15 pairs). "
        "Odd frames are RGB, even frames are colorized depth maps (blue=close, red=far).\n"
    ),
    InferenceMode.YOLO_POSE_15F_30HZ: (
        "You are given interleaved RGB and pose skeleton frames. "
        "Skeleton frames show detected human joints as colored lines on black background.\n"
    ),
    InferenceMode.YOLO_TEXT_RGB: (
        "You are given RGB frames and detected human pose joint positions.\n"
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
    "REQUIREMENTS:\n"
    "1. The entire human body must be COMPLETELY visible\n"
    "2. Pay careful attention to LEFT vs RIGHT when applicable\n"
    "3. If unsure, respond with: standing still\n\n"
    "Available skills:\n"
    "{skills_str}\n\n"
    "Respond with ONLY the skill name. No explanation."
)


def build_prompt(
    skills: list[str],
    mode: InferenceMode,
    reference_images: list[Image.Image],
    extra_context: dict | None = None,
) -> list[dict]:
    """Build the content list for a user message.

    Returns a list of content dicts suitable for use as the "content" field
    of a {"role": "user", ...} message passed to a VLM processor.

    Args:
        skills: Ordered list of skill names the model may predict.
        mode: Which inference mode is being used (determines prompt prefix).
        reference_images: Optional reference images for the expected action.
        extra_context: Arbitrary key/value data; must contain "frames" (list
            of PIL.Image) and, for YOLO text modes, "yolo_text" (str).

    Returns:
        List of content dicts: video entry, optional image entries, text entry.
    """
    if extra_context is None:
        extra_context = {}

    frames: list[Image.Image] = extra_context.get("frames", [])
    yolo_text: str = extra_context.get("yolo_text", "")

    # --- mode prefix ---
    prefix_template = _MODE_PREFIXES[mode]
    if "{yolo_text}" in prefix_template:
        prefix = prefix_template.format(yolo_text=yolo_text)
    else:
        prefix = prefix_template

    # --- reference image context text ---
    ref_text = ""
    if len(reference_images) == 1:
        ref_text = "Reference image of the expected action is provided.\n"
    elif len(reference_images) > 1:
        ref_text = "Multiple reference images/frames of the expected action are provided.\n"

    # --- base prompt ---
    skills_str = " | ".join(skills)
    base = _BASE_PROMPT.format(skills_str=skills_str)

    full_prompt_text = prefix + ref_text + base

    # --- assemble content list ---
    content: list[dict] = []

    # Video frames — skip the video entry entirely for text-only modes
    if frames:
        content.append({"type": "video", "video": frames})

    # Reference images
    for img in reference_images:
        content.append({"type": "image", "image": img})

    # Text
    content.append({"type": "text", "text": full_prompt_text})

    return content


def build_messages(content: list[dict]) -> list[dict]:
    """Wrap a content list in a single user message."""
    return [{"role": "user", "content": content}]
