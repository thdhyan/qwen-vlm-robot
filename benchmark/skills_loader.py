"""Skills loader: reads skills.json and provides helpers for reference images."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class SkillDef:
    name: str
    folder: str
    is_active: bool
    reference_image: Optional[str]
    category: str
    spatial_pair: Optional[str]
    base_path: Path  # absolute path to skills/{folder}/
    real_image: Optional[str] = None  # relative path under base_path, or None
    real_video: Optional[str] = None  # relative path under base_path, or None


def load_skills(
    skills_json_path: str,
    filter_categories: list[str] | None = None,
    filter_names: list[str] | None = None,
    active_only: bool = True,
) -> list[SkillDef]:
    """Load skill definitions from a skills.json file.

    Args:
        skills_json_path: Absolute or relative path to skills.json.
        filter_categories: If provided, only include skills whose category is in this list.
        filter_names: If provided, only include skills whose name is in this list.
        active_only: If True (default), skip skills with is_active=False.

    Returns:
        List of SkillDef instances with resolved base_path.
    """
    skills_json_path = Path(skills_json_path).resolve()
    skills_root = skills_json_path.parent

    with open(skills_json_path, "r") as fh:
        data = json.load(fh)

    result: list[SkillDef] = []
    for entry in data["skills"]:
        if active_only and not entry["is_active"]:
            continue
        if filter_categories is not None and entry["category"] not in filter_categories:
            continue
        if filter_names is not None and entry["name"] not in filter_names:
            continue

        result.append(
            SkillDef(
                name=entry["name"],
                folder=entry["folder"],
                is_active=entry["is_active"],
                reference_image=entry.get("reference_image"),
                category=entry["category"],
                spatial_pair=entry.get("spatial_pair"),
                base_path=(skills_root / entry["folder"]).resolve(),
                real_image=entry.get("real_image"),
                real_video=entry.get("real_video"),
            )
        )

    return result


def get_reference_images(skill: SkillDef, img_config: str, skills_root: str) -> list:
    """Return a list of PIL.Image objects for the given skill and image config.

    Args:
        skill: A SkillDef instance.
        img_config: One of "no_reference", "ai_generated", "real_single", "real_video".
        skills_root: Absolute path to the skills/ directory.

    Returns:
        List of PIL.Image objects. Empty list if config is "no_reference", file is
        missing, or file is zero-byte.
    """
    from PIL import Image

    if img_config == "no_reference":
        return []

    skills_root_path = Path(skills_root).resolve()
    skill_dir = skills_root_path / skill.folder

    if img_config == "ai_generated":
        img_path = skill_dir / "ai_generated" / f"{skill.folder}_ai.jpg"
        return _load_single_image(img_path)

    if img_config == "real_single":
        img_path = skill_dir / "real_single" / f"{skill.folder}_real.jpg"
        return _load_single_image(img_path)

    if img_config == "real_video":
        video_path = skill_dir / "real_video" / f"{skill.folder}_real.mp4"
        return _extract_video_frames(video_path, max_frames=8)

    raise ValueError(f"Unknown img_config: {img_config!r}")


def _load_single_image(path: Path) -> list:
    """Load a single image file as a PIL.Image. Returns [] if missing or zero-byte."""
    from PIL import Image

    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        img = Image.open(path).convert("RGB")
        img.load()  # force decode
        return [img]
    except Exception:
        return []


def _extract_video_frames(path: Path, max_frames: int = 8) -> list:
    """Extract up to max_frames evenly spaced frames from a video file.

    Returns a list of PIL.Image objects. Returns [] if file is missing or zero-byte.
    """
    import cv2
    from PIL import Image

    if not path.exists() or path.stat().st_size == 0:
        return []

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    # Compute evenly spaced indices
    n = min(max_frames, total_frames)
    if n == 1:
        indices = [0]
    else:
        step = (total_frames - 1) / (n - 1)
        indices = [round(i * step) for i in range(n)]

    frames: list = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    cap.release()
    return frames


def get_active_skill_names(skills_json_path: str) -> list[str]:
    """Convenience function: return names of all active skills from skills.json."""
    return [s.name for s in load_skills(skills_json_path, active_only=True)]
