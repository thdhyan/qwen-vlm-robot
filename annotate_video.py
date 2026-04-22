#!/usr/bin/env python3
"""Manual ground-truth annotation tool for video windows.

Steps through a video window-by-window (matching the timeline windowing used
by run_video_timeline.py) and asks the user to press a number key to label
the currently displayed window. Writes a JSON file with the same schema as
timeline_<mode>.json so it can be diffed against VLM predictions.

Keys:
  1..9, 0   assign the N-th skill (0 = 10th) to the current window
  SPACE     replay the current window
  n / →     next window (must have been labeled)
  b / ←     previous window
  u         undo label for current window
  s         save annotations now
  q / ESC   save and quit
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2

from benchmark.skills_loader import load_skills


DEFAULT_SKILLS = ["standing still", "left wave", "right wave"]
DEFAULT_WINDOW_FRAMES = 30
DEFAULT_STRIDE_FRAMES = 30
PLAYBACK_FPS = 30.0


def _load_window_frames(cap: cv2.VideoCapture, start: int, size: int) -> list:
    """Read `size` BGR frames starting at `start`. Shorter lists possible at EOF."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(size):
        ret, bgr = cap.read()
        if not ret:
            break
        frames.append(bgr)
    return frames


def _render(frame, width: int, height: int, banner_h: int, text_lines: list[str]):
    import numpy as np
    canvas = np.zeros((height + banner_h, width, 3), dtype=np.uint8)
    canvas[:height] = frame
    cv2.rectangle(canvas, (0, height), (width, height + banner_h), (28, 28, 28), -1)
    y = height + 22
    for i, line in enumerate(text_lines):
        color = (0, 255, 255) if i == 0 else (200, 200, 200)
        scale = 0.7 if i == 0 else 0.45
        thick = 2 if i == 0 else 1
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)
        y += 20 if i == 0 else 16
    return canvas


def annotate(
    video_path: Path,
    out_path: Path,
    skills: list[str],
    window_frames: int,
    stride_frames: int,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    starts = list(range(0, max(1, total - window_frames + 1), stride_frames))
    labels: list[str | None] = [None] * len(starts)

    # Resume from prior save if present
    if out_path.exists():
        try:
            prior = json.loads(out_path.read_text())
            by_idx = {p["window_idx"]: p.get("label") for p in prior.get("annotations", [])}
            for i in range(len(labels)):
                if i in by_idx and by_idx[i] in skills:
                    labels[i] = by_idx[i]
            print(f"[annotate] resumed: {sum(l is not None for l in labels)}/{len(labels)} labeled")
        except Exception as e:
            print(f"[annotate] could not resume ({e}); starting fresh")

    banner_h = 24 + 16 * (2 + len(skills))
    window_delay_ms = int(1000.0 / PLAYBACK_FPS)

    window_name = f"annotate: {video_path.name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    idx = 0
    while 0 <= idx < len(starts):
        start = starts[idx]
        end = min(start + window_frames, total)
        frames = _load_window_frames(cap, start, window_frames)
        if not frames:
            break

        # Loop playback of the window until user presses a key
        hud: list[str] = []
        while True:
            labeled = sum(l is not None for l in labels)
            current_label = labels[idx] or "—"
            hud = [
                f"window {idx+1}/{len(starts)}  t={start/src_fps:.2f}-{end/src_fps:.2f}s  label: {current_label}",
                f"progress: {labeled}/{len(labels)} labeled",
                "press: " + "  ".join(f"[{(i+1)%10}] {s}" for i, s in enumerate(skills)),
                "space=replay  n/->next  b/<-back  u=undo  s=save  q=save&quit",
            ]

            for bgr in frames:
                canvas = _render(bgr, width, height, banner_h, hud)
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(window_delay_ms) & 0xFFFF
                if key != 0xFFFF:
                    break
            else:
                # no key pressed during loop — wait indefinitely on last frame
                key = cv2.waitKey(0) & 0xFFFF

            # Handle key
            if key in (ord("q"), 27):  # q or ESC
                _save(out_path, video_path, src_fps, window_frames, stride_frames,
                      starts, labels, skills)
                cap.release()
                cv2.destroyAllWindows()
                return

            if key == ord("s"):
                _save(out_path, video_path, src_fps, window_frames, stride_frames,
                      starts, labels, skills)
                continue  # stay on current window

            if key == ord(" "):
                continue  # replay

            if key == ord("u"):
                labels[idx] = None
                continue

            if key in (ord("b"), 81, 2):  # b or left arrow
                if idx > 0:
                    idx -= 1
                break

            if key in (ord("n"), 83, 3):  # n or right arrow
                if labels[idx] is None:
                    print("[annotate] must label current window first (or press 'u' to skip)")
                    continue
                idx += 1
                break

            # Digit → assign i-th skill (1..9, 0=10th)
            if ord("0") <= key <= ord("9"):
                digit = (key - ord("0") - 1) % 10  # 1 -> 0, 0 -> 9
                if 0 <= digit < len(skills):
                    labels[idx] = skills[digit]
                    print(f"[annotate] window {idx+1}: {skills[digit]}")
                    idx += 1
                    break
                else:
                    print(f"[annotate] digit {digit+1} out of range (have {len(skills)} skills)")
                continue

    _save(out_path, video_path, src_fps, window_frames, stride_frames,
          starts, labels, skills)
    cap.release()
    cv2.destroyAllWindows()
    print(f"[annotate] saved {out_path}")


def _save(out_path: Path, video_path: Path, src_fps: float,
          window_frames: int, stride_frames: int,
          starts: list[int], labels: list[str | None], skills: list[str]) -> None:
    annotations = []
    for i, start in enumerate(starts):
        annotations.append({
            "window_idx": i,
            "start_frame": start,
            "end_frame": start + window_frames,
            "start_time_s": round(start / src_fps, 3),
            "end_time_s": round((start + window_frames) / src_fps, 3),
            "label": labels[i],
        })
    out = {
        "video": str(video_path),
        "skills": skills,
        "window_frames": window_frames,
        "stride_frames": stride_frames,
        "source_fps": src_fps,
        "n_windows": len(starts),
        "n_labeled": sum(l is not None for l in labels),
        "saved_at": datetime.now().isoformat(),
        "annotations": annotations,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--output", default=None,
                   help="Output JSON path (default: <video>.annotations.json)")
    p.add_argument("--skills", default=",".join(DEFAULT_SKILLS),
                   help="Comma-separated skill names in order; key [i] labels skill #i")
    p.add_argument("--from-skills-json", default=None,
                   help="Load skill list from skills.json (filtered by --skill-names or active_only)")
    p.add_argument("--skill-names", default=None,
                   help="Comma-separated names to filter --from-skills-json (otherwise active_only=true)")
    p.add_argument("--window-frames", type=int, default=DEFAULT_WINDOW_FRAMES)
    p.add_argument("--stride-frames", type=int, default=DEFAULT_STRIDE_FRAMES)
    args = p.parse_args()

    video = Path(args.video).resolve()
    if not video.exists():
        print(f"ERROR: video not found: {video}", file=sys.stderr)
        return 1

    if args.from_skills_json:
        names = [n.strip() for n in args.skill_names.split(",")] if args.skill_names else None
        defs = load_skills(args.from_skills_json, filter_names=names, active_only=True)
        skills = [s.name for s in defs]
    else:
        skills = [s.strip() for s in args.skills.split(",") if s.strip()]

    if not skills:
        print("ERROR: no skills", file=sys.stderr)
        return 1
    if len(skills) > 10:
        print("ERROR: max 10 skills (number keys)", file=sys.stderr)
        return 1

    out = Path(args.output) if args.output else video.with_suffix(".annotations.json")

    print(f"[annotate] video={video}")
    print(f"[annotate] skills (press digit to label):")
    for i, s in enumerate(skills):
        print(f"  [{(i+1) % 10}] {s}")
    print(f"[annotate] output={out}")
    print(f"[annotate] window={args.window_frames} stride={args.stride_frames}")

    annotate(video, out, skills, args.window_frames, args.stride_frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
