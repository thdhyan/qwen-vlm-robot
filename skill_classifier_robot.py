#!/usr/bin/env python3
"""
Integrated Qwen3-VL skill classifier + Unitree G1 robot controller.

Pipeline:
1. Capture RGB+Depth frames from RealSense into rolling 1-second buffer
2. Every inference_interval seconds: predict skill from buffer using Qwen3-VL
3. Execute predicted skill on Unitree G1 robot (with state machine safety)
4. Visualize buffer frames + prediction in OpenCV window
"""

import cv2
import numpy as np
import time
import threading
import argparse
import sys
from pathlib import Path

# Import from local modules
from qwen3_rolling_realsense import (
    VLMSkillClassifier,
    RollingFrameBuffer,
    RealSenseStream,
    Visualizer,
)
from unitree_controller import UnitreeController, RobotState


def run(args):
    """Main integration loop."""
    # Load skills list
    skills_path = Path(args.skills_file)
    if not skills_path.exists():
        print(f"Skills file not found: {skills_path}")
        return
    skills = [l.strip() for l in skills_path.read_text().splitlines() if l.strip()]
    print(f"Skills ({len(skills)}): {skills}")

    # Initialize RealSense stream
    try:
        realsense = RealSenseStream(
            fps=args.camera_fps,
            width=args.width,
            height=args.height,
        )
    except Exception as e:
        print(f"Failed to initialize RealSense: {e}")
        return

    # Initialize Unitree controller
    try:
        controller = UnitreeController(network_interface=args.network_interface)
    except Exception as e:
        print(f"Failed to initialize Unitree controller: {e}")
        realsense.stop()
        return

    # Rolling buffer: fps * buffer_secs frames
    buf_maxlen = max(2, int(args.fps * args.buffer_secs))
    print(f"Buffer: {buf_maxlen} frames @ {args.fps} FPS = {args.buffer_secs}s")
    buffer = RollingFrameBuffer(maxlen=buf_maxlen)

    # Load VLM classifier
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

                # Execute skill on robot
                try:
                    executed = controller.execute_skill(skill)
                    if executed:
                        print(f"[ROBOT] {skill} - executed (state: {controller.get_state().value})")
                except Exception as e:
                    print(f"[ROBOT] {skill} - execution error: {e}")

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
    print(f"Robot controller initialized with state: {controller.get_state().value}")
    print(f"Warning: Ensure no obstacles around the robot during execution.")

    try:
        while running.is_set():
            rgb_bgr, depth_bgr = realsense.get_frame()
            if rgb_bgr is None:
                continue

            now = time.monotonic()

            # Push to buffer at target FPS
            if now - last_capture >= capture_interval:
                buffer.push(rgb_bgr, depth_bgr, now)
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
        realsense.stop()
        controller.shutdown()
        if viz:
            viz.close()
        print(f"Done. Captured {frame_count} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-VL skill classifier + Unitree G1 robot controller"
    )
    parser.add_argument(
        "--model", default="qwen3-8b", choices=["qwen3-8b", "qwen3-4b", "gemma4-e4b", "gemma4-e2b"],
        help="VLM backend: qwen3-8b | qwen3-4b | gemma4-e4b | gemma4-e2b"
    )
    parser.add_argument(
        "--fps", type=int, default=5,
        help="Frames per second pushed into rolling buffer"
    )
    parser.add_argument(
        "--camera-fps", type=int, default=30,
        help="RealSense stream FPS (camera mode). Keep this at 30 for max compatibility"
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
        "--network-interface", default="enp134s0",
        help="Network interface for Unitree SDK (default: enp134s0)"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Headless mode — no OpenCV window"
    )
    parser.add_argument(
        "--width", type=int, default=640,
        help="Camera resolution width"
    )
    parser.add_argument(
        "--height", type=int, default=480,
        help="Camera resolution height"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
