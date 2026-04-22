#!/usr/bin/env python3
"""
Record RGB and depth streams from RealSense camera to .mp4 files.
Depth is saved as colorized (jet colormap) video for MP4 compatibility.
Raw depth frames are also optionally saved as .npy for later use.

Usage:
    python record_realsense.py                        # record until Ctrl+C
    python record_realsense.py --duration 10          # record 10 seconds
    python record_realsense.py --output-dir ./clips   # custom output dir
    python record_realsense.py --save-raw-depth       # also save raw .npy depth
"""

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def parse_args():
    parser = argparse.ArgumentParser(description="Record RealSense RGB + depth to MP4")
    parser.add_argument("--duration", type=float, default=None,
                        help="Recording duration in seconds (default: until Ctrl+C)")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="Output directory for recordings (default: current dir)")
    parser.add_argument("--width", type=int, default=640, help="Frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate (default: 30)")
    parser.add_argument("--save-raw-depth", action="store_true",
                        help="Also save raw depth frames as .npy file")
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rgb_path   = str(output_dir / f"rgb_{timestamp}.mp4")
    depth_path = str(output_dir / f"depth_{timestamp}.mp4")
    raw_depth_path = str(output_dir / f"depth_raw_{timestamp}.npy") if args.save_raw_depth else None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    rgb_writer   = cv2.VideoWriter(rgb_path,   fourcc, args.fps, (args.width, args.height))
    depth_writer = cv2.VideoWriter(depth_path, fourcc, args.fps, (args.width, args.height))

    if not rgb_writer.isOpened() or not depth_writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter — check codec/path")

    # Configure RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16,  args.fps)

    colorizer = rs.colorizer()
    colorizer.set_option(rs.option.color_scheme, 0)  # Jet colormap

    align = rs.align(rs.stream.color)  # align depth to color frame

    raw_depth_frames = [] if args.save_raw_depth else None

    print(f"Starting pipeline — {args.width}x{args.height} @ {args.fps}fps")
    profile = pipeline.start(config)
    device = profile.get_device()
    print(f"Device: {device.get_info(rs.camera_info.name)}")
    print(f"RGB  -> {rgb_path}")
    print(f"Depth-> {depth_path}")
    if raw_depth_path:
        print(f"Raw  -> {raw_depth_path}")
    print("Press q in preview window or Ctrl+C to stop.\n")

    # Create window before the loop so it appears immediately
    win = "RealSense — RGB | Depth  (q = stop)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width * 2, args.height)

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            elapsed = time.time() - start_time
            if args.duration and elapsed >= args.duration:
                break

            frames = pipeline.wait_for_frames(timeout_ms=5000)
            aligned = align.process(frames)

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # RGB (already BGR for cv2)
            color_image = np.asanyarray(color_frame.get_data())

            # Colorized depth: rs.colorizer outputs RGB — convert to BGR for cv2
            depth_rgb = np.asanyarray(colorizer.colorize(depth_frame).get_data())
            depth_colorized = cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR)

            rgb_writer.write(color_image)
            depth_writer.write(depth_colorized)

            if raw_depth_frames is not None:
                raw_depth_frames.append(np.asanyarray(depth_frame.get_data()).copy())

            frame_count += 1

            # Live preview — side by side
            preview = np.hstack([color_image, depth_colorized])
            cv2.imshow(win, preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nStopped by q.")
                break

            if frame_count % args.fps == 0:
                print(f"  {elapsed:.1f}s — {frame_count} frames", end="\r")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        pipeline.stop()
        rgb_writer.release()
        depth_writer.release()
        cv2.destroyAllWindows()

        if raw_depth_frames:
            print(f"Saving raw depth stack ({len(raw_depth_frames)} frames)...")
            np.save(raw_depth_path, np.stack(raw_depth_frames, axis=0))
            print(f"Raw depth saved -> {raw_depth_path}")

        duration = time.time() - start_time
        actual_fps = frame_count / duration if duration > 0 else 0
        print(f"\nDone. {frame_count} frames in {duration:.1f}s ({actual_fps:.1f} fps)")
        print(f"RGB   : {rgb_path}")
        print(f"Depth : {depth_path}")


if __name__ == "__main__":
    main()
