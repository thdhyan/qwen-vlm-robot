# Memory Transfer Notes

This file mirrors key memory notes for easy repo transfer.

## User Preference
- Mirror every memory note as a `.md` file in project folder.

## Repo Notes: RealSense
- Intel RealSense D435I in this repo environment works with color=bgr8, depth=z16, 640x480@30.
- Requesting 640x480@5 for both streams can fail with "Couldn't resolve requests".
- Keep camera stream mode separate from app buffer FPS; downsample in app loop.
