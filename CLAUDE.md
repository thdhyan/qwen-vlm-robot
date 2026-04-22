# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Qwen3 VLM + Unitree G1 Robot Integration:** Vision-based skill classifier for the Unitree G1 quadruped robot. Captures RGB+Depth video from Intel RealSense cameras, classifies robot behaviors using Vision Language Models (Qwen3-VL or Gemma4), and executes corresponding skills on the robot via a state machine controller.

## Architecture

### Main Components

**Entry Point & Integration:**
- `skill_classifier_robot.py` — Main integrated pipeline. Orchestrates RealSense capture → rolling buffer → VLM inference → robot execution in background threads. Run with `python skill_classifier_robot.py --help` for options.

**Core VLM Classifier + RealSense:**
- `qwen3_rolling_realsense.py` — Central module containing:
  - `RollingFrameBuffer` — Thread-safe FIFO buffer (maxlen=FPS*buffer_secs frames)
  - `RealSenseStream` — Pyrealsense2 wrapper. **Config:** color=bgr8, depth=z16, 640x480@30 FPS
  - `VLMSkillClassifier` — Loads Qwen3-VL or Gemma4 from HuggingFace, performs inference
  - `Visualizer` — Real-time OpenCV display of buffer frames + predictions

**Robot Control:**
- `unitree_controller.py` — State machine for G1 arm + locomotion:
  - `RobotState` enum: STANDING, SITTING, UNKNOWN
  - `SKILL_MAP` dict: maps skill name → config (state_type, target_state, arm_action, needs_release)
  - `UnitreeController` class: manages clients (arm, loco), executes skills safely, enforces cooldown (2s)
  - Test runner: `python unitree_controller.py [interface]` lists and tests all skills with user approval

**Classifier Variants (experimental/legacy):**
- `qwen3_rolling_classifier.py` — Baseline rolling buffer (no RealSense, for recorded frames)
- `qwen3_rolling_shutter.py` — RGB+Depth interleaved frames for richer context
- `clip_sinusoidal_classifier.py` — CLIP-based skill classification
- `qwen_gemma_prompt_classifier.py` — Gemma4 variant
- `vision_skill_classifier.py` — Generic vision classifier foundation

**Utilities:**
- `test_skill_mapping.py` — Robot skill testing with per-skill user supervision. Requires `python test_skill_mapping.py [interface]` with human approval for each skill.
- `record_realsense.py` — Record RGB+Depth video from RealSense for offline testing

**Skills & Config:**
- `skills.txt` — Newline-delimited skill names (legacy, used by existing classifiers)
- `skills/skills.json` — Master skill registry with is_active, category, spatial_pair, reference_image fields
- `skills/<skill_folder>/` — Per-skill directories with `ai_generated/`, `real_single/`, `real_video/` subdirectories for reference images/videos

**Benchmarking System:**
- `benchmark/` — Python package for systematic VLM benchmarking
  - `model_registry.py` — Single source of truth for all VLM model configs (7 models, 4 families)
  - `skills_loader.py` — Loads skills.json, filters by name/category/active, resolves reference images
  - `prompt_builder.py` — Mode-specific prompt templates for 6 inference ablation modes
  - `inference_modes.py` — Frame extraction per mode (RGB, RGB+D, YOLO pose, YOLO text)
  - `yolo_pose.py` — YOLO v11 pose estimation: stick figures + pelvis-relative joint text
  - `benchmark_config.py` — Config dataclass + cross-product trial generation
  - `runner.py` — Main benchmark loop (model × mode × skill_config × repetition)
  - `metrics.py` — Accuracy, confusion matrix, spatial accuracy, latency stats
  - `results_writer.py` — JSON/CSV output to benchmark_results/
  - `create_skill_folders.py` — One-time: generates skill dirs + placeholder files
  - `configs/` — Preset benchmark configs (full, smoke test, spatial-only)
- `run_benchmark.py` — CLI entry point: `python run_benchmark.py --config benchmark/configs/quick_smoke.json`

## Key Technical Details

### VLM Models & Loading
- **Real-time classifiers:** Qwen3-VL-8B, Qwen3-VL-4B, Gemma4-E4B, Gemma4-E2B
- **Benchmark models:** Also includes Qwen2.5-VL-72B, Qwen2.5-VL-7B, Gemma3-27B (10x+ param ratios for scaling study)
- **Registry:** `benchmark/model_registry.py` is single source of truth; uses dynamic `getattr(transformers, cls_name)` loading
- Loaded via HuggingFace `AutoProcessor` + model class
- Device: `cpu` or `cuda` (via `--device` flag)
- Max tokens: 32 (forced output to skill name)

### Threading Model
- **Capture thread** (main): Reads RealSense @ camera_fps (fixed at 30), pushes sampled frames to buffer @ fps (default 5)
- **Inference thread** (background): Polls buffer every inference_interval seconds (default 1.0s), runs VLM, executes skill on robot
- **Display thread** (main): Updates OpenCV visualization in capture loop

### RealSense Camera Config
- **Working mode:** color=bgr8, depth=z16, 640x480@30 FPS
- **Gotcha:** Requesting 640x480@5 FPS for both streams can fail with "Couldn't resolve requests" — keep camera at 30, downsample in app loop
- Network interface: Default `enp134s0` (Unitree SDK requirement)

### Robot State Machine
- Arm skills require robot in STANDING state; will auto-stand if needed
- Skill cooldown (2s): prevents rapid re-execution of same skill
- Shutdown releases arm but keeps robot locked in standing (no damping)
- Skill execution can fail silently if config/action is unknown or state transition fails

### Buffer & Frame Sampling
- Rolling buffer depth: `fps * buffer_secs` frames (default: 5 * 1.0 = 5 frames)
- VLM sees: sampled frames from buffer @ ~uniform intervals
- Frames converted: BGR → RGB (for PIL), then RGB → PIL.Image for VLM input

## Running the Main Pipeline

```bash
# Basic: default model (qwen3-8b), RealSense, Unitree G1 robot
python skill_classifier_robot.py

# Custom model + parameters
python skill_classifier_robot.py \
  --model qwen3-4b \
  --fps 5 \
  --buffer-secs 1.0 \
  --inference-interval 2.0 \
  --device cuda \
  --width 640 \
  --height 480 \
  --network-interface enp134s0

# Headless (no display)
python skill_classifier_robot.py --no-display

# RealSense video capture only (for offline testing)
python record_realsense.py
```

## Running the Benchmark

```bash
# Dry-run: see all trial combos without running inference
python run_benchmark.py --config benchmark/configs/full_benchmark.json --dry-run

# Quick smoke test (1 model, 1 mode, 1 config)
python run_benchmark.py --config benchmark/configs/quick_smoke.json --device cpu

# Spatial ambiguity only (left/right skills across all models)
python run_benchmark.py --config benchmark/configs/spatial_only.json

# Override models or modes from CLI
python run_benchmark.py --config benchmark/configs/full_benchmark.json \
  --models qwen3-8b,gemma4-e4b \
  --modes rgb_5f_5hz,yolo_text_rgb

# Generate skill folder placeholders (one-time setup)
python -m benchmark.create_skill_folders
```

### Inference Mode Ablation
| Mode | Frames | What the VLM sees |
|------|--------|--------------------|
| `rgb_5f_5hz` | 5 RGB @ 5Hz | 1s temporal window, sparse |
| `rgb_15f_30hz` | 15 RGB @ 30Hz | 0.5s, dense motion |
| `rgbd_15f_30hz` | 15 RGB+D interleaved | Adds depth modality |
| `yolo_pose_15f_30hz` | 15 RGB + stick figures | Skeleton overlay |
| `yolo_text_rgb` | 15 RGB + joint text | Explicit joint coords |
| `yolo_both` | RGB + stick + text | All modalities combined |

### Skill Image Configs
- `no_reference` — text-only prompt
- `ai_generated` — 1 AI-generated reference image
- `real_single` — 1 real photo
- `real_video` — frames extracted from a reference video clip

## Common Development Tasks

### Testing a New Skill
1. Add skill to `skills/skills.json` (set `is_active: true`, choose category, add folder name)
2. Run `python -m benchmark.create_skill_folders` to create placeholder dirs
3. Add skill name to `skills.txt` (for legacy classifiers)
4. Update `unitree_controller.py` `SKILL_MAP` with arm_action or state_type config (for robot execution)
5. Test with `python test_skill_mapping.py [interface]` (requires physical robot + supervision)

### Testing a New Skill (legacy)
1. Add skill name to `skills.txt`
2. Update `unitree_controller.py` `SKILL_MAP` with arm_action or state_type config
3. Test with `python test_skill_mapping.py [interface]` (requires physical robot + supervision)

### Debugging VLM Predictions
1. Run `qwen3_rolling_realsense.py` standalone to test classifier without robot
2. Use recorded RealSense video with `qwen3_rolling_classifier.py` for offline inference
3. Check `VLMSkillClassifier.predict()` for prompt formatting and skill forcing

### Tweaking Inference Parameters
- `--buffer-secs`: Increase for longer temporal context (but more latency)
- `--inference-interval`: Increase to reduce inference load
- `--fps`: Adjust buffer sample rate (must be ≤ camera_fps)
- Max tokens: hardcoded to 32 in `VLMSkillClassifier.__init__`

### Dependencies
- **Required:** torch, transformers, pyrealsense2, opencv-python, numpy, pillow
- **Benchmark-only:** ultralytics (for YOLO pose modes)
- **Optional:** unitree_sdk2py (only needed for robot control; gracefully skipped if missing)
- No requirements.txt; install manually: `pip install torch transformers pyrealsense2 opencv-python pillow ultralytics`

## Known Constraints

1. **Network Interface:** Unitree SDK hardcoded to `enp134s0` in examples; override via `--network-interface`
2. **RealSense Streams:** Both streams locked to 30 FPS in hardware; downsampling in software only
3. **Skill Cooldown:** 2-second enforced pause prevents rapid skill spam (immutable in code)
4. **State Machine:** Only STANDING / SITTING supported; arm actions only from standing
5. **Action Mapping:** Arm actions must exist in Unitree `action_map`; unknown actions silently fail
6. **Threading:** No automatic recovery if inference thread crashes; manually restart
7. **Transformers Timeout:** VLM inference has 10s timeout per model load; can fail on slow networks

## Memory Notes (from MEMORY_TRANSFER.md)

- Intel RealSense D435I: Works with color=bgr8, depth=z16, 640x480@30
- Requesting 640x480@5 for both streams fails with "Couldn't resolve requests" → Keep camera at 30, downsample in app
- Mirror project notes as `.md` files in this repo folder for easy reference
