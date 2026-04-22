"""YOLO pose estimation for stick figure rendering and joint text extraction."""

import numpy as np
import cv2
from PIL import Image


COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # head      indices 0-3
    (5, 6),                                  # shoulders index  4
    (5, 7), (7, 9), (6, 8), (8, 10),        # arms      indices 5-8
    (5, 11), (6, 12),                        # torso     indices 9-10
    (11, 12),                                # hips      index  11
    (11, 13), (13, 15), (12, 14), (14, 16), # legs      indices 12-15
]

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

SKELETON_COLORS = {
    "head":      (255, 255, 0),   # yellow
    "shoulders": (0, 255, 255),   # cyan
    "arms":      (0, 255, 0),     # green
    "torso":     (255, 0, 255),   # magenta
    "hips":      (255, 128, 0),   # orange
    "legs":      (0, 128, 255),   # blue
}

# Map each edge index in COCO_SKELETON to its color group name
_EDGE_COLOR_GROUP = (
    ["head"] * 4      # indices 0-3
    + ["shoulders"]   # index  4
    + ["arms"] * 4    # indices 5-8
    + ["torso"] * 2   # indices 9-10
    + ["hips"]        # index  11
    + ["legs"] * 4    # indices 12-15
)


class YoloPoseEstimator:
    """Lightweight wrapper around an Ultralytics YOLO pose model."""

    def __init__(self, model_path: str = "yolo11n-pose.pt", device: str = "cuda"):
        """Lazy-import ultralytics, load YOLO model, and move to device.

        Args:
            model_path: Path or Ultralytics hub model name for the pose model.
            device: Torch device string ("cuda" or "cpu").
        """
        from ultralytics import YOLO  # lazy import

        self.model = YOLO(model_path)
        self.model.to(device)
        self.device = device

    def estimate(self, frame_bgr: np.ndarray) -> dict | None:
        """Run pose estimation on a single BGR frame.

        Args:
            frame_bgr: OpenCV BGR image as a numpy array (H, W, 3).

        Returns:
            Dict with keys:
                "keypoints"   — float32 ndarray of shape (17, 2), pixel coords.
                "confidences" — float32 ndarray of shape (17,).
            Returns None if no person is detected.
        """
        results = self.model(frame_bgr, verbose=False)
        if not results:
            return None

        result = results[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            return None

        # Use the first detected person
        kps = result.keypoints[0]
        xy = kps.xy.cpu().numpy()      # (17, 2) or (1, 17, 2) depending on version
        conf = kps.conf.cpu().numpy()  # (17,)   or (1, 17)

        # Normalise shape regardless of batch dim
        if xy.ndim == 3:
            xy = xy[0]
        if conf.ndim == 2:
            conf = conf[0]

        return {
            "keypoints": xy.astype(np.float32),
            "confidences": conf.astype(np.float32),
        }

    def render_stick_figure(
        self, pose: dict, width: int, height: int
    ) -> Image.Image:
        """Draw a colour-coded skeleton on a black canvas.

        Skeleton edges are coloured by body segment group. Keypoints are
        drawn as small red circles.

        Args:
            pose: Output dict from estimate().
            width: Canvas width in pixels.
            height: Canvas height in pixels.

        Returns:
            PIL RGB image of size (width, height).
        """
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        kps = pose["keypoints"]      # (17, 2)
        confs = pose["confidences"]  # (17,)

        # Draw skeleton edges
        for edge_idx, (i, j) in enumerate(COCO_SKELETON):
            if confs[i] < 0.3 or confs[j] < 0.3:
                continue
            pt1 = (int(kps[i, 0]), int(kps[i, 1]))
            pt2 = (int(kps[j, 0]), int(kps[j, 1]))
            group = _EDGE_COLOR_GROUP[edge_idx]
            color = SKELETON_COLORS[group]
            cv2.line(canvas, pt1, pt2, color, thickness=2, lineType=cv2.LINE_AA)

        # Draw keypoint circles
        for i in range(len(kps)):
            if confs[i] < 0.3:
                continue
            pt = (int(kps[i, 0]), int(kps[i, 1]))
            cv2.circle(canvas, pt, radius=4, color=(0, 0, 255), thickness=-1)

        return Image.fromarray(canvas)

    def format_joints_text(self, pose: dict) -> str:
        """Format keypoint positions relative to the pelvis as a text block.

        Pelvis is computed as the midpoint of left_hip (index 11) and
        right_hip (index 12). Only keypoints with confidence > 0.3 are listed.

        Args:
            pose: Output dict from estimate().

        Returns:
            Multi-line string with one joint per line.
        """
        kps = pose["keypoints"]      # (17, 2)
        confs = pose["confidences"]  # (17,)

        # Compute pelvis origin
        left_hip = kps[11]
        right_hip = kps[12]
        pelvis = (left_hip + right_hip) / 2.0

        lines = ["Joint positions (x, y relative to pelvis, in pixels):"]
        for idx, name in enumerate(KEYPOINT_NAMES):
            if confs[idx] < 0.3:
                continue
            rel_x = kps[idx, 0] - pelvis[0]
            rel_y = kps[idx, 1] - pelvis[1]
            lines.append(f"  {name}: ({rel_x:.1f}, {rel_y:.1f})")

        return "\n".join(lines)

    def process_frame(
        self, frame_bgr: np.ndarray
    ) -> tuple[Image.Image | None, str | None]:
        """Convenience method: estimate pose and render both outputs.

        Args:
            frame_bgr: OpenCV BGR image.

        Returns:
            (stick_figure_pil, joints_text) if a person is detected, else
            (None, None).
        """
        pose = self.estimate(frame_bgr)
        if pose is None:
            return None, None

        h, w = frame_bgr.shape[:2]
        stick = self.render_stick_figure(pose, width=w, height=h)
        text = self.format_joints_text(pose)
        return stick, text
