"""100% offline local vision pipeline for the wrist-mounted USB gripper camera.

Features:
- OpenCV YuNet ONNX neural face detector (<15 ms CPU) with automatic 180° upright flip
  when the 7-DoF arm looks backward over its shoulder (plus dual-orientation fallback for
  upside-down faces).
- Calibrated pinhole camera projection (`pixel_to_ray_world`, `pixel_to_table`,
  `estimate_face_3d_pinhole`, and `triangulate_two_rays` for 2-POV stereo depth).
- Offline crumpled-paper table detector & trash-bin detector.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import VektorConfig

log = logging.getLogger("vektor.vision")

# Measured wrist-camera intrinsics (calibrated at 853x480, scaled automatically to frame size)
_CAM_REF_W = 853.0
_CAM_REF_H = 480.0
_CAM_FX = 310.285
_CAM_FY = 311.756
_CAM_CX = 415.904
_CAM_CY = 250.005
_CAM_DIST = np.array([0.0232, -0.0208, 0.0, 0.0, 0.0], dtype=float)
_RVEC_TOOL_CAM = np.array([-0.4811, -0.0473, 0.0752], dtype=float)
_TVEC_TOOL_CAM = np.array([0.0041, -0.0734, -0.0645], dtype=float)

# Average human face bounding-box width (metres) for real-time single-view depth prior
AVG_FACE_WIDTH_M = 0.165


def tool_to_cam_matrix() -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(_RVEC_TOOL_CAM)[0]
    T[:3, 3] = _TVEC_TOOL_CAM
    return T


def camera_intrinsics(width: int, height: int) -> np.ndarray:
    sx = width / _CAM_REF_W
    sy = height / _CAM_REF_H
    return np.array(
        [[_CAM_FX * sx, 0.0, _CAM_CX * sx], [0.0, _CAM_FY * sy, _CAM_CY * sy], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def pixel_to_cam_ray(u: float, v: float, width: int, height: int, flipped_180: bool = False) -> np.ndarray:
    """Convert pixel (u, v) in the displayed (possibly 180°-flipped) frame to a unit ray in raw camera coords."""
    if flipped_180:
        u = (width - 1) - u
        v = (height - 1) - v
    K = camera_intrinsics(width, height)
    pt = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, _CAM_DIST)[0, 0]
    ray = np.array([pt[0], pt[1], 1.0], dtype=float)
    return ray / np.linalg.norm(ray)


def pixel_to_world_ray(
    u: float,
    v: float,
    width: int,
    height: int,
    T_base_tool: np.ndarray,
    flipped_180: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin, unit_dir) in robot base frame for pixel (u, v)."""
    T_base_cam = T_base_tool @ tool_to_cam_matrix()
    d_cam = pixel_to_cam_ray(u, v, width, height, flipped_180=flipped_180)
    d_world = T_base_cam[:3, :3] @ d_cam
    d_world = d_world / np.linalg.norm(d_world)
    return T_base_cam[:3, 3].copy(), d_world


def pixel_to_table_point(
    u: float,
    v: float,
    width: int,
    height: int,
    T_base_tool: np.ndarray,
    table_z: float = 0.015,
    flipped_180: bool = False,
) -> np.ndarray | None:
    o, d = pixel_to_world_ray(u, v, width, height, T_base_tool, flipped_180=flipped_180)
    if d[2] > -0.05:
        return None
    s = (table_z - o[2]) / d[2]
    if s <= 0.02 or s > 1.2:
        return None
    return o + s * d


def triangulate_two_rays(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> dict | None:
    """Closest midpoint between two 3D rays (2-POV stereo depth triangulation)."""
    w0 = o1 - o2
    b = float(d1 @ d2)
    den = 1.0 - b * b
    baseline = float(np.linalg.norm(o2 - o1))
    angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, b))))
    if den < 1e-5 or angle_deg < 1.2:
        return None
    t1 = (b * float(d2 @ w0) - float(d1 @ w0)) / den
    t2 = (float(d2 @ w0) - b * float(d1 @ w0)) / den
    if t1 <= 0.12 or t2 <= 0.12 or t1 > 4.5 or t2 > 4.5:
        return None
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    gap = float(np.linalg.norm(p1 - p2))
    mid = 0.5 * (p1 + p2)
    depth = float(np.linalg.norm(mid - o2))
    return {
        "pos": [round(float(v), 3) for v in mid],
        "depth_m": round(depth, 2),
        "gap_m": round(gap, 3),
        "baseline_m": round(baseline, 3),
        "parallax_deg": round(angle_deg, 1),
    }


@dataclass
class Detection:
    target_type: str  # "face" | "bin" | "paper" | "none"
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    offset_x: float  # -1..+1 (left..right)
    offset_y: float  # -1..+1 (top..bottom)
    size: float  # bbox width / frame width
    conf: float
    landmarks: list[tuple[int, int]] = field(default_factory=list)
    inverted_match: bool = False


@dataclass
class VisionPacket:
    visible: bool = False
    target_type: str = "none"
    offset_x: float = 0.0
    offset_y: float = 0.0
    size: float = 0.0
    conf: float = 0.0
    box: list[int] = field(default_factory=list)
    pixel_center: list[float] = field(default_factory=list)
    flipped_180: bool = False
    pinhole_depth_m: float | None = None
    world_pos_3d: list[float] | None = None
    paper_world_pos_3d: list[float] | None = None
    paper_conf: float = 0.0
    fps: float = 0.0
    inference_ms: float = 0.0
    width: int = 640
    height: int = 480
    source: str = "offline"
    seq: int = 0
    stamp: float = 0.0
    all_detections: list[dict] = field(default_factory=list)


class OfflineVisionEngine:
    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.target_mode: str = "face"  # "face" | "bin" | "paper"
        self.packet = VisionPacket()
        self._raw_jpeg: bytes = b""
        self._hud_jpeg: bytes = b""
        self._lock = threading.Lock()
        self._detect_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._detector: cv2.FaceDetectorYN | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

        # External arm state callbacks & HUD overlays
        self._arm_pan_provider = lambda: 0.0
        self._arm_tilt_provider = lambda: 0.0
        self._arm_rear_provider = lambda: False
        self._arm_tcp_provider = lambda: None
        self.slm_banner: str = "LOCAL SLM: STANDBY (vektor-policy-0.8b offline)"
        self.status_banner: str = ""

        # Digital twin synthetic target
        self.sim_target_pan_deg: float = 20.0
        self.sim_target_tilt_deg: float = -3.0
        self.sim_target_size: float = 0.13
        self.sim_target_type: str = "face"
        self.sim_target_present: bool = True

    def set_arm_pose_providers(self, pan_fn, tilt_fn, rear_fn=None, tcp_fn=None) -> None:
        self._arm_pan_provider = pan_fn
        self._arm_tilt_provider = tilt_fn
        if rear_fn is not None:
            self._arm_rear_provider = rear_fn
        if tcp_fn is not None:
            self._arm_tcp_provider = tcp_fn

    def _init_yunet(self, width: int, height: int) -> None:
        if not self.cfg.yunet_model.exists():
            log.warning("YuNet model missing at %s", self.cfg.yunet_model)
            return
        self._detector = cv2.FaceDetectorYN.create(
            str(self.cfg.yunet_model),
            "",
            (width, height),
            score_threshold=0.50,
            nms_threshold=0.3,
            top_k=6,
        )

    def _enhance_low_light(self, bgr: np.ndarray) -> np.ndarray:
        if float(bgr.mean()) > 90.0:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    def _run_yunet_raw(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
        with self._detect_lock:
            if self._detector is None:
                self._init_yunet(w, h)
            if self._detector is None:
                return []
            self._detector.setInputSize((w, h))
            _, faces = self._detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        out: list[Detection] = []
        for f in faces:
            x, y, bw, bh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
            score = float(f[14])
            if bw < 14 or bh < 14:
                continue
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w - 1, x + bw)
            y2 = min(h - 1, y + bh)
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            ox = max(-1.0, min(1.0, (cx - w * 0.5) / (w * 0.5)))
            oy = max(-1.0, min(1.0, (cy - h * 0.5) / (h * 0.5)))
            size = max(0.0, min(1.0, (x2 - x1) / float(w)))
            lms = [(int(f[4 + 2 * k]), int(f[5 + 2 * k])) for k in range(5)]
            out.append(Detection("face", (x1, y1, x2, y2), ox, oy, size, min(0.99, score), lms))
        # Strongly prioritize closer foreground faces over tiny background faces across the room
        out.sort(key=lambda d: (d.size ** 1.8) * d.conf, reverse=True)
        return out

    def detect_faces(self, bgr: np.ndarray, try_inverted_fallback: bool = True) -> list[Detection]:
        """Detect upright faces (with CLAHE low-light boost) and automatic 180°-rotated fallback."""
        enhanced = self._enhance_low_light(bgr)
        dets = self._run_yunet_raw(enhanced)
        if dets or not try_inverted_fallback:
            return dets
        # Fallback: detect upside-down faces if camera is tilted unexpectedly
        h, w = enhanced.shape[:2]
        rot = cv2.rotate(enhanced, cv2.ROTATE_180)
        inv_dets = self._run_yunet_raw(rot)
        mapped: list[Detection] = []
        for d in inv_dets:
            x1, y1, x2, y2 = d.box
            mx1, my1 = max(0, w - 1 - x2), max(0, h - 1 - y2)
            mx2, my2 = min(w - 1, w - 1 - x1), min(h - 1, h - 1 - y1)
            cx, cy = (mx1 + mx2) * 0.5, (my1 + my2) * 0.5
            ox = max(-1.0, min(1.0, (cx - w * 0.5) / (w * 0.5)))
            oy = max(-1.0, min(1.0, (cy - h * 0.5) / (h * 0.5)))
            lms = [(w - 1 - lx, h - 1 - ly) for lx, ly in d.landmarks]
            mapped.append(Detection("face", (mx1, my1, mx2, my2), ox, oy, d.size, d.conf, lms, inverted_match=True))
        return mapped

    def detect_paper_blobs(self, bgr: np.ndarray) -> list[Detection]:
        """Shadow-immune detector for crumpled paper or sticker-wrapped cubes on the desk between the open jaws."""
        h, w = bgr.shape[:2]
        y0, y1 = 42, int(h * 0.85)
        roi = bgr[y0:y1]
        rh, rw = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 1) Mask ONLY physical black plastic jaws connected to the bottom of the frame (never printed ink on a cube!)
        left_poly = np.array([[0, int(0.54 * h) - y0], [int(0.37 * w), int(0.56 * h) - y0], [int(0.36 * w), rh], [0, rh]], np.int32)
        right_poly = np.array([[rw, int(0.54 * h) - y0], [int(0.63 * w), int(0.56 * h) - y0], [int(0.64 * w), rh], [rw, rh]], np.int32)
        poly_zone = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(poly_zone, [left_poly, right_poly], 255)
        poly_zone[int(0.80 * h) - y0 :, :] = 255
        jaw_cand = ((gray < 60) & (poly_zone > 0)).astype(np.uint8) * 255
        _, j_lbls, _, _ = cv2.connectedComponentsWithStats(jaw_cand, connectivity=8)
        bottom_lbls = [int(lbl) for lbl in np.unique(j_lbls[rh - 4 :, :]) if lbl > 0]
        jaws = np.isin(j_lbls, bottom_lbls).astype(np.uint8) * 255 if bottom_lbls else np.zeros_like(jaw_cand)
        jaws_halo = cv2.dilate(jaws, np.ones((15, 15), np.uint8))

        # 2) Adaptive arm shadow detection relative to desk brightness (works whether shadow is gray=24 or gray=85!)
        desk_val = float(np.percentile(gray, 85))
        desk_thresh = max(110.0, desk_val - 28.0)
        shadow_thresh = max(55.0, desk_val - 42.0)
        desk_bright = (gray > desk_thresh).astype(np.uint8) * 255
        arm_dark = ((gray < shadow_thresh) & (jaws_halo == 0)).astype(np.uint8) * 255
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(arm_dark, connectivity=8)
        big_shadow = np.zeros_like(arm_dark)
        for lbl in range(1, n_lbl):
            if stats[lbl, cv2.CC_STAT_AREA] > 2600:
                big_shadow[labels == lbl] = 255
        shadow_rim = cv2.bitwise_and(
            cv2.dilate(big_shadow, np.ones((15, 15), np.uint8)),
            cv2.dilate(desk_bright, np.ones((15, 15), np.uint8)),
        )

        clahe_gray = self._clahe.apply(gray)
        edges = cv2.Canny(clahe_gray, 42, 125)
        edges[jaws_halo > 0] = 0
        edges[shadow_rim > 0] = 0
        edens = cv2.blur((edges > 0).astype(np.float32), (25, 25))

        # 3) Local contrast texture map: flat arm shadow has std < 8; crumpled/printed paper has std > 18!
        g_f = clahe_gray.astype(np.float32)
        loc_mean = cv2.blur(g_f, (19, 19))
        loc_sq = cv2.blur(g_f * g_f, (19, 19))
        loc_std = np.sqrt(np.maximum(0.0, loc_sq - loc_mean * loc_mean))
        loc_std[jaws_halo > 0] = 0
        loc_std[shadow_rim > 0] = 0

        midtone = (
            (gray >= 45) & (gray <= min(174.0, desk_val - 12.0)) & (jaws_halo == 0) & (big_shadow == 0) & (shadow_rim == 0)
        ).astype(np.uint8) * 255
        midtone_solid = cv2.morphologyEx(midtone, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        textured_cube = ((loc_std > 22.0) & (edens > 0.085) & (jaws_halo == 0) & (shadow_rim == 0)).astype(np.uint8) * 255
        paper_body = cv2.morphologyEx(cv2.bitwise_or(midtone_solid, textured_cube), cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        mdens = cv2.blur((paper_body > 0).astype(np.float32), (25, 25))

        mask = ((edens > 0.055) & (mdens > 0.24) & (jaws_halo == 0) & (shadow_rim == 0)).astype(np.uint8) * 255
        # Focus on the reachable tabletop corridor in front of the jaws (avoid left desk edge, allow far-right cubes)
        mask[:, : int(w * 0.22)] = 0
        mask[:, int(w * 0.96) :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection] = []
        min_area = 0.0022 * w * h
        max_area = 0.16 * w * h
        for c in contours:
            area = cv2.contourArea(c)
            if not (min_area <= area <= max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw > 0.42 * w or bh > 0.42 * h:
                continue
            aspect = bh / max(1.0, float(bw))
            if not (0.45 <= aspect <= 2.3):
                continue
            mean_s = float(loc_std[y : y + bh, x : x + bw].mean())
            if mean_s < 12.5:
                continue
            gy = y + y0
            cx = x + bw * 0.5
            cy = gy + bh * 0.5
            ox = max(-1.0, min(1.0, (cx - w * 0.5) / (w * 0.5)))
            oy = max(-1.0, min(1.0, (cy - h * 0.5) / (h * 0.5)))
            size = max(0.0, min(1.0, bw / float(w)))
            mean_e = float(edens[y : y + bh, x : x + bw].mean())
            mean_m = float(mdens[y : y + bh, x : x + bw].mean())
            conf = min(0.97, 0.50 + mean_e * 2.0 + mean_m * 0.35)
            out.append(Detection("paper", (x, gy, x + bw, gy + bh), ox, oy, size, conf))
        # Prefer larger compact textured cubes near the jaw corridor center
        out.sort(
            key=lambda d: (d.conf * (min((d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), 12000) ** 0.45))
            / (1.0 + math.hypot((d.box[0] + d.box[2]) * 0.5 - 320.0, (d.box[1] + d.box[3]) * 0.5 - 255.0) / 200.0),
            reverse=True,
        )
        return out

    def detect_bins(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
        roi_h = int(h * 0.78)
        roi = bgr[:roi_h]
        hsv = cv2.cvtColor(cv2.GaussianBlur(roi, (7, 7), 0), cv2.COLOR_BGR2HSV)
        dark = cv2.inRange(hsv, (0, 0, 10), (180, 120, 68))
        blue = cv2.inRange(hsv, (95, 70, 45), (132, 255, 255))
        green = cv2.inRange(hsv, (40, 65, 45), (86, 255, 255))
        mask = cv2.bitwise_or(dark, cv2.bitwise_or(blue, green))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection] = []
        min_area = 0.015 * w * h
        max_area = 0.42 * w * h
        for c in contours:
            area = cv2.contourArea(c)
            if not (min_area <= area <= max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = bh / max(1.0, float(bw))
            fill = area / max(1.0, float(bw * bh))
            if 0.65 <= aspect <= 2.4 and fill >= 0.48:
                cx = x + bw * 0.5
                cy = y + bh * 0.5
                ox = max(-1.0, min(1.0, (cx - w * 0.5) / (w * 0.5)))
                oy = max(-1.0, min(1.0, (cy - h * 0.5) / (h * 0.5)))
                size = max(0.0, min(1.0, bw / float(w)))
                conf = min(0.92, 0.45 + 0.45 * fill)
                out.append(Detection("bin", (x, y, x + bw, y + bh), ox, oy, size, conf))
        out.sort(key=lambda d: d.size * d.conf, reverse=True)
        return out

    def _estimate_3d_pinhole(
        self,
        det: Detection,
        width: int,
        height: int,
        flipped_180: bool,
    ) -> tuple[float | None, list[float] | None]:
        T_tool = self._arm_tcp_provider()
        if T_tool is None:
            return None, None
        x1, y1, x2, y2 = det.box
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        bw = max(8.0, float(x2 - x1))
        fx = camera_intrinsics(width, height)[0, 0]
        obj_w = AVG_FACE_WIDTH_M if det.target_type == "face" else (0.28 if det.target_type == "bin" else 0.06)
        depth_m = max(0.28, min(3.5, (fx * obj_w) / bw))
        o, d = pixel_to_world_ray(cx, cy, width, height, T_tool, flipped_180=flipped_180)
        p3d = o + d * depth_m
        return round(depth_m, 2), [round(float(v), 3) for v in p3d]

    def _render_sim_frame(self) -> tuple[np.ndarray, list[Detection]]:
        w, h = self.cfg.camera_width, self.cfg.camera_height
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (16, 19, 25)
        arm_pan = self._arm_pan_provider()
        arm_tilt = self._arm_tilt_provider()
        shift_x = int(-arm_pan * 5.0)
        shift_y = int(-arm_tilt * 5.0)
        for gx in range(-640, 1280, 64):
            x = (gx + shift_x) % (w + 64) - 32
            cv2.line(img, (x, 0), (x, h), (26, 32, 42), 1)
        for gy in range(-480, 960, 64):
            y = (gy + shift_y) % (h + 64) - 32
            cv2.line(img, (0, y), (w, y), (26, 32, 42), 1)
        hy = max(40, min(h - 40, h // 2 + shift_y))
        cv2.line(img, (0, hy), (w, hy), (45, 58, 76), 1, cv2.LINE_AA)

        dets: list[Detection] = []
        if self.sim_target_present:
            rel_pan = self.sim_target_pan_deg - arm_pan
            rel_tilt = self.sim_target_tilt_deg - arm_tilt
            ox = rel_pan / 34.0
            oy = rel_tilt / 26.0
            if abs(ox) < 0.95 and abs(oy) < 0.95:
                cx = int((ox * 0.5 + 0.5) * w)
                cy = int((oy * 0.5 + 0.5) * h)
                bw = int(max(36, self.sim_target_size * w))
                bh = int(bw * 1.25)
                x1, y1 = max(2, cx - bw // 2), max(2, cy - bh // 2)
                x2, y2 = min(w - 2, cx + bw // 2), min(h - 2, cy + bh // 2)
                if self.sim_target_type == "face":
                    cv2.ellipse(img, (cx, cy), (bw // 2, bh // 2), 0, 0, 360, (175, 195, 215), -1, cv2.LINE_AA)
                    cv2.circle(img, (cx - bw // 5, cy - bh // 8), max(3, bw // 14), (24, 30, 40), -1)
                    cv2.circle(img, (cx + bw // 5, cy - bh // 8), max(3, bw // 14), (24, 30, 40), -1)
                    cv2.ellipse(img, (cx, cy + bh // 6), (bw // 5, bh // 12), 0, 10, 170, (24, 30, 40), 2)
                else:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (70, 95, 120), -1)
                    cv2.ellipse(img, (cx, y1 + 8), (bw // 2, 10), 0, 0, 360, (42, 54, 68), -1)
                dets.append(Detection(self.sim_target_type, (x1, y1, x2, y2), ox, oy, self.sim_target_size, 0.94))

        cv2.rectangle(img, (w // 2 - 70, h - 42), (w // 2 - 42, h), (35, 42, 52), -1)
        cv2.rectangle(img, (w // 2 + 42, h - 42), (w // 2 + 70, h), (35, 42, 52), -1)
        cv2.putText(img, "DIGITAL TWIN WRIST CAM", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 130, 155), 1, cv2.LINE_AA)
        return img, dets

    def _draw_hud(
        self,
        bgr: np.ndarray,
        dets: list[Detection],
        primary: Detection | None,
        fps: float,
        inf_ms: float,
        flipped_180: bool,
        depth_m: float | None,
    ) -> np.ndarray:
        out = bgr.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2
        rx, ry = int(0.12 * w * 0.5), int(0.15 * h * 0.5)
        locked = primary is not None and abs(primary.offset_x) <= 0.12 and abs(primary.offset_y) <= 0.15
        ret_col = (255, 255, 255) if locked else (195, 195, 195)
        cv2.rectangle(out, (cx - rx, cy - ry), (cx + rx, cy + ry), ret_col, 1, cv2.LINE_AA)
        cv2.line(out, (cx - 10, cy), (cx + 10, cy), ret_col, 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy - 10), (cx, cy + 10), ret_col, 1, cv2.LINE_AA)

        for d in dets:
            x1, y1, x2, y2 = d.box
            is_prim = primary is d
            col = (255, 255, 255) if is_prim else (155, 155, 155)
            bl = max(10, min(22, (x2 - x1) // 4))
            for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(out, (px, py), (px + dx * bl, py), col, 2 if is_prim else 1, cv2.LINE_AA)
                cv2.line(out, (px, py), (px, py + dy * bl), col, 2 if is_prim else 1, cv2.LINE_AA)
            d_txt = f" {depth_m:.2f}m" if (is_prim and depth_m is not None) else ""
            label = f"{d.target_type} {d.conf:.2f}{d_txt}"
            bg_col = (255, 255, 255) if (is_prim and locked) else (0, 0, 0)
            fg_col = (0, 0, 0) if (is_prim and locked) else (255, 255, 255)
            cv2.rectangle(out, (x1, max(0, y1 - 20)), (min(w - 1, x1 + len(label) * 7 + 10), y1), bg_col, -1)
            cv2.putText(out, label, (x1 + 5, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fg_col, 1, cv2.LINE_AA)
            for lx, ly in d.landmarks:
                cv2.circle(out, (lx, ly), 2, (255, 255, 255), -1, cv2.LINE_AA)

        cv2.rectangle(out, (0, 0), (w, 24), (0, 0, 0), -1)
        view_tag = "Rear" if flipped_180 else "Front"
        hud_txt = f"Vektor  {view_tag}  {fps:.0f} fps"
        cv2.putText(out, hud_txt, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        # Bottom monochrome strip for live local model decision
        if self.slm_banner or self.status_banner:
            bar_h = 40 if self.status_banner else 22
            overlay = out.copy()
            cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.80, out, 0.20, 0.0, out)
            if self.slm_banner:
                y_slm = h - 22 if self.status_banner else h - 7
                cv2.putText(out, self.slm_banner[:82], (10, y_slm), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            if self.status_banner:
                cv2.putText(out, self.status_banner[:84], (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (205, 205, 205), 1, cv2.LINE_AA)
        return out

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        if not self.cfg.sim:
            cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
                cap.set(cv2.CAP_PROP_FPS, self.cfg.camera_fps)
                log.info("Opened USB wrist camera index=%d", self.cfg.camera_index)
            else:
                log.warning("Camera index=%d unavailable; using synthetic twin feed", self.cfg.camera_index)
                cap.release()
                cap = None

        seq = 0
        fps_count = 0
        fps_t0 = time.monotonic()
        fps = 15.0
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                source = "usb_wrist"
                flipped = False
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.03)
                        continue
                    if self._arm_rear_provider():
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                        flipped = True
                    dets_faces = [] if self.target_mode == "paper" else self.detect_faces(frame, try_inverted_fallback=True)
                    dets_bins = self.detect_bins(frame) if self.target_mode == "bin" else []
                    # Only detect tabletop paper when facing forward (NEVER in rear over-the-shoulder person mode!)
                    T_now = self._arm_tcp_provider()
                    looking_at_table = (not flipped) and T_now is not None and float(T_now[2, 2]) < -0.45
                    dets_paper = (
                        self.detect_paper_blobs(frame)
                        if (not flipped and (self.target_mode == "paper" or looking_at_table))
                        else []
                    )
                    dets = dets_faces + dets_bins + dets_paper
                else:
                    source = "digital_twin"
                    frame, dets = self._render_sim_frame()
                inf_ms = (time.monotonic() - t0) * 1000.0

                # Filter out low-confidence (<50%) detections so imprecise noise never reaches HUD or 3D simulation
                dets = [d for d in dets if d.conf >= 0.50]

                matching = [d for d in dets if d.target_type == self.target_mode]
                primary = matching[0] if matching else (dets[0] if dets else None)
                depth_m = None
                pos_3d = None
                paper_pos_3d = None
                paper_conf = 0.0
                px_center: list[float] = []
                T_tool = self._arm_tcp_provider()
                det_dicts: list[dict] = []

                for d in dets[:6]:
                    d_depth: float | None = None
                    d_pos3d: list[float] | None = None
                    if d.target_type == "paper":
                        if T_tool is not None:
                            px1, py1, px2, py2 = d.box
                            pt_tbl = pixel_to_table_point(
                                (px1 + px2) * 0.5,
                                (py1 + py2) * 0.5,
                                frame.shape[1],
                                frame.shape[0],
                                T_tool,
                                table_z=0.024,
                                flipped_180=flipped,
                            )
                            if pt_tbl is not None:
                                d_pos3d = [
                                    round(max(-0.28, min(0.28, float(pt_tbl[0]))), 3),
                                    round(max(0.12, min(0.38, float(pt_tbl[1]))), 3),
                                    0.026,
                                ]
                                d_depth = round(float(np.linalg.norm(pt_tbl - T_tool[:3, 3])), 2)
                                if paper_pos_3d is None:
                                    paper_pos_3d = d_pos3d
                                    paper_conf = round(d.conf, 3)
                    else:
                        d_depth, d_pos3d = self._estimate_3d_pinhole(d, frame.shape[1], frame.shape[0], flipped)

                    if d is primary:
                        x1, y1, x2, y2 = d.box
                        px_center = [round((x1 + x2) * 0.5, 1), round((y1 + y2) * 0.5, 1)]
                        depth_m, pos_3d = d_depth, d_pos3d

                    det_dicts.append(
                        {
                            "type": d.target_type,
                            "box": list(d.box),
                            "offset_x": round(d.offset_x, 3),
                            "offset_y": round(d.offset_y, 3),
                            "size": round(d.size, 3),
                            "conf": round(d.conf, 3),
                            "depth_m": d_depth,
                            "world_pos_3d": d_pos3d,
                        }
                    )

                fps_count += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    fps = fps_count / (now - fps_t0)
                    fps_count, fps_t0 = 0, now

                hud = self._draw_hud(frame, dets, primary, fps, inf_ms, flipped, depth_m)
                ok1, raw_buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                ok2, hud_buf = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 82])
                seq += 1
                pkt = VisionPacket(
                    visible=primary is not None,
                    target_type=primary.target_type if primary else "none",
                    offset_x=round(primary.offset_x, 3) if primary else 0.0,
                    offset_y=round(primary.offset_y, 3) if primary else 0.0,
                    size=round(primary.size, 3) if primary else 0.0,
                    conf=round(primary.conf, 3) if primary else 0.0,
                    box=list(primary.box) if primary else [],
                    pixel_center=px_center,
                    flipped_180=flipped,
                    pinhole_depth_m=depth_m,
                    world_pos_3d=pos_3d,
                    paper_world_pos_3d=paper_pos_3d,
                    paper_conf=paper_conf,
                    fps=round(fps, 1),
                    inference_ms=round(inf_ms, 1),
                    width=frame.shape[1],
                    height=frame.shape[0],
                    source=source,
                    seq=seq,
                    stamp=now,
                    all_detections=det_dicts,
                )
                with self._lock:
                    self.packet = pkt
                    if ok1:
                        self._raw_jpeg = raw_buf.tobytes()
                    if ok2:
                        self._hud_jpeg = hud_buf.tobytes()
                sleep_s = max(0.015, (1.0 / 20.0) - (time.monotonic() - t0))
                time.sleep(sleep_s)
        finally:
            if cap is not None:
                cap.release()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="vektor-vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_jpeg(self, annotated: bool = True) -> tuple[bytes, int]:
        with self._lock:
            return (self._hud_jpeg if annotated else self._raw_jpeg), self.packet.seq

    def get_packet(self) -> VisionPacket:
        with self._lock:
            return self.packet
