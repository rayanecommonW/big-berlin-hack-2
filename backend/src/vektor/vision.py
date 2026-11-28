"""100% offline local vision pipeline for the wrist-mounted USB gripper camera.

Uses OpenCV YuNet ONNX neural face detector (<4 ms on Apple Silicon) for person/face
localization plus an offline cylindrical/bin contour detector for trash-can targeting.
In Digital Twin simulation mode (or when no camera is attached), generates a live
interactive synthetic camera feed so the entire autonomous loop can be demonstrated anywhere.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import VektorConfig

log = logging.getLogger("vektor.vision")


@dataclass
class Detection:
    target_type: str  # "face" | "bin" | "paper" | "none"
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    offset_x: float  # -1..+1 (left..right)
    offset_y: float  # -1..+1 (top..bottom)
    size: float  # bbox width / frame width
    conf: float
    landmarks: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class VisionPacket:
    visible: bool = False
    target_type: str = "none"
    offset_x: float = 0.0
    offset_y: float = 0.0
    size: float = 0.0
    conf: float = 0.0
    box: list[int] = field(default_factory=list)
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
        self.target_mode: str = "face"  # "face" | "bin"
        self.packet = VisionPacket()
        self._raw_jpeg: bytes = b""
        self._hud_jpeg: bytes = b""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._detector: cv2.FaceDetectorYN | None = None
        # Sim target position in world pan/tilt coordinates (for twin demo)
        self.sim_target_pan_deg: float = 24.0
        self.sim_target_tilt_deg: float = -4.0
        self.sim_target_size: float = 0.13
        self.sim_target_type: str = "face"
        self.sim_target_present: bool = True
        self._arm_pan_provider = lambda: 0.0
        self._arm_tilt_provider = lambda: 0.0

    def set_arm_pose_providers(self, pan_fn, tilt_fn) -> None:
        self._arm_pan_provider = pan_fn
        self._arm_tilt_provider = tilt_fn

    def _init_yunet(self, width: int, height: int) -> None:
        if not self.cfg.yunet_model.exists():
            log.warning("YuNet model missing at %s", self.cfg.yunet_model)
            return
        self._detector = cv2.FaceDetectorYN.create(
            str(self.cfg.yunet_model),
            "",
            (width, height),
            score_threshold=0.45,
            nms_threshold=0.3,
            top_k=5,
        )

    def detect_faces(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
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
            if bw < 16 or bh < 16:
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
        out.sort(key=lambda d: d.size * d.conf, reverse=True)
        return out

    def detect_bins(self, bgr: np.ndarray) -> list[Detection]:
        """Offline dark/colored cylindrical bin & container detector (masking gripper bottom)."""
        h, w = bgr.shape[:2]
        roi_h = int(h * 0.78)
        roi = bgr[:roi_h]
        hsv = cv2.cvtColor(cv2.GaussianBlur(roi, (7, 7), 0), cv2.COLOR_BGR2HSV)
        # Detect distinct dark/charcoal or saturated blue/green/yellow wastebins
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

    def _render_sim_frame(self) -> tuple[np.ndarray, list[Detection]]:
        w, h = self.cfg.camera_width, self.cfg.camera_height
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (16, 19, 25)
        # Subtle grid background simulating room depth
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
        # Horizon line
        hy = max(40, min(h - 40, h // 2 + shift_y))
        cv2.line(img, (0, hy), (w, hy), (45, 58, 76), 1, cv2.LINE_AA)

        dets: list[Detection] = []
        if self.sim_target_present:
            # Compute target screen offset relative to camera FOV (~64 deg H, ~48 deg V)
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

        # Silhouette of parallel gripper jaws at bottom
        cv2.rectangle(img, (w // 2 - 70, h - 42), (w // 2 - 42, h), (35, 42, 52), -1)
        cv2.rectangle(img, (w // 2 + 42, h - 42), (w // 2 + 70, h), (35, 42, 52), -1)
        cv2.putText(img, "DIGITAL TWIN WRIST CAM", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 130, 155), 1, cv2.LINE_AA)
        return img, dets

    def _draw_hud(self, bgr: np.ndarray, dets: list[Detection], primary: Detection | None, fps: float, inf_ms: float) -> np.ndarray:
        out = bgr.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2
        # Deadband lock reticle (matches policy |ox|<=0.12, |oy|<=0.15)
        rx, ry = int(0.12 * w * 0.5), int(0.15 * h * 0.5)
        locked = primary is not None and abs(primary.offset_x) <= 0.12 and abs(primary.offset_y) <= 0.15
        ret_col = (129, 185, 16) if locked else (180, 196, 212)  # BGR emerald / slate
        cv2.rectangle(out, (cx - rx, cy - ry), (cx + rx, cy + ry), ret_col, 1, cv2.LINE_AA)
        cv2.line(out, (cx - 12, cy), (cx + 12, cy), ret_col, 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy - 12), (cx, cy + 12), ret_col, 1, cv2.LINE_AA)

        for d in dets:
            x1, y1, x2, y2 = d.box
            is_prim = primary is d
            if d.target_type == "face" and d.size >= 0.38:
                col = (60, 76, 239)  # red safety warning
            elif is_prim and locked:
                col = (129, 185, 16)  # emerald locked
            elif is_prim:
                col = (22, 115, 249)  # coral tracking
            else:
                col = (140, 150, 165)
            # Corner brackets
            bl = max(10, min(24, (x2 - x1) // 4))
            for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(out, (px, py), (px + dx * bl, py), col, 2, cv2.LINE_AA)
                cv2.line(out, (px, py), (px, py + dy * bl), col, 2, cv2.LINE_AA)
            label = f"{d.target_type.upper()} {d.conf:.2f} | dx={d.offset_x:+.2f} sz={d.size:.2f}"
            cv2.rectangle(out, (x1, max(0, y1 - 22)), (min(w - 1, x1 + len(label) * 7 + 10), y1), (12, 15, 22), -1)
            cv2.putText(out, label, (x1 + 5, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            for lx, ly in d.landmarks:
                cv2.circle(out, (lx, ly), 2, (212, 182, 6), -1, cv2.LINE_AA)

        # Telemetry header bar
        cv2.rectangle(out, (0, 0), (w, 26), (10, 13, 19), -1)
        hud_txt = f"VEKTOR VISION [LOCAL YUNET]  MODE:{self.target_mode.upper()}  {fps:.1f} FPS  {inf_ms:.1f}ms"
        cv2.putText(out, hud_txt, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 232, 245), 1, cv2.LINE_AA)
        return out

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        use_cam = not self.cfg.sim
        if use_cam:
            cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
                cap.set(cv2.CAP_PROP_FPS, self.cfg.camera_fps)
                log.info("Opened USB wrist camera index=%d", self.cfg.camera_index)
            else:
                log.warning("Could not open camera index=%d; falling back to synthetic twin view", self.cfg.camera_index)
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
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.03)
                        continue
                    dets_faces = self.detect_faces(frame)
                    dets_bins = self.detect_bins(frame) if self.target_mode == "bin" else []
                    dets = dets_faces + dets_bins
                else:
                    source = "digital_twin"
                    frame, dets = self._render_sim_frame()
                inf_ms = (time.monotonic() - t0) * 1000.0

                matching = [d for d in dets if d.target_type == self.target_mode]
                primary = matching[0] if matching else (dets[0] if dets else None)

                fps_count += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    fps = fps_count / (now - fps_t0)
                    fps_count, fps_t0 = 0, now

                hud = self._draw_hud(frame, dets, primary, fps, inf_ms)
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
                    fps=round(fps, 1),
                    inference_ms=round(inf_ms, 1),
                    width=frame.shape[1],
                    height=frame.shape[0],
                    source=source,
                    seq=seq,
                    stamp=now,
                    all_detections=[
                        {
                            "type": d.target_type,
                            "box": list(d.box),
                            "offset_x": round(d.offset_x, 3),
                            "offset_y": round(d.offset_y, 3),
                            "size": round(d.size, 3),
                            "conf": round(d.conf, 3),
                        }
                        for d in dets[:5]
                    ],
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
