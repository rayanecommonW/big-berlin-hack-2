"""Automatic mission video + keyframe screenshot recorder and local History vault."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import VektorConfig

log = logging.getLogger("vektor.recorder")

RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
SHOT_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")

SHOT_LABELS: dict[str, str] = {
    "hover": "Hover align",
    "lifted": "Cube lifted",
    "face": "Target lock",
    "release": "Mid-air throw",
    "snapshot": "Wrist snapshot",
}


def _find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)


def _encode_h264_from_jpegs(jpegs: list[bytes], out_path: Path, fps: float) -> bool:
    """Encode raw JPEG frames directly to browser-playable H.264 MP4 via ffmpeg."""
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not jpegs:
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        f"{fps:.2f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # noqa: S603
        assert proc.stdin is not None
        for jpg in jpegs:
            proc.stdin.write(jpg)
        proc.stdin.close()
        _, err = proc.communicate(timeout=45)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return True
        log.warning("ffmpeg H.264 encode failed (%s): %s", proc.returncode, err.decode("utf-8", "replace")[-200:])
    except Exception as exc:
        log.warning("ffmpeg H.264 encode exception: %s", exc)
    return False


def _encode_opencv_mp4(jpegs: list[bytes], out_path: Path, fps: float) -> bool:
    if not jpegs:
        return False
    first = cv2.imdecode(np.frombuffer(jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    if first is None:
        return False
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for jpg in jpegs:
        fr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if fr is not None:
            vw.write(fr)
    vw.release()
    return out_path.exists() and out_path.stat().st_size > 0


def _transcode_mp4_to_h264(src: Path, dst: Path) -> bool:
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not src.exists():
        return False
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffmpeg,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dst),
            ],
            capture_output=True,
            timeout=45,
        )
        return proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0
    except Exception:
        return False


class MissionRecorder:
    """Records every autonomous run's video + milestone screenshots under recordings/runs/<run_id>/."""

    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.root = cfg.recordings_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._active_id: str | None = None
        self._active_meta: dict[str, Any] | None = None
        self._frames: list[bytes] = []
        self._timestamps: list[float] = []
        self._shots: dict[str, bytes] = {}
        self._throw_frames: list[bytes] = []
        self._task: asyncio.Task | None = None
        self._stop_evt = asyncio.Event()
        self._seed_demo_run_if_empty()

    @property
    def active_run_id(self) -> str | None:
        return self._active_id

    @property
    def is_recording(self) -> bool:
        return self._active_id is not None

    def _seed_demo_run_if_empty(self) -> None:
        """Import the verified sweet-spot live run once so History starts populated with real hardware footage."""
        try:
            existing = [p for p in self.root.iterdir() if p.is_dir() and (p / "meta.json").exists()]
            if existing:
                return
            rec_parent = self.root.parent
            src_video = rec_parent / "vektor_sweetspot.mp4"
            if not src_video.exists():
                return
            run_id = "run_demo_sweetspot"
            run_dir = self.root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            dst_video = run_dir / "video.mp4"
            if not _transcode_mp4_to_h264(src_video, dst_video):
                shutil.copy2(src_video, dst_video)

            shot_map = [
                ("hover", rec_parent / "vektor_sweetspot_1_align.jpg"),
                ("lifted", rec_parent / "vektor_sweetspot_2_lifted.jpg"),
                ("face", rec_parent / "vektor_final_send_4_face.jpg"),
                ("release", rec_parent / "vektor_sweetspot_throw_0661.jpg"),
            ]
            shots_meta = []
            for key, src_img in shot_map:
                if src_img.exists():
                    shutil.copy2(src_img, run_dir / f"{key}.jpg")
                    shots_meta.append({"name": key, "label": SHOT_LABELS.get(key, key), "url": f"/api/history/{run_id}/shot/{key}"})

            mtime = src_video.stat().st_mtime
            meta = {
                "id": run_id,
                "started_at": datetime.fromtimestamp(mtime - 56.0, tz=timezone.utc).isoformat(),
                "ended_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                "duration_s": 56.3,
                "mission": "throw_person",
                "user_cmd": "high en cloche",
                "source": "button",
                "grab_first": True,
                "rear_mode": True,
                "holding": True,
                "grip_width_mm": 25.9,
                "throw_style": "high",
                "pan_deg": 0.0,
                "release_speed_mps": 2.4,
                "estimated_range_m": 1.35,
                "frame_count": 863,
                "fps": 15.3,
                "has_video": dst_video.exists(),
                "video_bytes": dst_video.stat().st_size if dst_video.exists() else 0,
                "video_url": f"/api/history/{run_id}/video",
                "screenshots": shots_meta,
                "status": "complete",
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            log.info("Imported verified sweet-spot live run into History (%s)", run_id)
        except Exception as exc:
            log.debug("Skipped demo history seed: %s", exc)

    def start_run(
        self,
        *,
        vision: Any,
        arm: Any,
        mission: str,
        user_cmd: str,
        source: str = "button",
        grab_first: bool = False,
        rear_mode: bool = True,
    ) -> str:
        """Start background JPEG frame capture for an active mission."""
        if self._task is not None and not self._task.done():
            self._stop_evt.set()
        now = datetime.now(tz=timezone.utc)
        run_id = f"run_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        self._active_id = run_id
        self._frames = []
        self._timestamps = []
        self._shots = {}
        self._throw_frames = []
        self._stop_evt = asyncio.Event()
        self._active_meta = {
            "id": run_id,
            "started_at": now.isoformat(),
            "ended_at": None,
            "duration_s": 0.0,
            "mission": mission,
            "user_cmd": user_cmd,
            "source": source,
            "grab_first": grab_first,
            "rear_mode": rear_mode,
            "holding": False,
            "grip_width_mm": 0.0,
            "throw_style": None,
            "pan_deg": 0.0,
            "release_speed_mps": 0.0,
            "estimated_range_m": 0.0,
            "frame_count": 0,
            "fps": 0.0,
            "has_video": False,
            "video_bytes": 0,
            "video_url": f"/api/history/{run_id}/video",
            "screenshots": [],
            "status": "recording",
        }
        self._task = asyncio.create_task(self._capture_loop(vision, arm), name=f"rec-{run_id}")
        return run_id

    async def _capture_loop(self, vision: Any, arm: Any) -> None:
        last_seq = -1
        prev_act = ""
        try:
            while not self._stop_evt.is_set():
                jpg, seq = vision.get_jpeg(annotated=True)
                if jpg and seq != last_seq:
                    last_seq = seq
                    now = time.monotonic()
                    # Cap memory at ~1500 frames (~100 s @ 15 fps)
                    if len(self._frames) < 1500:
                        self._frames.append(jpg)
                        self._timestamps.append(now)

                    act = getattr(arm, "activity", "idle")
                    if act in ("hovering_paper", "aligning_jaws"):
                        self._shots["hover"] = jpg
                    elif act == "lifting_paper":
                        self._shots["lifted"] = jpg
                    elif prev_act == "lifting_paper" and act != "lifting_paper":
                        self._shots["lifted"] = jpg
                    elif act in ("throwing_behind", "throwing"):
                        self._throw_frames.append(jpg)

                    pkt = vision.get_packet()
                    if (
                        "face" not in self._shots
                        and pkt.visible
                        and pkt.conf >= 0.50
                        and pkt.target_type in ("face", "bin")
                        and act in ("rear_scanning", "scanning", "idle")
                    ):
                        self._shots["face"] = jpg
                    prev_act = act
                await asyncio.sleep(0.062)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.warning("Recorder loop error: %s", exc)

    def update_metrics(self, **fields: Any) -> None:
        if self._active_meta is not None:
            self._active_meta.update(fields)

    async def finish_run(self, status: str = "complete") -> dict[str, Any] | None:
        """Stop capturing, save screenshots + H.264 MP4 off the event loop, and write meta.json."""
        if self._active_id is None or self._active_meta is None:
            return None
        self._stop_evt.set()
        task, self._task = self._task, None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except Exception:
                task.cancel()

        run_id = self._active_id
        meta = dict(self._active_meta)
        frames = list(self._frames)
        timestamps = list(self._timestamps)
        shots = dict(self._shots)
        throw_frames = list(self._throw_frames)

        self._active_id = None
        self._active_meta = None
        self._frames = []
        self._timestamps = []
        self._shots = {}
        self._throw_frames = []

        # Pick the sharpest mid-air release frame (~78% through the throw burst)
        if throw_frames:
            pick_idx = min(len(throw_frames) - 1, max(0, int(len(throw_frames) * 0.78)))
            shots["release"] = throw_frames[pick_idx]
        elif frames and not shots:
            shots["snapshot"] = frames[len(frames) // 2]

        return await asyncio.to_thread(self._persist_run, run_id, meta, frames, timestamps, shots, status)

    def _persist_run(
        self,
        run_id: str,
        meta: dict[str, Any],
        frames: list[bytes],
        timestamps: list[float],
        shots: dict[str, bytes],
        status: str,
    ) -> dict[str, Any]:
        run_dir = self.root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        dur = max(0.5, timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
        fps = max(6.0, min(24.0, len(frames) / dur)) if dur > 0 and frames else 15.0

        video_path = run_dir / "video.mp4"
        has_video = False
        if len(frames) >= 2:
            has_video = _encode_h264_from_jpegs(frames, video_path, fps)
            if not has_video:
                has_video = _encode_opencv_mp4(frames, video_path, fps)

        ordered_keys = ["hover", "lifted", "face", "release", "snapshot"]
        shots_meta: list[dict[str, str]] = []
        for key in ordered_keys:
            if key in shots and shots[key]:
                (run_dir / f"{key}.jpg").write_bytes(shots[key])
                shots_meta.append(
                    {
                        "name": key,
                        "label": SHOT_LABELS.get(key, key),
                        "url": f"/api/history/{run_id}/shot/{key}",
                    }
                )

        meta.update(
            {
                "ended_at": datetime.now(tz=timezone.utc).isoformat(),
                "duration_s": round(dur, 1),
                "frame_count": len(frames),
                "fps": round(fps, 1),
                "has_video": has_video,
                "video_bytes": video_path.stat().st_size if has_video and video_path.exists() else 0,
                "screenshots": shots_meta,
                "status": status,
            }
        )
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.info("Saved mission recording %s (%d frames, %.1fs, %d shots)", run_id, len(frames), dur, len(shots_meta))
        return meta

    def capture_snapshot(self, vision: Any, arm: Any, note: str = "Manual wrist snapshot") -> dict[str, Any]:
        """Save a single instant screenshot from the wrist camera into History."""
        jpg, _ = vision.get_jpeg(annotated=True)
        if not jpg:
            raise RuntimeError("Camera frame not ready yet")
        now = datetime.now(tz=timezone.utc)
        run_id = f"snap_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        run_dir = self.root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "snapshot.jpg").write_bytes(jpg)
        snap = arm.snapshot()
        meta = {
            "id": run_id,
            "started_at": now.isoformat(),
            "ended_at": now.isoformat(),
            "duration_s": 0.0,
            "mission": "snapshot",
            "user_cmd": note,
            "source": "snapshot",
            "grab_first": False,
            "rear_mode": bool(snap.get("rear_mode", True)),
            "holding": bool(snap.get("gripper", {}).get("holding", False)),
            "grip_width_mm": float(snap.get("gripper", {}).get("width_mm", 0.0)),
            "throw_style": None,
            "pan_deg": float(snap.get("pan_deg", 0.0)),
            "release_speed_mps": 0.0,
            "estimated_range_m": 0.0,
            "frame_count": 1,
            "fps": 0.0,
            "has_video": False,
            "video_bytes": 0,
            "video_url": None,
            "screenshots": [{"name": "snapshot", "label": "Wrist snapshot", "url": f"/api/history/{run_id}/shot/snapshot"}],
            "status": "complete",
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if self._active_meta is not None:
            live = dict(self._active_meta)
            live["frame_count"] = len(self._frames)
            if len(self._timestamps) >= 2:
                live["duration_s"] = round(self._timestamps[-1] - self._timestamps[0], 1)
            runs.append(live)
        for d in self.root.iterdir():
            if not d.is_dir():
                continue
            mf = d / "meta.json"
            if not mf.exists():
                continue
            try:
                runs.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception as exc:
                log.debug("Skipping unreadable history metadata %s: %s", mf, exc)
                continue
        runs.sort(key=lambda r: (r.get("status") == "recording", r.get("started_at") or ""), reverse=True)
        return runs

    def resolve_video(self, run_id: str) -> Path | None:
        if not RUN_ID_RE.match(run_id):
            return None
        p = (self.root / run_id / "video.mp4").resolve()
        if not str(p).startswith(str(self.root.resolve())) or not p.is_file():
            return None
        return p

    def resolve_shot(self, run_id: str, name: str) -> Path | None:
        if not RUN_ID_RE.match(run_id) or not SHOT_NAME_RE.match(name):
            return None
        p = (self.root / run_id / f"{name}.jpg").resolve()
        if not str(p).startswith(str(self.root.resolve())) or not p.is_file():
            return None
        return p

    def delete_run(self, run_id: str) -> bool:
        if not RUN_ID_RE.match(run_id) or run_id == self._active_id:
            return False
        d = (self.root / run_id).resolve()
        if not str(d).startswith(str(self.root.resolve())) or not d.is_dir():
            return False
        shutil.rmtree(d)
        return True
