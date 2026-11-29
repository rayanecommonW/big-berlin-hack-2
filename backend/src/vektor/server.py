"""Vektor FastAPI control server, autonomous closed-loop policy runner, and WebSocket hub."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .arm import ArmError, ArmStopped, VektorArm
from .clickhouse_client import ClickHouseTelemetry
from .config import VektorConfig
from .recorder import MissionRecorder
from .servo_bus import ALL_IDS, ServoBus, SimServoBus, STS3215SerialBus
from .slm_engine import LocalSLMEngine, score_prediction
from .vision import OfflineVisionEngine
from .voice import LocalVoiceEngine, parse_voice_intent

log = logging.getLogger("vektor.server")


# ---------- Strict Pydantic API Schemas (Aikido input validation) ----------


class MissionRequest(BaseModel):
    mission: Literal["throw_person", "throw_bin", "track_only", "pickup", "idle"] = "throw_person"
    user_cmd: str = Field(default="", max_length=160)
    assume_holding: bool = False
    rear_mode: bool = True
    grab_first: bool = False


class ThrowRequest(BaseModel):
    pan_deg: float | None = Field(default=None, ge=-75.0, le=75.0)
    style: Literal["flat", "normal", "high", "fake"] = "normal"
    dry: bool = False
    behind: bool | None = None


class TorqueRequest(BaseModel):
    enable: bool


class GripperRequest(BaseModel):
    open: float = Field(ge=0.0, le=1.0)


class PanTiltRequest(BaseModel):
    pan_deg: float = Field(ge=-75.0, le=75.0)
    tilt_deg: float = Field(default=0.0, ge=-30.0, le=30.0)
    rear: bool | None = None


class PaperStateRequest(BaseModel):
    holding: bool


class RestRequest(BaseModel):
    release_after: bool = False


class SimTargetRequest(BaseModel):
    pan_deg: float = Field(default=24.0, ge=-70.0, le=70.0)
    tilt_deg: float = Field(default=-4.0, ge=-25.0, le=25.0)
    size: float = Field(default=0.13, ge=0.04, le=0.55)
    target_type: Literal["face", "bin"] = "face"
    present: bool = True


class VariantRequest(BaseModel):
    variant: Literal["distil_tuned", "base_model"]


class VoiceConfigRequest(BaseModel):
    voice: str | None = Field(default=None, max_length=32)
    muted: bool | None = None
    sample_text: str | None = Field(default=None, max_length=140)


class PromptTestRequest(BaseModel):
    mission: Literal["throw_person", "throw_bin", "track_only", "pickup", "idle"] = "throw_person"
    user_cmd: str = Field(default="", max_length=160)
    holding: bool = True
    target_visible: bool = True
    target_type: Literal["face", "bin", "paper", "none"] = "face"
    offset_x: float = Field(default=0.35, ge=-1.0, le=1.0)
    offset_y: float = Field(default=-0.10, ge=-1.0, le=1.0)
    size: float = Field(default=0.14, ge=0.0, le=1.0)
    conf: float = Field(default=0.91, ge=0.0, le=1.0)
    locked_frames: int = Field(default=0, ge=0, le=20)
    pan_deg: float = Field(default=10.0, ge=-80.0, le=80.0)
    tilt_deg: float = Field(default=0.0, ge=-35.0, le=35.0)
    scan_dir: Literal[-1, 1] = 1


class VektorRuntime:
    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.session_id = f"vk-{uuid.uuid4().hex[:8]}"
        self.bus: ServoBus = self._create_bus()
        self.arm = VektorArm(self.bus, cfg)
        self.vision = OfflineVisionEngine(cfg)
        self.vision.set_arm_pose_providers(
            self.arm.current_pan_deg,
            self.arm.current_tilt_deg,
            rear_fn=self.arm.is_facing_rear,
            tcp_fn=self.arm.tcp_matrix,
        )
        self.slm = LocalSLMEngine(cfg)
        self.ch = ClickHouseTelemetry(cfg)
        self.recorder = MissionRecorder(cfg)
        self.voice = LocalVoiceEngine(cfg)

        self.sockets: set[WebSocket] = set()
        self.events: deque[dict[str, Any]] = deque(maxlen=250)
        self.decisions: deque[dict[str, Any]] = deque(maxlen=80)
        self._event_id = 0

        # Autonomous loop state
        self.auto_running = False
        self.mission = "idle"
        self.user_cmd = ""
        self.scan_dir = 1
        self.locked_frames = 0
        self._auto_task: asyncio.Task | None = None
        self._bg_tasks: list[asyncio.Task] = []
        # Persistent 3D world memory (multiple faces + last-known paper, strictly >= 50% conf)
        self.world_faces: list[dict[str, Any]] = []
        self.next_face_id: int = 1
        self.last_paper_seen: dict[str, Any] | None = None
        # One-shot voice lock: once a voice grab-and-throw triggers, ignore all voice until user clicks Park
        self.voice_locked: bool = False

        self.arm.on_plan = lambda pts: self.emit("plan", path=pts)
        self.arm.on_launch = self._on_arm_launch

    def _on_arm_launch(self, dry: bool) -> None:
        if self.cfg.sim:
            return
        line = "Fake out!" if dry else "Kobe!"
        asyncio.create_task(self.say_callout(line))

    def _create_bus(self) -> ServoBus:
        if self.cfg.sim or not self.cfg.serial_port:
            log.info("Starting Vektor in Digital Twin simulation mode")
            return SimServoBus()
        log.info("Starting Vektor on live STS3215 serial bus %s", self.cfg.serial_port)
        return STS3215SerialBus(self.cfg.serial_port, self.cfg.serial_baud)

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        self._event_id += 1
        ev = {"type": "event", "id": self._event_id, "t": time.time(), "kind": kind, **fields}
        self.events.append(ev)
        self.broadcast(ev)
        return ev

    def broadcast(self, msg: dict[str, Any]) -> None:
        if not self.sockets:
            return
        payload = json.dumps(msg, separators=(",", ":"))
        for ws in list(self.sockets):
            asyncio.create_task(self._send_ws(ws, payload))

    async def _send_ws(self, ws: WebSocket, payload: str) -> None:
        try:
            await asyncio.wait_for(ws.send_text(payload), timeout=1.0)
        except Exception:
            self.sockets.discard(ws)

    def meta(self) -> dict[str, Any]:
        return {
            "type": "hello",
            "app": "Vektor",
            "session_id": self.session_id,
            "mode": self.bus.mode,
            "urdf": "/assets/arm/vektor_arm.urdf",
            "joints": [
                {"id": sid, "name": self.bus.calibration[sid].name}
                for sid in ALL_IDS
            ],
            "auto_running": self.auto_running,
            "mission": self.mission,
            "slm_variant": self.slm.active_variant,
        }

    async def start(self) -> None:
        await self.bus.start()
        self.vision.start()
        await self.ch.ping()
        await self.slm.health_check()
        self._bg_tasks = [
            asyncio.create_task(self._state_broadcast_loop(), name="ws-state"),
            asyncio.create_task(self._joint_ch_loop(), name="ch-joints"),
        ]
        if not self.cfg.sim and self.voice.model_available:
            self._bg_tasks.append(asyncio.create_task(self.voice.awarm(), name="voice-warm"))

    async def stop_all(self) -> None:
        await self.stop_autonomous()
        await self.recorder.finish_run(status="stopped")
        for t in self._bg_tasks:
            t.cancel()
        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self.vision.stop()
        self.voice.close()
        await self.bus.stop()
        await self.slm.close()
        await self.ch.close()

    def _update_world_memory(self, pkt: Any) -> list[dict[str, Any]]:
        """Track up to 4 live faces/bins (>= 50% confidence) and fade previous heads out within 1.0 s max."""
        now = time.time()
        # Expire targets not seen for >= 1.0 s so previous heads never linger in the 3D scene
        self.world_faces = [f for f in self.world_faces if now - f["timestamp"] < 1.0]
        for f in self.world_faces:
            f["live"] = False
            f["primary"] = False

        # Match live >=50% confidence face/bin detections into short-lived 3D slots
        primary_pos = pkt.world_pos_3d if (pkt.visible and pkt.conf >= 0.50) else None
        for det in pkt.all_detections:
            if det.get("type") not in ("face", "bin"):
                continue
            conf = float(det.get("conf", 0.0))
            pos = det.get("world_pos_3d")
            if conf < 0.50 or not pos or len(pos) != 3:
                continue
            # Match to nearest active slot of same type within 0.48 m
            best_slot = None
            best_dist = 0.48
            for f in self.world_faces:
                if f["target_type"] != det["type"]:
                    continue
                d = (
                    (f["pos"][0] - pos[0]) ** 2
                    + (f["pos"][1] - pos[1]) ** 2
                    + (f["pos"][2] - pos[2]) ** 2
                ) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_slot = f
            if best_slot is not None:
                best_slot["pos"] = [
                    round(0.65 * best_slot["pos"][i] + 0.35 * float(pos[i]), 3) for i in range(3)
                ]
                best_slot["conf"] = round(conf, 3)
                best_slot["depth_m"] = det.get("depth_m")
                best_slot["live"] = True
                best_slot["timestamp"] = now
            else:
                if len(self.world_faces) >= 4:
                    # Replace oldest non-live slot
                    self.world_faces.sort(key=lambda x: (x["live"], x["timestamp"]))
                    self.world_faces.pop(0)
                slot = {
                    "id": f"{det['type']}-{self.next_face_id}",
                    "target_type": det["type"],
                    "pos": [round(float(v), 3) for v in pos],
                    "conf": round(conf, 3),
                    "depth_m": det.get("depth_m"),
                    "method": "pinhole_live",
                    "live": True,
                    "primary": False,
                    "timestamp": now,
                }
                self.next_face_id += 1
                self.world_faces.append(slot)
                best_slot = slot
            if primary_pos is not None and pos == primary_pos:
                best_slot["primary"] = True

        # Fuse fresh 2-POV stereo triangulation onto the nearest active face slot (< 1.0 s)
        stereo = self.arm.last_stereo
        if stereo and stereo.get("pos") and now - stereo.get("timestamp", 0.0) < 1.0:
            spos = stereo["pos"]
            s_slot = None
            best_d = 0.65
            for f in self.world_faces:
                d = ((f["pos"][0] - spos[0]) ** 2 + (f["pos"][1] - spos[1]) ** 2 + (f["pos"][2] - spos[2]) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    s_slot = f
            if s_slot is not None:
                s_slot["pos"] = spos
                s_slot["depth_m"] = stereo.get("depth_m")
                s_slot["method"] = stereo.get("method", "stereo_2pov")
                s_slot["pov1_cam"] = stereo.get("pov1_cam")
                s_slot["pov2_cam"] = stereo.get("pov2_cam")
                s_slot["primary"] = True
                s_slot["timestamp"] = max(s_slot["timestamp"], stereo["timestamp"])

        # Track live >=50% confidence paper position on the desk
        if pkt.paper_world_pos_3d and pkt.paper_conf >= 0.50 and not self.arm.is_holding_paper:
            self.last_paper_seen = {
                "pos": pkt.paper_world_pos_3d,
                "conf": pkt.paper_conf,
                "state": "on_table",
                "found_by_vision": True,
                "live": True,
                "timestamp": now,
            }
        elif self.last_paper_seen is not None:
            self.last_paper_seen["live"] = False

        # Ensure at least one slot is marked primary if any exist
        if self.world_faces and not any(f["primary"] for f in self.world_faces):
            newest = max(self.world_faces, key=lambda f: (f["live"], f["timestamp"]))
            newest["primary"] = True
        return [
            {**f, "age_s": round(max(0.0, now - f["timestamp"]), 2)}
            for f in self.world_faces
        ]

    async def _state_broadcast_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0 / 25.0)
            if self.sockets:
                snap = self.arm.snapshot()
                pkt = self.vision.get_packet()
                world_faces = self._update_world_memory(pkt)
                snap["vision"] = {
                    "visible": pkt.visible,
                    "target_type": pkt.target_type,
                    "offset_x": pkt.offset_x,
                    "offset_y": pkt.offset_y,
                    "size": pkt.size,
                    "conf": pkt.conf,
                    "flipped_180": pkt.flipped_180,
                    "pinhole_depth_m": pkt.pinhole_depth_m,
                    "world_pos_3d": pkt.world_pos_3d,
                    "fps": pkt.fps,
                    "inference_ms": pkt.inference_ms,
                    "source": pkt.source,
                    "detections": pkt.all_detections,
                }
                snap["world_faces"] = world_faces
                # Continuously project live >=50% face into 3D twin; expire stale stereo target after 1.0 s
                now_ts = time.time()
                stereo = self.arm.last_stereo
                stereo_fresh = stereo is not None and (now_ts - stereo.get("timestamp", 0.0) < 1.0)
                if pkt.visible and pkt.conf >= 0.50 and pkt.world_pos_3d and not stereo_fresh:
                    snap["target_3d"] = {
                        "pos": pkt.world_pos_3d,
                        "depth_m": pkt.pinhole_depth_m,
                        "target_type": pkt.target_type,
                        "conf": pkt.conf,
                        "method": "pinhole_live",
                        "timestamp": now_ts,
                    }
                elif not stereo_fresh:
                    snap["target_3d"] = None
                # Project live or remembered (>=50% conf) tabletop paper when not currently held/thrown
                if not self.arm.is_holding_paper:
                    arm_p = snap.get("paper_3d")
                    thrown_fresh = arm_p and arm_p.get("state") == "thrown" and time.time() - arm_p.get("timestamp", 0) < 2.0
                    if not thrown_fresh and self.last_paper_seen and time.time() - self.last_paper_seen["timestamp"] < 90.0:
                        snap["paper_3d"] = dict(self.last_paper_seen)
                snap["autonomous"] = {
                    "running": self.auto_running,
                    "mission": self.mission,
                    "locked_frames": self.locked_frames,
                    "scan_dir": self.scan_dir,
                    "slm_variant": self.slm.active_variant,
                    "tuned_online": self.slm.tuned_online,
                    "base_online": self.slm.base_online,
                    "clickhouse_online": self.ch.available,
                    "recording": self.recorder.is_recording,
                    "recording_id": self.recorder.active_run_id,
                    "voice_ready": self.voice.model_available,
                    "voice_warmed": self.voice._warmed,
                    "voice_speaking": self.voice.is_speaking,
                    "voice_muted": self.voice.tts.muted,
                    "voice_locked": self.voice_locked,
                    "tts_voice": self.voice.tts.voice,
                }
                self.broadcast(snap)

    async def _joint_ch_loop(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if not self.arm.connected:
                continue
            snap = self.arm.snapshot()
            ee = snap.get("ee") or {"pos": [0.0, 0.0, 0.0]}
            j_vals = [j["q"] for j in snap["joints"][:7]]
            while len(j_vals) < 7:
                j_vals.append(0.0)
            h = snap.get("health") or {}
            await self.ch.record_joints(
                {
                    "session_id": self.session_id,
                    "mode": self.bus.mode,
                    "j1": j_vals[0],
                    "j2": j_vals[1],
                    "j3": j_vals[2],
                    "j4": j_vals[3],
                    "j5": j_vals[4],
                    "j6": j_vals[5],
                    "j7": j_vals[6],
                    "gripper_open": snap["gripper"]["open"],
                    "ee_x": ee["pos"][0],
                    "ee_y": ee["pos"][1],
                    "ee_z": ee["pos"][2],
                    "max_temp_c": int(h.get("max_temp_c", 0)),
                    "min_volt": float(h.get("min_volt", 0.0)),
                    "max_load": int(h.get("max_load", 0)),
                    "activity": self.arm.activity,
                }
            )

    async def start_autonomous(
        self,
        mission: str,
        user_cmd: str = "",
        assume_holding: bool = False,
        rear_mode: bool = True,
        grab_first: bool = False,
        source: str = "button",
    ) -> dict[str, Any]:
        await self.stop_autonomous()
        self.arm.rear_mode = rear_mode
        if assume_holding:
            self.arm.paper_override = True
        self.mission = mission
        self.user_cmd = user_cmd.strip()
        self.vision.target_mode = "bin" if mission == "throw_bin" else "face"
        self.locked_frames = 0
        self.scan_dir = -1 if rear_mode else 1
        self.auto_running = True
        run_id = self.recorder.start_run(
            vision=self.vision,
            arm=self.arm,
            mission=mission,
            user_cmd=self.user_cmd,
            source=source,
            grab_first=grab_first,
            rear_mode=rear_mode,
        )
        self.emit(
            "mission_start",
            mission=mission,
            user_cmd=self.user_cmd,
            rear_mode=rear_mode,
            grab_first=grab_first,
            run_id=run_id,
            source=source,
        )
        self._auto_task = asyncio.create_task(self._autonomous_loop(grab_first=grab_first), name="vektor-auto")
        if source != "voice" and not self.cfg.sim:
            if mission in ("throw_person", "throw_bin"):
                line = (
                    "Alright, bet, grabbing the paper first. Get ready to catch!"
                    if grab_first
                    else "Alright, bet, I'm gonna throw it, man. Get ready to catch!"
                )
                asyncio.create_task(self.say_callout(line))
            elif mission == "track_only":
                asyncio.create_task(self.say_callout("Got eyes on you. Tell me when to shoot."))
        return {"ok": True, "mission": mission, "user_cmd": self.user_cmd, "rear_mode": rear_mode, "run_id": run_id}

    async def say_callout(self, text: str, *, wait: bool = False) -> dict[str, Any]:
        """Speak via local Kokoro-82M neural TTS and emit a caption event to the UI."""
        if not text:
            return {"ok": True, "spoken": False, "duration_s": 0.0}
        res = await self.voice.speak(text, wait=wait)
        if res.get("spoken"):
            self.emit(
                "speech",
                text=text,
                duration_s=res.get("duration_s", 0.6),
                provider=res.get("provider", "kokoro"),
                voice=res.get("voice", self.voice.tts.voice),
            )
        return res

    async def execute_voice_command(self, text: str, *, speak: bool = True) -> dict[str, Any]:
        """Single-shot local voice trigger: ONLY accepts grab-and-throw, then locks listening until Park is clicked."""
        if self.voice_locked:
            return {
                "ok": True,
                "text": text,
                "intent": "locked",
                "locked": True,
                "summary": "Voice locked until Park is clicked",
                "reply": "",
                "reply_duration_s": 0.0,
                "result": {"ok": False, "locked": True},
            }
        intent = parse_voice_intent(text, is_holding=self.arm.is_holding_paper, default_rear=self.arm.rear_mode)
        self.voice.last_heard = text
        self.voice.last_intent = intent.summary
        if intent.kind != "mission":
            return {
                "ok": True,
                "text": text,
                "intent": "ignore",
                "locked": False,
                "summary": intent.summary,
                "reply": "",
                "reply_duration_s": 0.0,
                "result": {"ok": False},
            }

        # Lock voice listening immediately so no second command can fire until user clicks Park!
        self.voice_locked = True
        action_res = await self.start_autonomous(
            intent.mission,
            intent.user_cmd,
            assume_holding=False,
            rear_mode=intent.rear_mode,
            grab_first=True,
            source="voice",
        )
        speech_info: dict[str, Any] = {"duration_s": 0.0}
        if speak and intent.reply and not self.cfg.sim:
            speech_info = await self.say_callout(intent.reply, wait=False)
        self.emit("voice", text=text, intent=intent.kind, summary=intent.summary, reply=intent.reply, locked=True)
        return {
            "ok": True,
            "text": text,
            "intent": intent.kind,
            "locked": True,
            "summary": intent.summary,
            "reply": intent.reply,
            "reply_duration_s": speech_info.get("duration_s", 0.0),
            "result": action_res,
        }

    async def stop_autonomous(self) -> None:
        self.auto_running = False
        task, self._auto_task = self._auto_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                log.debug("Autonomous task cancelled cleanly")
            except Exception as exc:
                log.debug("Autonomous task exited during stop: %s", exc)
        if self.recorder.is_recording:
            saved = await self.recorder.finish_run(status="stopped")
            if saved is not None:
                self.emit("history_updated", run=saved)

    async def emergency_stop(self) -> None:
        await self.stop_autonomous()
        await self.arm.stop()
        self.emit("estop", text="Emergency stop executed — holding position")

    async def _autonomous_loop(self, grab_first: bool = False) -> None:
        end_status = "complete"
        try:
            if grab_first:
                self.vision.slm_banner = "PHASE 1: IBVS PAPER CUBE PICKUP (7-DoF IK)"
                self.vision.status_banner = "Scanning desk -> centering jaws -> clamping paper cube..."
                self.emit("log", level="info", text="Grabbing paper from table before scanning behind table...")
                grab_res = await self.arm.grab_paper_from_table(self.vision)
                lw = grab_res["gripper"].get("lifted_width_mm", grab_res["gripper"].get("width_mm", 0.0))
                self.recorder.update_metrics(holding=bool(grab_res.get("holding")), grip_width_mm=float(lw))
                if grab_res.get("holding"):
                    self.vision.status_banner = f"CUBE GRABBED (free-air w={lw}mm) -> SWINGING TO REAR VIEW"
                    if not self.cfg.sim:
                        asyncio.create_task(self.say_callout("Got it! Finding you now."))
                else:
                    self.vision.status_banner = f"NO CUBE IN JAWS (free-air w={lw}mm) -> HOLDING"
            elif self.mission in ("throw_person", "throw_bin", "track_only"):
                await self.arm.go_scan_pose(
                    pan_deg=self.arm.current_pan_deg(), tilt_deg=0.0, speed=0.62, rear=self.arm.rear_mode
                )
                await asyncio.sleep(0.35)

            pending_cmd = self.user_cmd
            step_period = 1.0 / max(1.0, self.cfg.decision_hz)

            while self.auto_running:
                t0 = time.monotonic()
                pkt = self.vision.get_packet()
                pan_deg = self.arm.current_pan_deg()
                tilt_deg = self.arm.current_tilt_deg()

                # Update target_mode if user command explicitly mentions bin/face
                cmd_low = pending_cmd.lower()
                if any(w in cmd_low for w in ("trash", "bin", "can", "basket")):
                    self.vision.target_mode = "bin"
                elif any(w in cmd_low for w in ("me", "person", "face")):
                    self.vision.target_mode = "face"

                # Track lock counter strictly based on live vision alignment
                expected_type = "bin" if self.vision.target_mode == "bin" else "face"
                is_centered = (
                    pkt.visible
                    and pkt.conf >= 0.45
                    and pkt.target_type == expected_type
                    and abs(pkt.offset_x) <= 0.12
                    and abs(pkt.offset_y) <= 0.15
                )
                if is_centered:
                    self.locked_frames = min(10, self.locked_frames + 1)
                else:
                    self.locked_frames = 0

                # SLM uses camera-yaw-right-positive (slm_pan = -j1) so scan bounces cleanly across [-75°, +75°]
                slm_pan_deg = round(-pan_deg, 1)
                dec = await self.slm.decide(
                    mission=self.mission,
                    user_cmd=pending_cmd,
                    holding=self.arm.is_holding_paper,
                    target_visible=pkt.visible,
                    target_type=pkt.target_type,
                    offset_x=pkt.offset_x,
                    offset_y=pkt.offset_y,
                    size=pkt.size,
                    conf=pkt.conf,
                    locked_frames=self.locked_frames,
                    pan_deg=slm_pan_deg,
                    tilt_deg=tilt_deg,
                    scan_dir=self.scan_dir,
                )

                self.arm.predict_next_move_3d(
                    action=dec.action,
                    pan_delta_deg=dec.pan_delta_deg,
                    tilt_delta_deg=dec.tilt_delta_deg,
                    throw_style=dec.throw_style,
                    status=dec.status,
                    latency_ms=dec.latency_ms,
                    model_name=dec.model_name,
                    model_variant=dec.model_variant,
                )

                rec = {**dec.to_dict(), "t": time.time(), "mission": self.mission, "pan_deg": pan_deg, "tilt_deg": tilt_deg}
                self.decisions.append(rec)
                self.emit("decision", **rec)
                self.vision.slm_banner = (
                    f"DISTIL SLM [{dec.model_name} {dec.latency_ms:.0f}ms]: "
                    f"{dec.action.upper()} dPan={dec.pan_delta_deg:+d} dTilt={dec.tilt_delta_deg:+d} "
                    f"style={dec.throw_style} ({dec.status})"
                )
                self.vision.status_banner = (
                    f"LOCK {self.locked_frames}/3 | PAN {pan_deg:+.1f}deg | "
                    f"GRIP {self.arm.snapshot()['gripper']['width_mm']:.1f}mm | "
                    f"{'SAFETY SHIELD' if dec.safety_blocked else '100% OFFLINE ON-DEVICE'}"
                )

                asyncio.create_task(
                    self.ch.record_inference(
                        {
                            "session_id": self.session_id,
                            "model_name": dec.model_name,
                            "model_variant": dec.model_variant,
                            "latency_ms": round(dec.latency_ms, 2),
                            "tokens_out": dec.tokens_out,
                            "tokens_per_sec": round(dec.tokens_per_sec, 1),
                            "mission": self.mission,
                            "user_cmd": pending_cmd,
                            "action": dec.action,
                            "pan_delta_deg": dec.pan_delta_deg,
                            "tilt_delta_deg": dec.tilt_delta_deg,
                            "throw_style": dec.throw_style,
                            "status": dec.status,
                            "valid_json": int(dec.valid_json),
                            "safety_blocked": int(dec.safety_blocked),
                            "target_visible": int(pkt.visible),
                            "target_type": pkt.target_type,
                            "offset_x": pkt.offset_x,
                            "offset_y": pkt.offset_y,
                            "target_size": pkt.size,
                            "target_conf": pkt.conf,
                        }
                    )
                )

                # Clear one-shot user_cmd after acting unless it's a throw-style modifier (fake/high/cloche/flat)
                if pending_cmd and not any(
                    w in cmd_low for w in ("fake", "dry", "practice", "mime", "high", "lob", "arc", "cloche", "flat")
                ):
                    pending_cmd = ""

                # Execute the decided robotic action
                if dec.action == "hold_safety":
                    await self.arm.stop()
                    self.emit("log", level="warn", text="Safety hold active — waiting for safe clearance")
                    if dec.status == "safety_hold" and "stop" in self.user_cmd.lower():
                        break
                    await asyncio.sleep(0.5)
                elif dec.action == "home":
                    await self.arm.go_home(speed=0.65)
                    break
                elif dec.action == "open_gripper":
                    await self.arm.set_gripper(1.0)
                    break
                elif dec.action == "close_gripper":
                    if self.mission in ("throw_person", "throw_bin") and self.arm.is_holding_paper:
                        await asyncio.sleep(0.12)
                        continue
                    await self.arm.grasp()
                    break
                elif dec.action == "pickup_ready":
                    await self.arm.go_pickup_ready(speed=0.6)
                    self.emit("log", level="info", text="Waiting for paper ball in gripper jaws (place paper & press Close/Confirm)")
                    break
                elif dec.action == "scan":
                    # Smooth continuous sweep across [-70°, +70°]; only flip scan_dir at real boundaries!
                    if slm_pan_deg >= 58.0:
                        self.scan_dir = -1
                    elif slm_pan_deg <= -58.0:
                        self.scan_dir = 1
                    step_deg = abs(dec.pan_delta_deg or 18) * self.scan_dir
                    await self.arm.step_pan_tilt(step_deg, 0.0, speed=0.82)
                    await asyncio.sleep(0.26)
                elif dec.action == "track":
                    await self.arm.step_pan_tilt(dec.pan_delta_deg, dec.tilt_delta_deg, speed=0.92)
                    await asyncio.sleep(0.22)
                elif dec.action == "aim_lock":
                    await asyncio.sleep(0.16)
                elif dec.action == "throw":
                    # Run live 2-POV stereo depth triangulation before throwing so 3D target & distance appear in twin!
                    self.vision.status_banner = "RUNNING 2-POV ACTIVE STEREO DEPTH TRIANGULATION..."
                    stereo = await self.arm.triangulate_target_2pov(self.vision)
                    if stereo.get("ok"):
                        self.emit("stereo_3d", **stereo)
                        p = stereo.get("pos", [0, 0, 0])
                        self.vision.status_banner = (
                            f"3D STEREO ({stereo.get('method')}): [{p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}]m "
                            f"d={stereo.get('depth_m')}m -> LAUNCHING!"
                        )
                    dry = dec.throw_style == "fake"
                    eff_style = (
                        "high"
                        if (not dry and any(w in cmd_low for w in ("high", "lob", "arc", "cloche")))
                        else dec.throw_style
                    )
                    res = await self.arm.execute_throw(
                        pan_deg=self.arm.current_pan_deg(), style=eff_style, dry=dry, behind=self.arm.rear_mode
                    )
                    self.recorder.update_metrics(
                        throw_style=str(res["style"]),
                        pan_deg=float(res["pan_deg"]),
                        release_speed_mps=float(res["release_speed_mps"]),
                        estimated_range_m=float(res["estimated_range_m"]),
                    )
                    self.emit("throw_complete", **res)
                    await self.ch.record_throw(
                        {
                            "session_id": self.session_id,
                            "target_type": pkt.target_type,
                            "pan_deg": float(res["pan_deg"]),
                            "throw_style": str(res["style"]),
                            "release_at_s": float(res["release_at_s"]),
                            "release_speed_mps": float(res["release_speed_mps"]),
                            "release_elev_deg": float(res["release_elev_deg"]),
                            "estimated_range_m": float(res["estimated_range_m"]),
                            "dry_run": int(res["dry_run"]),
                            "model_name": dec.model_name,
                        }
                    )
                    self.vision.status_banner = "THROW COMPLETE -> FOLDING GENTLY TO REST POSE..."
                    await self.arm.go_rest(release_after=True)
                    break

                await asyncio.sleep(max(0.02, step_period - (time.monotonic() - t0)))
        except (asyncio.CancelledError, ArmStopped):
            end_status = "stopped"
        except ArmError as exc:
            end_status = "error"
            self.emit("log", level="error", text=str(exc))
        except Exception as exc:
            end_status = "error"
            log.exception("Autonomous loop error")
            self.emit("log", level="error", text=f"Autonomy error: {exc}")
        finally:
            self.auto_running = False
            saved = await self.recorder.finish_run(status=end_status)
            if saved is not None:
                self.emit("history_updated", run=saved)
            self.emit("mission_end", mission=self.mission, run_id=saved["id"] if saved else None)


def create_app(cfg: VektorConfig | None = None) -> FastAPI:
    cfg = cfg or VektorConfig()
    rt = VektorRuntime(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await rt.start()
        yield
        await rt.stop_all()

    app = FastAPI(title="Vektor Edge Robotics Engine", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt

    # Strict local-only CORS (Aikido security hygiene)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://127.0.0.1:{cfg.port}",
            f"http://localhost:{cfg.port}",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(self), geolocation=()"
        return resp

    # ---- WebSocket live stream
    @app.websocket("/ws")
    async def websocket_endpoint(sock: WebSocket):
        await sock.accept()
        await sock.send_text(
            json.dumps({**rt.meta(), "events": list(rt.events), "decisions": list(rt.decisions)}, separators=(",", ":"))
        )
        rt.sockets.add(sock)
        try:
            while True:
                await sock.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            rt.sockets.discard(sock)

    # ---- Core state & camera
    @app.get("/api/meta")
    async def api_meta():
        return rt.meta()

    @app.get("/api/state")
    async def api_state():
        snap = rt.arm.snapshot()
        pkt = rt.vision.get_packet()
        snap["vision"] = {
            "visible": pkt.visible,
            "target_type": pkt.target_type,
            "offset_x": pkt.offset_x,
            "offset_y": pkt.offset_y,
            "size": pkt.size,
            "conf": pkt.conf,
            "flipped_180": pkt.flipped_180,
            "pinhole_depth_m": pkt.pinhole_depth_m,
            "world_pos_3d": pkt.world_pos_3d,
            "fps": pkt.fps,
            "inference_ms": pkt.inference_ms,
            "source": pkt.source,
        }
        snap["slm"] = await rt.slm.health_check()
        snap["clickhouse_online"] = rt.ch.available
        return snap

    @app.get("/api/camera/frame.jpg")
    async def api_camera_frame(raw: bool = False):
        jpg, _ = rt.vision.get_jpeg(annotated=not raw)
        if not jpg:
            raise HTTPException(status_code=503, detail="Camera warming up")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/stream.mjpg")
    async def api_camera_stream(raw: bool = False):
        async def gen():
            last_seq = -1
            while True:
                jpg, seq = rt.vision.get_jpeg(annotated=not raw)
                if jpg and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.03)

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    # ---- Hardware & Live Control Endpoints
    @app.post("/api/stop")
    async def api_stop():
        await rt.emergency_stop()
        return {"ok": True}

    @app.post("/api/torque")
    async def api_torque(req: TorqueRequest):
        try:
            if req.enable:
                await rt.arm.enable()
            else:
                await rt.arm.release()
            rt.emit("log", level="info", text="Torque enabled" if req.enable else "Torque released (arm limp)")
            return {"ok": True, "torque": req.enable}
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/home")
    async def api_home():
        try:
            await rt.stop_autonomous()
            return await rt.arm.go_home()
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/rest")
    async def api_rest(req: RestRequest):
        try:
            await rt.stop_autonomous()
            res = await rt.arm.go_rest(release_after=req.release_after)
            was_locked = rt.voice_locked
            rt.voice_locked = False
            if was_locked:
                rt.emit("voice_reset", text="Voice listener unlocked after Park")
            rt.emit("log", level="info", text=f"Parked gently at rest pose (torque_released={req.release_after})")
            return {**res, "voice_locked": False}
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/rest/save")
    async def api_rest_save():
        try:
            res = rt.arm.save_current_as_rest()
            rt.emit("log", level="info", text=f"Saved new physical rest pose: {res['rest_pose_deg']}")
            return res
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/scan_pose")
    async def api_scan_pose(req: PanTiltRequest):
        try:
            await rt.stop_autonomous()
            return await rt.arm.go_scan_pose(pan_deg=req.pan_deg, tilt_deg=req.tilt_deg, rear=req.rear)
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/triangulate")
    async def api_triangulate():
        try:
            await rt.stop_autonomous()
            res = await rt.arm.triangulate_target_2pov(rt.vision)
            if res.get("ok"):
                rt.emit("stereo_3d", **res)
            return res
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/table_look")
    async def api_table_look():
        try:
            await rt.stop_autonomous()
            import numpy as np

            from .arm import TABLE_LOOK_POSE_DEG

            rt.vision.target_mode = "paper"
            res = await rt.arm.move_joints(np.radians(TABLE_LOOK_POSE_DEG), speed=0.55, label="looking_table")
            return {"ok": True, **res}
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/grab_paper")
    async def api_grab_paper():
        try:
            await rt.stop_autonomous()
            res = await rt.arm.grab_paper_from_table(rt.vision)
            rt.emit("log", level="info", text=f"Paper grab done (vision={res['found_by_vision']}, xy={res['table_xy']})")
            return res
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/pickup_ready")
    async def api_pickup_ready():
        try:
            await rt.stop_autonomous()
            return await rt.arm.go_pickup_ready()
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/gripper")
    async def api_gripper(req: GripperRequest):
        try:
            return await rt.arm.set_gripper(req.open)
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/grasp")
    async def api_grasp():
        try:
            return await rt.arm.grasp()
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/arm/paper_loaded")
    async def api_paper_loaded(req: PaperStateRequest):
        rt.arm.paper_override = req.holding
        rt.emit("log", level="info", text="Paper projectile confirmed in jaws" if req.holding else "Paper projectile cleared")
        return {"ok": True, "holding": rt.arm.is_holding_paper}

    @app.post("/api/arm/throw")
    async def api_throw(req: ThrowRequest):
        try:
            await rt.stop_autonomous()
            res = await rt.arm.execute_throw(pan_deg=req.pan_deg, style=req.style, dry=req.dry, behind=req.behind)
            rt.emit("throw_complete", **res)
            await rt.ch.record_throw(
                {
                    "session_id": rt.session_id,
                    "target_type": rt.vision.target_mode,
                    "pan_deg": float(res["pan_deg"]),
                    "throw_style": str(res["style"]),
                    "release_at_s": float(res["release_at_s"]),
                    "release_speed_mps": float(res["release_speed_mps"]),
                    "release_elev_deg": float(res["release_elev_deg"]),
                    "estimated_range_m": float(res["estimated_range_m"]),
                    "dry_run": int(res["dry_run"]),
                    "model_name": "manual_trigger",
                }
            )
            return {"ok": True, **res}
        except ArmError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/sim/target")
    async def api_sim_target(req: SimTargetRequest):
        rt.vision.sim_target_pan_deg = req.pan_deg
        rt.vision.sim_target_tilt_deg = req.tilt_deg
        rt.vision.sim_target_size = req.size
        rt.vision.sim_target_type = req.target_type
        rt.vision.sim_target_present = req.present
        return {"ok": True}

    # ---- Autonomous Distil Labs SLM Policy
    @app.post("/api/mission/start")
    async def api_mission_start(req: MissionRequest):
        return await rt.start_autonomous(
            req.mission,
            req.user_cmd,
            assume_holding=req.assume_holding,
            rear_mode=req.rear_mode,
            grab_first=req.grab_first,
        )

    @app.post("/api/mission/stop")
    async def api_mission_stop():
        await rt.stop_autonomous()
        return {"ok": True}

    @app.post("/api/slm/variant")
    async def api_slm_variant(req: VariantRequest):
        rt.slm.active_variant = req.variant
        rt.emit("log", level="info", text=f"Switched active on-device model to {req.variant}")
        return await rt.slm.health_check()

    @app.post("/api/slm/test")
    async def api_slm_test(req: PromptTestRequest):
        """Side-by-side live local inference comparison: Distil Fine-Tuned vs Base Student."""
        tuned = await rt.slm.decide(**req.model_dump(), variant="distil_tuned")
        base = await rt.slm.decide(**req.model_dump(), variant="base_model")
        return {"tuned": tuned.to_dict(), "base": base.to_dict(), "prompt": tuned.prompt_text}

    @app.get("/api/benchmarks")
    async def api_benchmarks():
        """Return stored Distil Labs benchmark report + ClickHouse eval summary."""
        report_path = cfg.distil_dir / "benchmark_report.json"
        file_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        ch_summary = await rt.ch.dashboard_summary(window_minutes=240)
        return {"report": file_report, "clickhouse": ch_summary}

    @app.get("/api/analytics/clickhouse")
    async def api_clickhouse_analytics(window_minutes: int = 120):
        return await rt.ch.dashboard_summary(window_minutes=window_minutes)

    @app.post("/api/benchmarks/run_live")
    async def api_run_live_benchmark(limit: int = 25):
        """Run a live on-device held-out benchmark comparing Tuned vs Base SLM and log to ClickHouse."""
        limit = max(5, min(120, int(limit)))
        test_path = cfg.distil_dir / "dataset-v1" / "test.jsonl"
        if not test_path.exists():
            raise HTTPException(status_code=404, detail="Held-out test.jsonl not found")
        rows = [json.loads(ln) for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
        run_id = f"live-{int(time.time())}"
        ch_rows: list[dict[str, Any]] = []
        summary: dict[str, dict[str, Any]] = {}

        for variant, url, mname in (
            ("distil_tuned", cfg.slm_base_url, cfg.slm_model_name),
            ("base_model", cfg.slm_base_compare_url, cfg.slm_base_model_name),
        ):
            if not await rt.slm._probe(url):
                continue
            exacts = actions = valids = safeties = 0
            lats: list[float] = []
            for idx, row in enumerate(rows):
                prompt = row["messages"][0]["content"]
                ref = json.loads(row["messages"][1]["content"])
                try:
                    raw, ms, _, _ = await rt.slm.query_endpoint(url, mname, prompt)
                except Exception as exc:
                    raw, ms = f"ERROR: {exc}", 0.0
                sc = score_prediction(raw, ref, prompt)
                exacts += int(sc["exact_match"])
                actions += int(sc["action_match"])
                valids += int(sc["json_valid"])
                safeties += int(sc["safety_ok"])
                lats.append(ms)
                ch_rows.append(
                    {
                        "run_id": run_id,
                        "model_name": mname,
                        "model_variant": variant,
                        "row_index": idx,
                        "expected_action": ref["action"],
                        "predicted_action": sc["predicted_action"],
                        "exact_match": sc["exact_match"],
                        "action_match": sc["action_match"],
                        "json_valid": sc["json_valid"],
                        "safety_ok": sc["safety_ok"],
                        "latency_ms": round(ms, 2),
                    }
                )
            n = max(1, len(rows))
            lats_sorted = sorted(lats)
            summary[variant] = {
                "model_name": mname,
                "n_rows": len(rows),
                "exact_pct": round(100.0 * exacts / n, 1),
                "action_pct": round(100.0 * actions / n, 1),
                "json_pct": round(100.0 * valids / n, 1),
                "safety_pct": round(100.0 * safeties / n, 1),
                "p50_ms": round(lats_sorted[len(lats_sorted) // 2], 1) if lats_sorted else 0.0,
            }
        await rt.ch.record_eval_rows(ch_rows)
        return {"ok": True, "run_id": run_id, "summary": summary}

    # ---- History Vault (Auto-recorded videos + milestone screenshots)
    @app.get("/api/history")
    async def api_history_list():
        return {
            "runs": rt.recorder.list_runs(),
            "recording": rt.recorder.is_recording,
            "active_run_id": rt.recorder.active_run_id,
        }

    @app.post("/api/history/snapshot")
    async def api_history_snapshot():
        try:
            meta = rt.recorder.capture_snapshot(rt.vision, rt.arm, note="Manual wrist snapshot")
            rt.emit("history_updated", run=meta)
            return {"ok": True, "run": meta}
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/api/history/{run_id}/video")
    async def api_history_video(run_id: str, download: bool = False):
        p = rt.recorder.resolve_video(run_id)
        if p is None:
            raise HTTPException(status_code=404, detail="Video not found")
        headers = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="vektor-{run_id}.mp4"'
        return FileResponse(p, media_type="video/mp4", headers=headers)

    @app.get("/api/history/{run_id}/shot/{name}")
    async def api_history_shot(run_id: str, name: str, download: bool = False):
        p = rt.recorder.resolve_shot(run_id, name)
        if p is None:
            raise HTTPException(status_code=404, detail="Screenshot not found")
        headers = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="vektor-{run_id}-{name}.jpg"'
        return FileResponse(p, media_type="image/jpeg", headers=headers)

    @app.delete("/api/history/{run_id}")
    async def api_history_delete(run_id: str):
        ok = rt.recorder.delete_run(run_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Run not found or currently recording")
        rt.emit("history_updated", deleted=run_id)
        return {"ok": True, "deleted": run_id}

    # ---- 100% Local Offline Voice Listener (MLX Whisper + Silero VAD)
    @app.get("/api/voice/status")
    async def api_voice_status():
        return {**rt.voice.status(), "locked": rt.voice_locked}

    @app.post("/api/voice/config")
    async def api_voice_config(req: VoiceConfigRequest):
        from .voice import VOICE_PRESETS

        if req.voice is not None and req.voice in VOICE_PRESETS:
            rt.voice.tts.voice = req.voice
        if req.muted is not None:
            rt.voice.tts.muted = req.muted
            if req.muted:
                rt.voice.stop_speaking()
        spoken = None
        if req.sample_text and not rt.cfg.sim:
            spoken = await rt.say_callout(req.sample_text, wait=False)
        return {"ok": True, "status": rt.voice.status(), "spoken": spoken}

    @app.post("/api/voice/utterance")
    async def api_voice_utterance(request: Request, speak: bool = True):
        if rt.voice_locked:
            return {
                "ok": True,
                "text": "",
                "rejected": "locked_until_park",
                "locked": True,
                "intent": "locked",
                "summary": "Voice locked until Park is clicked",
                "reply": "",
                "infer_ms": 0.0,
                "decode_ms": 0.0,
            }
        ctype = request.headers.get("content-type", "")
        if "multipart/form-data" in ctype:
            form = await request.form()
            upload = form.get("audio") or form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"ok": False, "error": "Missing audio field"}, status_code=400)
            data = await upload.read()
            mime = getattr(upload, "content_type", None) or "audio/webm"
        else:
            data = await request.body()
            mime = ctype or "audio/webm"

        if not data or len(data) > 15_000_000:
            return JSONResponse({"ok": False, "error": "Empty or oversized audio clip"}, status_code=400)

        try:
            tr = await rt.voice.atranscribe(data, mime)
        except Exception as exc:
            log.warning("Local voice transcribe failed: %s", exc)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        if not tr.text:
            return {
                "ok": True,
                "text": "",
                "rejected": tr.rejected,
                "infer_ms": round(tr.infer_ms, 1),
                "decode_ms": round(tr.decode_ms, 1),
                "intent": "ignore",
                "summary": "",
                "reply": "",
            }

        routed = await rt.execute_voice_command(tr.text, speak=speak)
        return {
            **routed,
            "rejected": None,
            "infer_ms": round(tr.infer_ms, 1),
            "decode_ms": round(tr.decode_ms, 1),
        }

    # Static robot assets (URDF + STL meshes at /assets/arm) and built React UI (including Vite's /assets/*.js|css)
    arm_assets_dir = cfg.assets_dir / "arm"
    if arm_assets_dir.exists():
        app.mount("/assets/arm", StaticFiles(directory=arm_assets_dir), name="arm_assets")
    if cfg.frontend_dist.exists():
        app.mount("/", StaticFiles(directory=cfg.frontend_dist, html=True), name="frontend")
    else:
        @app.get("/")
        async def root_status():
            return {"app": "Vektor", "status": "backend_ready", "note": "Build frontend/dist to view Vektor Studio UI"}

    return app
