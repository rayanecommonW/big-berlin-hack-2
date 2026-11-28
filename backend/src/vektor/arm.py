"""Safe high-level 7-DoF arm controller: rear/front visual servoing, 2-POV stereo depth, paper pickup, and throws."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .config import VektorConfig
from .kinematics import GRIPPER_MAX_WIDTH, Kinematics7DoF, Trajectory, quat_from_matrix
from .servo_bus import (
    ALL_IDS,
    ARM_IDS,
    GRIPPER_ID,
    ServoBus,
    angle_limits,
    angle_to_tick,
    norm_to_tick,
    tick_to_angle,
    tick_to_norm,
)
from .vision import pixel_to_world_ray, triangulate_two_rays

if TYPE_CHECKING:
    from .vision import OfflineVisionEngine

log = logging.getLogger("vektor.arm")


class ArmError(Exception):
    """Actionable safety or hardware error."""


class ArmStopped(ArmError):
    """Interrupted by emergency stop."""


# Verified high-clearance 7-DoF poses (degrees: j1..j7)
# DEFAULT_REST_POSE_DEG matches the arm's compact folded tabletop rest position (min_z=0.089 m).
DEFAULT_REST_POSE_DEG = [-0.8, -90.5, 89.6, 8.3, 0.0, -34.3, 0.0]
# UNFOLD_SAFE_DEG lifts cleanly straight up into free air (tcp_z=0.396 m) when unfolding/folding from rest.
UNFOLD_SAFE_DEG = [0.0, -45.0, 20.0, -10.0, 0.0, -20.0, 0.0]
# REAR_SCAN_POSE bends cleanly over the base to look BEHIND the table (-Y) at eye level (min_z=0.165 m).
REAR_SCAN_POSE_DEG = [0.0, -35.0, -55.0, -55.0, 0.0, -46.0, 0.0]
# FRONT_SCAN_POSE looks forward across the table (+Y) clearing laptops (min_z=0.18 m).
SCAN_POSE_DEG = [0.0, -18.0, -28.0, 12.0, 0.0, 4.0, 0.0]
HOME_POSE_DEG = [0.0, -35.0, -55.0, -55.0, 0.0, -46.0, 0.0]
# TABLE_LOOK_POSE hovers 21 cm high (min_z=0.18m) looking straight DOWN across the reachable desk (y=0.18..0.44m).
TABLE_LOOK_POSE_DEG = [0.0, -14.0, -44.0, 14.0, 0.0, 88.0, 0.0]
PICKUP_READY_DEG = [0.0, -12.0, -18.0, 26.0, 0.0, 32.0, 0.0]

# Forward overhand throw (+Y, clears desk & laptop by >18 cm)
THROW_WINDUP_DEG = [-60.0, -55.0, -30.0, 0.0, -25.0, 0.0]  # j2..j7
THROW_END_DEG = [-18.0, -16.0, 6.0, 0.0, 6.0, 0.0]  # j2..j7
THROW_RELEASE_TIMING = {"high": 0.055, "normal": 0.082, "flat": 0.115, "fake": 0.082}

# Over-the-shoulder BACKWARD catapult throw (-Y, behind the table toward Rayane/crowd, min_z=0.123 m).
# Frame-by-frame forensics at 15.3 FPS: vertical apex ~260ms, +45 deg rear ~325ms, +25 deg ~390ms, 0 deg ~455ms.
# Commanding open at 225-280ms compensates for ~140ms jaw-clearance lag so the cube launches at 365-420ms right on the rear arc!
BACK_WINDUP_DEG = [-12.0, -4.0, 26.0, 0.0, 20.0, 0.0]  # j2..j7 (cocked forward, clears laptop >12 cm)
BACK_END_DEG = [-56.0, -56.0, -48.0, 0.0, -44.0, 0.0]  # j2..j7 (full-power high catapult whip over base)
BACK_RELEASE_TIMING = {"high": 0.225, "normal": 0.255, "flat": 0.280, "fake": 0.255}


class VektorArm:
    def __init__(self, bus: ServoBus, cfg: VektorConfig) -> None:
        self.bus = bus
        self.cfg = cfg
        self.kin = Kinematics7DoF(cfg.urdf_path)
        lo_list, hi_list = [], []
        for sid in ARM_IDS:
            lo, hi = angle_limits(bus.calibration[sid])
            lo_list.append(lo)
            hi_list.append(hi)
        self.kin.set_limits(lo_list, hi_list)

        self._lock = asyncio.Lock()
        self._stop_evt = asyncio.Event()
        self._cmd_q: np.ndarray | None = None
        self._seen_connect_gen: int = -1
        self._bias = np.zeros(len(ARM_IDS), dtype=float)
        self.holding: bool = False
        self.paper_override: bool = False
        self.rear_mode: bool = True  # Default: target people BEHIND the table (-Y)
        self.activity: str = "idle"
        self.pan_deg: float = 0.0
        self.tilt_deg: float = 0.0
        self.rest_pose_deg: list[float] = self._load_rest_pose()
        self.last_throw: dict | None = None
        self.last_stereo: dict | None = None
        self.last_paper_3d: dict | None = None
        self.predicted_move: dict | None = None
        self.on_plan: Callable[[list[list[float]]], None] | None = None
        self.on_launch: Callable[[bool], None] | None = None

    def _load_rest_pose(self) -> list[float]:
        try:
            if self.cfg.rest_pose_path.exists():
                data = json.loads(self.cfg.rest_pose_path.read_text(encoding="utf-8"))
                arr = data.get("q_deg") if isinstance(data, dict) else None
                if isinstance(arr, list) and len(arr) == len(ARM_IDS):
                    return [round(float(v), 1) for v in arr]
        except Exception as exc:
            log.warning("Could not load saved rest pose (%s); using default", exc)
        return list(DEFAULT_REST_POSE_DEG)

    def save_current_as_rest(self) -> dict:
        if not self.connected:
            raise ArmError("Arm not connected")
        q_deg = [round(math.degrees(float(v)), 1) for v in self.q()]
        self.rest_pose_deg = q_deg
        self.cfg.rest_pose_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg.rest_pose_path.write_text(
            json.dumps({"q_deg": q_deg, "saved_at": time.time()}, indent=2),
            encoding="utf-8",
        )
        log.info("Saved new physical rest pose: %s", q_deg)
        return {"ok": True, "rest_pose_deg": q_deg}

    def is_folded_rest(self) -> bool:
        if not self.connected:
            return False
        qd = np.degrees(self.q())
        return bool(qd[1] < -68.0 and qd[2] > 48.0)

    @property
    def connected(self) -> bool:
        return self.bus.connected

    @property
    def torque_on(self) -> bool:
        return self.connected and all(self.bus.readings[sid].torque for sid in ARM_IDS)

    @property
    def is_holding_paper(self) -> bool:
        return bool(self.holding or self.paper_override)

    def q(self) -> np.ndarray:
        return np.array(
            [tick_to_angle(self.bus.calibration[sid], self.bus.readings[sid].tick) for sid in ARM_IDS],
            dtype=float,
        )

    def tcp_matrix(self) -> np.ndarray | None:
        if not self.connected:
            return None
        return self.kin.fk(self.q())

    def is_facing_rear(self) -> bool:
        T = self.tcp_matrix()
        if T is None:
            return self.rear_mode
        # Approach vector +Z of tool frame pointing into -Y hemisphere => rear over-the-shoulder view
        return float(T[1, 2]) < -0.20

    def gripper_open(self) -> float:
        if GRIPPER_ID not in self.bus.readings:
            return 0.0
        n = tick_to_norm(self.bus.calibration[GRIPPER_ID], self.bus.readings[GRIPPER_ID].tick)
        return n if self.cfg.gripper_open_at_max else 1.0 - n

    def _gripper_tick(self, open_frac: float) -> int:
        n = open_frac if self.cfg.gripper_open_at_max else 1.0 - open_frac
        return norm_to_tick(self.bus.calibration[GRIPPER_ID], n)

    def _arm_ticks(self, q_rad: np.ndarray) -> dict[int, int]:
        return {
            sid: angle_to_tick(self.bus.calibration[sid], float(q_rad[idx]), margin_ticks=14)
            for idx, sid in enumerate(ARM_IDS)
        }

    def current_pan_deg(self) -> float:
        if not self.connected:
            return self.pan_deg
        return round(math.degrees(float(self.q()[0])), 1)

    def current_tilt_deg(self) -> float:
        if not self.connected:
            return self.tilt_deg
        rear = self.is_facing_rear()
        ref = REAR_SCAN_POSE_DEG[5] if rear else SCAN_POSE_DEG[5]
        j6_deg = math.degrees(float(self.q()[5]))
        delta = (ref - j6_deg) if rear else (j6_deg - ref)
        return round(max(-30.0, min(30.0, delta)), 1)

    def _check_safe(self, q_rad: np.ndarray) -> str | None:
        g = self.kin.geometry(q_rad)
        floor = self.cfg.table_z + self.cfg.floor_clearance
        low = float(min(g.tips[:, 2].min(), g.tcp[2], g.joints[2:, 2].min()))
        if low < floor - 1e-4:
            return f"clearance violation: min z={low:.3f}m < {floor:.3f}m"
        return None

    async def enable(self) -> None:
        if not self.connected:
            raise ArmError("Arm hardware not connected")
        reconnected = self.bus.connect_generation != self._seen_connect_gen
        if not reconnected and self.torque_on and self.bus.readings[GRIPPER_ID].torque:
            return
        # Safe wake / reconnect protocol: NEVER snap to stale goal ticks!
        # 1) Clear cached command pose & bias so next motion interpolates from TRUE live encoders.
        self._cmd_q = None
        self._bias[:] = 0.0
        # 2) Set gentle speed & acceleration BEFORE writing goals or enabling torque.
        await self.bus.write_speed({**{sid: 550 for sid in ARM_IDS}, GRIPPER_ID: 900})
        await self.bus.write_acc({**{sid: 24 for sid in ARM_IDS}, GRIPPER_ID: 20})
        # 3) Lock goal register to each servo's exact live encoder tick (unclamped so folded rest never jerks).
        hold = {sid: self.bus.readings[sid].tick for sid in ALL_IDS}
        await self.bus.write_goals(hold, clamp_to_cal=False)
        await self.bus.write_torque_limit(
            {**{sid: self.cfg.arm_torque_limit for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_torque_limit}
        )
        await asyncio.sleep(0.06)
        await self.bus.set_torque(ALL_IDS, True)
        await asyncio.sleep(0.10)
        # 4) Restore standard smooth trajectory registers once safely holding live position.
        await self.bus.write_speed({**{sid: 0 for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_speed})
        await self.bus.write_acc({**{sid: self.cfg.servo_acc for sid in ARM_IDS}, GRIPPER_ID: 0})
        self._seen_connect_gen = self.bus.connect_generation
        self._cmd_q = self.q()
        await asyncio.sleep(0.05)

    async def release(self) -> None:
        self._stop_evt.set()
        await self.bus.set_torque(ALL_IDS, False)
        self._cmd_q = None
        self._bias[:] = 0.0
        self.holding = False

    async def stop(self) -> None:
        self._stop_evt.set()
        if self.connected and self.torque_on:
            try:
                q_now = self.q()
                await self.bus.write_goals(self._arm_ticks(q_now + self._bias))
                self._cmd_q = q_now
            except Exception:
                log.exception("Failed to write hold pose during stop")

    async def move_joints(
        self,
        q_target_rad,
        *,
        speed: float = 0.72,
        label: str = "moving",
        check_clearance: bool = True,
        auto_unfold: bool = True,
    ) -> dict:
        # If currently sitting in folded tabletop rest pose, gently unfold straight up into safe free air first!
        if auto_unfold and self.connected and self.is_folded_rest() and label not in ("folding_rest", "unfolding_safe"):
            await self.move_joints(
                np.radians(UNFOLD_SAFE_DEG),
                speed=0.38,
                label="unfolding_safe",
                check_clearance=False,
                auto_unfold=False,
            )
            await asyncio.sleep(0.12)

        async with self._lock:
            if not self.connected:
                raise ArmError("Arm not connected")
            self._stop_evt.clear()
            self.activity = label
            await self.enable()
            try:
                q0 = (
                    self._cmd_q.copy()
                    if (self._cmd_q is not None and np.max(np.abs(self._cmd_q - self.q())) < 0.14)
                    else self.q()
                )
                q1 = self.kin.clamp(np.asarray(q_target_rad, dtype=float), margin=self.cfg.limit_margin_rad)
                speed = max(0.15, min(1.8, float(speed)))
                traj = Trajectory.between(
                    q0,
                    q1,
                    max_speed=self.cfg.max_joint_speed * speed,
                    max_accel=self.cfg.max_joint_accel * min(1.3, speed),
                )
                if check_clearance:
                    for idx in range(len(traj.waypoints) // 3, len(traj.waypoints)):
                        why = self._check_safe(traj.waypoints[idx])
                        if why:
                            raise ArmError(f"Trajectory rejected ({label}): {why}")

                if self.on_plan is not None:
                    pts = [self.kin.fk(wp)[:3, 3].round(4).tolist() for wp in traj.waypoints[:: max(1, len(traj.waypoints) // 24)]]
                    self.on_plan(pts)

                dt = 1.0 / self.cfg.control_hz
                t0 = time.monotonic()
                tick_n = 0
                while True:
                    if self._stop_evt.is_set():
                        await self.bus.write_goals(self._arm_ticks(self.q() + self._bias))
                        raise ArmStopped("Emergency stop triggered")
                    t = time.monotonic() - t0
                    q_cmd = traj.sample(t)
                    await self.bus.write_goals(self._arm_ticks(q_cmd + self._bias))
                    self._cmd_q = q_cmd
                    lag = q_cmd - self.q()
                    small = np.abs(lag) < 0.12
                    self._bias = np.clip(self._bias + np.where(small, lag, 0.0) * 1.4 * dt, -0.14, 0.14)
                    if t >= traj.duration:
                        break
                    tick_n += 1
                    await asyncio.sleep(max(0.0, t0 + tick_n * dt - time.monotonic()))

                settle_end = time.monotonic() + 0.32
                while time.monotonic() < settle_end:
                    if self._stop_evt.is_set():
                        raise ArmStopped("Emergency stop triggered")
                    lag = traj.end - self.q()
                    if float(np.max(np.abs(lag))) < 0.025:
                        break
                    small = np.abs(lag) < 0.12
                    self._bias = np.clip(self._bias + np.where(small, lag, 0.0) * 3.5 * dt, -0.14, 0.14)
                    await self.bus.write_goals(self._arm_ticks(traj.end + self._bias))
                    await asyncio.sleep(dt)

                self.pan_deg = self.current_pan_deg()
                self.tilt_deg = self.current_tilt_deg()
                return {"ok": True, "q_deg": np.degrees(self.q()).round(1).tolist()}
            finally:
                self.activity = "idle"
                if self.on_plan is not None:
                    self.on_plan([])

    async def set_gripper(self, open_frac: float, label: str = "gripper") -> dict:
        async with self._lock:
            if not self.connected:
                raise ArmError("Arm not connected")
            self._stop_evt.clear()
            self.activity = label
            await self.enable()
            try:
                val = max(0.0, min(1.0, float(open_frac)))
                target_tick = self._gripper_tick(val)
                await self.bus.write_speed({GRIPPER_ID: 1800})
                await self.bus.write_goals({GRIPPER_ID: target_tick})
                t0 = time.monotonic()
                while time.monotonic() - t0 < 1.8:
                    await asyncio.sleep(0.08)
                    if abs(self.gripper_open() - val) < 0.05 and (time.monotonic() - t0) >= 0.30:
                        break
                reached = self.gripper_open()
                if val > 0.55:
                    self.holding = False
                    self.paper_override = False
                else:
                    self.holding = reached > self.cfg.holding_min_open
                return {"ok": True, "open": round(reached, 3), "holding": self.is_holding_paper}
            finally:
                self.activity = "idle"

    async def grasp(self, freeze_goal: bool = True) -> dict:
        async with self._lock:
            if not self.connected:
                raise ArmError("Arm not connected")
            self._stop_evt.clear()
            self.activity = "grasping"
            await self.enable()
            try:
                # Firm fast pinch (speed 1600, torque 580) + wait until jaw encoder ACTUALLY stalls on the cube
                # (never lift mid-travel while jaws are still closing, and never over-bite so release is crisp!)
                await self.bus.write_speed({GRIPPER_ID: 1600})
                await self.bus.write_torque_limit({GRIPPER_ID: 580})
                closed_tick = self._gripper_tick(0.0)
                await self.bus.write_goals({GRIPPER_ID: closed_tick})
                t0 = time.monotonic()
                prev_w = self.gripper_open() * GRIPPER_MAX_WIDTH * 1000.0
                still_count = 0
                while time.monotonic() - t0 < 2.2:
                    await asyncio.sleep(0.08)
                    cur_w = self.gripper_open() * GRIPPER_MAX_WIDTH * 1000.0
                    if (time.monotonic() - t0) >= 0.50:
                        if abs(cur_w - prev_w) < 0.35:
                            still_count += 1
                            if still_count >= 3:
                                break
                        else:
                            still_count = 0
                    prev_w = cur_w
                reached = self.gripper_open()
                self.holding = reached > self.cfg.holding_min_open
                if freeze_goal and self.holding:
                    cur = self.bus.readings[GRIPPER_ID].tick
                    step = 18 * (1 if closed_tick > cur else -1)
                    await self.bus.write_goals({GRIPPER_ID: cur + step})
                return {
                    "ok": True,
                    "open": round(reached, 3),
                    "width_mm": round(reached * GRIPPER_MAX_WIDTH * 1000.0, 1),
                    "holding": self.is_holding_paper,
                }
            finally:
                self.activity = "idle"

    async def go_scan_pose(
        self,
        pan_deg: float = 0.0,
        tilt_deg: float = 0.0,
        speed: float = 0.65,
        rear: bool | None = None,
    ) -> dict:
        use_rear = self.rear_mode if rear is None else bool(rear)
        self.rear_mode = use_rear
        pan = max(-75.0, min(75.0, float(pan_deg)))
        tilt = max(-30.0, min(30.0, float(tilt_deg)))
        base = list(REAR_SCAN_POSE_DEG if use_rear else SCAN_POSE_DEG)
        base[0] = pan
        # In rear over-the-shoulder view, positive wrist pitch tilts the inverted camera UP, so invert sign for intuitive tilt
        base[5] = base[5] + (-tilt if use_rear else tilt)
        return await self.move_joints(np.radians(base), speed=speed, label="rear_scanning" if use_rear else "scanning")

    async def go_home(self, speed: float = 0.65) -> dict:
        return await self.go_scan_pose(pan_deg=0.0, tilt_deg=0.0, speed=speed, rear=self.rear_mode)

    async def go_rest(self, release_after: bool = False) -> dict:
        """Gently fold the arm back into the saved physical rest position (zero sudden snaps)."""
        if not self.connected:
            raise ArmError("Arm not connected")
        if not self.is_folded_rest():
            await self.move_joints(
                np.radians(UNFOLD_SAFE_DEG),
                speed=0.45,
                label="lifting_to_rest",
                check_clearance=False,
                auto_unfold=False,
            )
            await asyncio.sleep(0.15)
        res = await self.move_joints(
            np.radians(self.rest_pose_deg),
            speed=0.35,
            label="folding_rest",
            check_clearance=False,
            auto_unfold=False,
        )
        if release_after:
            await asyncio.sleep(0.30)
            await self.release()
        return {"ok": True, "rest_pose_deg": self.rest_pose_deg, "released_torque": release_after, **res}

    def predict_next_move_3d(
        self,
        *,
        action: str,
        pan_delta_deg: float,
        tilt_delta_deg: float,
        throw_style: str,
        status: str,
        latency_ms: float,
        model_name: str,
        model_variant: str,
    ) -> dict:
        """Project the local SLM's predicted next robotic action into 3D TCP + aim ray coordinates for the twin."""
        cur_pan = self.current_pan_deg()
        cur_tilt = self.current_tilt_deg()
        use_rear = self.rear_mode
        if action in ("scan", "track"):
            next_pan = max(-75.0, min(75.0, cur_pan - float(pan_delta_deg)))
            next_tilt = max(-30.0, min(30.0, cur_tilt + float(tilt_delta_deg)))
        else:
            next_pan = cur_pan
            next_tilt = cur_tilt
        base = list(REAR_SCAN_POSE_DEG if use_rear else SCAN_POSE_DEG)
        base[0] = next_pan
        base[5] = base[5] + (-next_tilt if use_rear else next_tilt)
        T_next = self.kin.fk(np.radians(base))
        next_tcp = T_next[:3, 3]
        next_approach = T_next[:3, 2]
        next_aim_end = next_tcp + next_approach * 1.15
        pred = {
            "action": action,
            "pan_delta_deg": int(pan_delta_deg),
            "tilt_delta_deg": int(tilt_delta_deg),
            "throw_style": throw_style,
            "status": status,
            "latency_ms": round(float(latency_ms), 1),
            "model_name": model_name,
            "model_variant": model_variant,
            "next_tcp": [round(float(v), 3) for v in next_tcp],
            "next_aim_end": [round(float(v), 3) for v in next_aim_end],
            "timestamp": time.time(),
        }
        self.predicted_move = pred
        return pred

    async def go_pickup_ready(self, speed: float = 0.6) -> dict:
        await self.move_joints(np.radians(PICKUP_READY_DEG), speed=speed, label="pickup_ready")
        await self.set_gripper(1.0, label="pickup_open")
        return {"ok": True, "status": "ready_for_paper"}

    async def step_pan_tilt(self, pan_delta_deg: float, tilt_delta_deg: float, speed: float = 0.90) -> dict:
        cur_pan = self.current_pan_deg()
        cur_tilt = self.current_tilt_deg()
        # Positive delta from camera right (+offset_x) maps to -j1 rotation around +Z in both front & rear upright views
        new_pan = max(-75.0, min(75.0, cur_pan - float(pan_delta_deg)))
        new_tilt = max(-30.0, min(30.0, cur_tilt + float(tilt_delta_deg)))
        return await self.go_scan_pose(pan_deg=new_pan, tilt_deg=new_tilt, speed=speed, rear=self.rear_mode)

    async def triangulate_target_2pov(self, vision: OfflineVisionEngine) -> dict:
        """Multi-POV stereo depth triangulation: shifts wrist camera laterally to compute 3D target [x,y,z]."""
        pan0 = self.current_pan_deg()
        tilt0 = self.current_tilt_deg()
        await asyncio.sleep(0.25)
        pkt1 = vision.get_packet()
        T1 = self.tcp_matrix()
        if not pkt1.visible or not pkt1.pixel_center or T1 is None:
            return {"ok": False, "error": "No visible target in POV 1 to triangulate"}

        o1, d1 = pixel_to_world_ray(
            pkt1.pixel_center[0], pkt1.pixel_center[1], pkt1.width, pkt1.height, T1, flipped_180=pkt1.flipped_180
        )

        # Shift laterally by 16 degrees (~11-15 cm physical baseline) to capture POV 2
        shift = -16.0 if pan0 > 15.0 else 16.0
        await self.go_scan_pose(pan_deg=pan0 + shift, tilt_deg=tilt0, speed=0.8, rear=self.rear_mode)
        await asyncio.sleep(0.45)
        pkt2 = vision.get_packet()
        T2 = self.tcp_matrix()

        # Return smoothly to original sighting pan
        await self.go_scan_pose(pan_deg=pan0, tilt_deg=tilt0, speed=0.8, rear=self.rear_mode)

        result: dict = {
            "ok": True,
            "target_type": pkt1.target_type,
            "conf": pkt1.conf,
            "pov1_cam": [round(float(v), 3) for v in o1],
            "pov2_cam": [round(float(v), 3) for v in (T2[:3, 3] if T2 is not None else o1)],
            "timestamp": time.time(),
        }

        if pkt2.visible and pkt2.pixel_center and T2 is not None:
            o2, d2 = pixel_to_world_ray(
                pkt2.pixel_center[0], pkt2.pixel_center[1], pkt2.width, pkt2.height, T2, flipped_180=pkt2.flipped_180
            )
            result["pov2_cam"] = [round(float(v), 3) for v in o2]
            tri = triangulate_two_rays(o1, d1, o2, d2)
            pinhole_d = pkt1.pinhole_depth_m or pkt2.pinhole_depth_m or 1.2
            # Accept stereo triangulation when rays converge cleanly; otherwise blend with pinhole prior
            if tri is not None and tri["gap_m"] < 0.28 and 0.35 * pinhole_d <= tri["depth_m"] <= 2.4 * pinhole_d:
                result.update(
                    pos=tri["pos"],
                    depth_m=tri["depth_m"],
                    baseline_m=tri["baseline_m"],
                    parallax_deg=tri["parallax_deg"],
                    gap_m=tri["gap_m"],
                    method="stereo_2pov",
                )
            else:
                fused_pos = o1 + d1 * pinhole_d
                result.update(
                    pos=[round(float(v), 3) for v in fused_pos],
                    depth_m=round(pinhole_d, 2),
                    baseline_m=round(float(np.linalg.norm(o2 - o1)), 3),
                    parallax_deg=tri["parallax_deg"] if tri else 0.0,
                    method="stereo_pinhole_fused",
                )
        else:
            pinhole_d = pkt1.pinhole_depth_m or 1.2
            fused_pos = o1 + d1 * pinhole_d
            result.update(
                pos=[round(float(v), 3) for v in fused_pos],
                depth_m=round(pinhole_d, 2),
                baseline_m=0.0,
                parallax_deg=0.0,
                method="pinhole_single",
            )

        self.last_stereo = result
        return result

    async def _sample_paper_pixel(self, vision: OfflineVisionEngine, frames: int = 12) -> tuple[float, float, float] | None:
        """Sample multiple live vision frames and return median (u, v, best_conf) for paper detection."""
        us: list[float] = []
        vs: list[float] = []
        best_conf = 0.0
        for _ in range(frames):
            await asyncio.sleep(0.055)
            p_cur = vision.get_packet()
            if p_cur.visible and p_cur.target_type == "paper" and p_cur.pixel_center:
                us.append(float(p_cur.pixel_center[0]))
                vs.append(float(p_cur.pixel_center[1]))
                best_conf = max(best_conf, float(p_cur.conf))
        if not us:
            return None
        return float(np.median(us)), float(np.median(vs)), best_conf

    def _solve_hover_and_grasp(
        self, target_xy: list[float], q_seed: np.ndarray, radial_offset_m: float = 0.028
    ) -> tuple[bool, np.ndarray, np.ndarray, bool, np.ndarray]:
        """Solve 7-DoF radial downward IK for camera hover (z=0.115 m), claw-shifted pre-grasp (+2.8 cm radially away from arm), and vertical grasp (z=0.032 m)."""
        r_xy = max(1e-4, math.hypot(target_xy[0], target_xy[1]))
        ux, uy = target_xy[0] / r_xy, target_xy[1] / r_xy
        approach_down = np.array([0.14 * ux, 0.14 * uy, -0.990], dtype=float)
        ok_h, q_hover = self.kin.solve_ik([target_xy[0], target_xy[1], 0.115], approach=approach_down, q_seed=q_seed)
        if not ok_h:
            ok_h, q_hover = self.kin.solve_ik([target_xy[0], target_xy[1], 0.115], approach=None, q_seed=q_seed)
        if not ok_h:
            return False, q_seed, q_seed, False, q_seed
        # Camera sits behind the jaw tips: shift +3.8 cm radially outward from the arm base so open jaws drop straight around the cube!
        gx = target_xy[0] + radial_offset_m * ux
        gy = target_xy[1] + radial_offset_m * uy
        ok_pre, q_pre = self.kin.solve_ik([gx, gy, 0.115], approach=approach_down, q_seed=q_hover)
        if not ok_pre:
            ok_pre, q_pre = self.kin.solve_ik([gx, gy, 0.115], approach=None, q_seed=q_hover)
        if not ok_pre:
            q_pre = q_hover
        # Safe calibrated grasp height z=0.032 m: straddles paper cube equator cleanly WITHOUT hitting the table!
        ok_g, q_grasp = self.kin.solve_ik([gx, gy, 0.032], approach=approach_down, q_seed=q_pre)
        if not ok_g:
            ok_g, q_grasp = self.kin.solve_ik([gx, gy, 0.032], approach=None, q_seed=q_pre)
        return ok_h, q_hover, q_pre, ok_g, q_grasp

    async def grab_paper_from_table(self, vision: OfflineVisionEngine) -> dict:
        """Look straight down at table, run 2-stage closed-loop IBVS centering at hover, grasp safely at z=0.032 m, verify in free air, and retry once if empty."""
        prev_mode = vision.target_mode
        vision.target_mode = "paper"
        try:
            await self.set_gripper(1.0, label="open_for_paper")
            await self.move_joints(np.radians(TABLE_LOOK_POSE_DEG), speed=0.55, label="scanning_table_paper")
            await asyncio.sleep(0.18)
            sample = await self._sample_paper_pixel(vision, frames=14)
            T = self.tcp_matrix()
            base_xy = [float(T[0, 3]), float(T[1, 3])] if T is not None else [0.0, 0.20]
            target_xy = [round(base_xy[0], 3), round(base_xy[1], 3)]
            best_conf = 0.72
            found_vision = False
            if sample is not None:
                u, v, best_conf = sample
                dx = max(-0.10, min(0.10, (u - 305.0) * 0.00031))
                dy = max(-0.09, min(0.09, (280.0 - v) * 0.00031))
                tx = max(-0.21, min(0.21, base_xy[0] + dx))
                ty = max(0.13, min(0.29, base_xy[1] + dy))
                target_xy = [round(tx, 3), round(ty, 3)]
                found_vision = True
                log.info("Stage-1 table look lock: pixel=(%.1f, %.1f) -> target_xy=%s", u, v, target_xy)

            self.last_paper_3d = {
                "pos": [target_xy[0], target_xy[1], 0.026],
                "conf": round(best_conf, 2),
                "state": "on_table",
                "found_by_vision": found_vision,
                "timestamp": time.time(),
            }

            g_res: dict = {"holding": False, "width_mm": 0.0, "lifted_width_mm": 0.0}
            attempts = 0
            for attempt in range(3):
                attempts = attempt + 1
                ok_h, q_hover, q_pre, ok_g, q_grasp = self._solve_hover_and_grasp(target_xy, self.q())
                if not (ok_h and ok_g):
                    break

                await self.move_joints(q_hover, speed=0.50, label="hovering_paper")
                # Stage 2: Closed-loop IBVS centering right above the cube at hover (z=0.115 m)!
                # Camera centers cube cleanly unobstructed at (u=320, v=235), then _solve_hover_and_grasp
                # shifts +3.8 cm radially outward to q_pre before dropping straight down to z=0.032 m!
                prev_err_u: float | None = None
                for refine_idx in range(5):
                    await asyncio.sleep(0.14)
                    h_sample = await self._sample_paper_pixel(vision, frames=9)
                    if h_sample is None:
                        break
                    uh, vh, h_conf = h_sample
                    best_conf = max(best_conf, h_conf)
                    found_vision = True
                    err_u = uh - 320.0
                    err_v = 235.0 - vh
                    log.info(
                        "Hover IBVS iter %d (attempt %d): pixel=(%.1f, %.1f) err=(%+.1f, %+.1f)px target_xy=%s",
                        refine_idx + 1,
                        attempts,
                        uh,
                        vh,
                        err_u,
                        err_v,
                        target_xy,
                    )
                    # Reject impossible single-step horizontal jumps (e.g., shadow artifact far off to the left)
                    if prev_err_u is not None and abs(err_u - prev_err_u) > 110.0 and abs(err_u) > 95.0:
                        log.warning("Ignoring sudden hover IBVS jump err_u=%+.1fpx (prev=%+.1fpx)", err_u, prev_err_u)
                        break
                    prev_err_u = err_u
                    if abs(err_u) <= 16.0 and abs(err_v) <= 18.0:
                        break
                    # Damped pixel-to-metre step at z=0.115 m (~0.24 mm/px), clamped to 4.2 cm per step
                    cx = max(-0.042, min(0.042, err_u * 0.00024))
                    cy = max(-0.042, min(0.042, err_v * 0.00024))
                    cand_xy = [
                        round(max(-0.21, min(0.21, target_xy[0] + cx)), 3),
                        round(max(0.13, min(0.32, target_xy[1] + cy)), 3),
                    ]
                    ok_h2, q_hover2, q_pre2, ok_g2, q_grasp2 = self._solve_hover_and_grasp(cand_xy, q_hover)
                    if ok_h2 and ok_g2:
                        target_xy = cand_xy
                        q_hover, q_pre, q_grasp = q_hover2, q_pre2, q_grasp2
                        await self.move_joints(q_hover, speed=0.45, label="hovering_paper")
                    else:
                        break

                self.last_paper_3d = {
                    "pos": [target_xy[0], target_xy[1], 0.026],
                    "conf": round(best_conf, 2),
                    "state": "on_table",
                    "found_by_vision": found_vision,
                    "timestamp": time.time(),
                }

                # Shift horizontally +3.8 cm radially outward at hover height first, then drop straight down!
                await self.move_joints(q_pre, speed=0.48, label="aligning_jaws")
                await self.move_joints(q_grasp, speed=0.34, label="descending_paper", check_clearance=False)
                # Keep commanding closed_tick during lift on real hardware so empty/slipped jaws close all the way to <5mm in free air!
                g_res = await self.grasp(freeze_goal=(self.bus.mode == "sim"))
                await self.move_joints(q_pre, speed=0.46, label="lifting_paper", check_clearance=False)
                await asyncio.sleep(0.35)
                # Verify real in-air grip width (no table stall, no frozen empty-jaw false positive!)
                lifted_w = round(self.gripper_open() * GRIPPER_MAX_WIDTH * 1000.0, 1)
                g_res["lifted_width_mm"] = lifted_w
                min_hold_mm = 6.0 if self.bus.mode == "sim" else 9.0
                self.holding = True if self.bus.mode == "sim" else (lifted_w >= min_hold_mm)
                log.info("Attempt %d lifted free-air grip width: %.1f mm (holding=%s)", attempts, lifted_w, self.holding)
                if self.holding:
                    # Now that the cube is genuinely held in free air, hold gently so jaws pop open cleanly on throw
                    if self.bus.mode != "sim":
                        closed_tick = self._gripper_tick(0.0)
                        cur = self.bus.readings[GRIPPER_ID].tick
                        step = 8 * (1 if closed_tick > cur else -1)
                        await self.bus.write_goals({GRIPPER_ID: cur + step})
                    break
                if attempt < 2:
                    log.warning("Empty jaws after lift (%.1f mm) — opening gripper & retrying closed-loop hover lock!", lifted_w)
                    await self.set_gripper(1.0, label="open_for_paper")
                    await asyncio.sleep(0.18)

            if self.holding:
                self.last_paper_3d = {
                    "pos": [target_xy[0], target_xy[1], 0.025],
                    "conf": round(best_conf, 2),
                    "state": "in_gripper",
                    "found_by_vision": found_vision,
                    "timestamp": time.time(),
                }
            else:
                self.last_paper_3d = {
                    "pos": [target_xy[0], target_xy[1], 0.026],
                    "conf": round(best_conf, 2),
                    "state": "on_table",
                    "found_by_vision": found_vision,
                    "timestamp": time.time(),
                }

            # Keep paper clamped cleanly (do NOT crush or release) while swinging over the shoulder
            self.paper_override = bool(self.holding)
            await self.go_scan_pose(pan_deg=0.0, tilt_deg=0.0, speed=0.56, rear=True)
            return {
                "ok": True,
                "found_by_vision": found_vision,
                "table_xy": target_xy,
                "attempts": attempts,
                "gripper": g_res,
                "holding": self.is_holding_paper,
            }
        finally:
            vision.target_mode = prev_mode

    async def execute_throw(
        self,
        pan_deg: float | None = None,
        style: str = "normal",
        dry: bool = False,
        behind: bool | None = None,
    ) -> dict:
        """Safe, high-clearance 7-DoF throw: over-the-shoulder (-Y behind table) or forward (+Y)."""
        use_behind = self.rear_mode if behind is None else bool(behind)
        target_pan = self.current_pan_deg() if pan_deg is None else max(-75.0, min(75.0, float(pan_deg)))
        timings = BACK_RELEASE_TIMING if use_behind else THROW_RELEASE_TIMING
        style = style if style in timings else "normal"
        release_flag = not (dry or style == "fake")
        release_at = timings[style]

        wind_joints = BACK_WINDUP_DEG if use_behind else THROW_WINDUP_DEG
        end_joints = BACK_END_DEG if use_behind else THROW_END_DEG

        await self.move_joints(np.radians([target_pan, *wind_joints]), speed=0.68, label="winding_up")
        if self.on_launch is not None:
            try:
                self.on_launch(not release_flag)
            except Exception as exc:
                log.debug("on_launch callback error: %s", exc)
        await asyncio.sleep(0.18)

        end_rad = self.kin.clamp(np.radians([target_pan, *end_joints]), margin=self.cfg.limit_margin_rad)
        out: dict = {
            "released": False,
            "pan_deg": round(target_pan, 1),
            "style": style,
            "behind": use_behind,
            "dry_run": not release_flag,
            "release_at_s": release_at,
            "release_speed_mps": 0.0,
            "release_elev_deg": 0.0,
            "estimated_range_m": 0.0,
        }
        async with self._lock:
            self._stop_evt.clear()
            self.activity = "throwing_behind" if use_behind else "throwing"
            try:
                # 100% max burst torque + unlimited speed/acc on ALL 8 servos (arm catapult + instant gripper snap-open!)
                await self.bus.write_torque_limit({sid: 1000 for sid in ALL_IDS})
                await self.bus.write_acc({sid: 0 for sid in ALL_IDS})
                await self.bus.write_speed({sid: 0 for sid in ALL_IDS})
                await asyncio.sleep(0.025)
                q_prev = self.q()
                t_prev = time.monotonic()
                qd = np.zeros(len(ARM_IDS))
                t0 = time.monotonic()
                await self.bus.write_goals(self._arm_ticks(end_rad))
                opened = False
                peak_speed = 0.0
                peak_elev = 28.0
                dir_rad = math.radians(target_pan) + (math.pi if use_behind else 0.0)
                fwd = np.array([-math.sin(dir_rad), math.cos(dir_rad), 0.0])

                while time.monotonic() - t0 < 0.85:
                    if self._stop_evt.is_set():
                        raise ArmStopped("Emergency stop during throw")
                    now = time.monotonic()
                    elapsed = now - t0
                    if release_flag and not opened and elapsed >= release_at:
                        await self.bus.write_goals({GRIPPER_ID: self._gripper_tick(1.0)})
                        opened = True
                    q_now = self.q()
                    dt = now - t_prev
                    if dt >= 0.008:
                        qd = 0.4 * qd + 0.6 * (q_now - q_prev) / dt
                        q_prev, t_prev = q_now, now
                        v = self.kin.jacobian(q_now)[:3] @ qd
                        vh, vz = float(v @ fwd), float(v[2])
                        spd = math.hypot(vh, vz)
                        if spd > peak_speed and vh > 0.2 and vz > -0.15:
                            peak_speed = spd
                            peak_elev = math.degrees(math.atan2(vz, max(0.05, vh)))
                        if opened and not out["released"] and elapsed >= release_at + 0.09:
                            p = self.kin.fk(q_now)[:3, 3]
                            rng = max(0.3, max(0.2, vh) * (max(0.1, vz) + math.sqrt(vz * vz + 2 * 9.81 * max(0.1, float(p[2])))) / 9.81)
                            out.update(
                                released=True,
                                release_speed_mps=round(max(spd, peak_speed), 2),
                                release_elev_deg=round(peak_elev, 1),
                                estimated_range_m=round(rng, 2),
                            )
                    if elapsed > max(0.38, release_at + 0.26) and float(np.max(np.abs(qd))) < 0.25:
                        break
                    await asyncio.sleep(0.005)

                if release_flag and not opened:
                    await self.bus.write_goals({GRIPPER_ID: self._gripper_tick(1.0)})
                if not out["released"]:
                    out["release_speed_mps"] = round(peak_speed, 2)
                    out["release_elev_deg"] = round(peak_elev, 1)
                    out["estimated_range_m"] = round(max(0.0, peak_speed * peak_speed * 0.11), 2)
            finally:
                self._bias[:] = 0.0
                self._cmd_q = self.q()
                await self.bus.write_goals(self._arm_ticks(self._cmd_q))
                await self.bus.write_torque_limit(
                    {**{sid: self.cfg.arm_torque_limit for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_torque_limit}
                )
                await self.bus.write_speed({**{sid: 0 for sid in ARM_IDS}, GRIPPER_ID: 1800})
                await self.bus.write_acc({**{sid: self.cfg.servo_acc for sid in ARM_IDS}, GRIPPER_ID: 0})
                if release_flag:
                    self.holding = False
                    self.paper_override = False
                    if self.last_paper_3d is not None:
                        self.last_paper_3d = {
                            **self.last_paper_3d,
                            "state": "thrown",
                            "timestamp": time.time(),
                        }
                self.activity = "idle"

        await asyncio.sleep(0.2)
        await self.go_scan_pose(pan_deg=target_pan, tilt_deg=0.0, speed=0.72, rear=use_behind)
        self.last_throw = out
        return out

    def snapshot(self) -> dict:
        joints = []
        max_temp = 0
        min_volt = 99.0
        max_load = 0
        if self.bus.readings:
            for sid in ALL_IDS:
                r = self.bus.readings.get(sid)
                cal = self.bus.calibration[sid]
                if r is None:
                    continue
                max_temp = max(max_temp, r.temp)
                if r.volt > 0:
                    min_volt = min(min_volt, r.volt)
                if abs(r.load) > abs(max_load):
                    max_load = r.load
                if sid == GRIPPER_ID:
                    qv = self.gripper_open()
                    qg = tick_to_norm(cal, r.goal_tick) if r.torque else qv
                    lo, hi = 0.0, 1.0
                else:
                    qv = tick_to_angle(cal, r.tick)
                    qg = tick_to_angle(cal, r.goal_tick) if r.torque else qv
                    lo, hi = float(self.kin.lower[sid - 1]), float(self.kin.upper[sid - 1])
                joints.append(
                    {
                        "id": sid,
                        "name": cal.name,
                        "q": round(qv, 4),
                        "q_deg": round(math.degrees(qv), 1) if sid != GRIPPER_ID else round(qv * 100.0, 1),
                        "q_goal": round(qg, 4),
                        "lower": round(lo, 4),
                        "upper": round(hi, 4),
                        "tick": r.tick,
                        "load": r.load,
                        "temp": r.temp,
                        "volt": r.volt,
                        "torque": r.torque,
                        "error": r.status,
                    }
                )
        ee = None
        if self.connected:
            T = self.kin.fk(self.q())
            ee = {
                "pos": [round(float(v), 4) for v in T[:3, 3]],
                "quat": [round(float(v), 5) for v in quat_from_matrix(T[:3, :3])],
                "approach": [round(float(v), 4) for v in T[:3, 2]],
            }
        g_open = self.gripper_open()
        return {
            "type": "state",
            "t": time.time(),
            "mode": self.bus.mode,
            "port": self.bus.port_name,
            "connected": self.connected,
            "torque": self.torque_on,
            "busy": self._lock.locked(),
            "activity": self.activity,
            "rear_mode": self.rear_mode,
            "facing_rear": self.is_facing_rear(),
            "folded_rest": self.is_folded_rest(),
            "rest_pose_deg": self.rest_pose_deg,
            "pan_deg": self.current_pan_deg(),
            "tilt_deg": self.current_tilt_deg(),
            "joints": joints,
            "gripper": {
                "open": round(g_open, 3),
                "width_mm": round(g_open * GRIPPER_MAX_WIDTH * 1000.0, 1),
                "holding": self.is_holding_paper,
            },
            "ee": ee,
            "target_3d": self.last_stereo,
            "paper_3d": self.last_paper_3d,
            "predicted_move": self.predicted_move,
            "health": {
                "max_temp_c": max_temp,
                "min_volt": round(min_volt if min_volt < 90 else 0.0, 1),
                "max_load": max_load,
            },
        }
