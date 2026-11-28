"""Safe high-level 7-DoF arm controller: smooth trajectories, visual servoing, and throwing."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Callable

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

log = logging.getLogger("vektor.arm")


class ArmError(Exception):
    """Actionable safety or hardware error."""


class ArmStopped(ArmError):
    """Interrupted by emergency stop."""


# Verified high-clearance outward-facing 7-DoF poses (degrees: j1..j7)
# Wrist tilted level-to-slightly-up so gripper camera sees human faces across the room above laptops.
SCAN_POSE_DEG = [0.0, -18.0, -28.0, 12.0, 0.0, 4.0, 0.0]
HOME_POSE_DEG = [0.0, -20.0, -26.0, 16.0, 0.0, 10.0, 0.0]
PICKUP_READY_DEG = [0.0, -12.0, -18.0, 26.0, 0.0, 32.0, 0.0]
REST_POSE_DEG = [0.0, -78.0, 75.0, -12.0, 0.0, -55.0, 0.0]

# High-clearance overhand throwing arc (clears desk & laptop by >22 cm throughout swing)
THROW_WINDUP_DEG = [-60.0, -55.0, -30.0, 0.0, -25.0, 0.0]  # j2..j7
THROW_END_DEG = [-18.0, -16.0, 6.0, 0.0, 6.0, 0.0]  # j2..j7
THROW_RELEASE_TIMING = {
    "high": 0.055,
    "normal": 0.082,
    "flat": 0.115,
    "fake": 0.082,
}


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
        self._bias = np.zeros(len(ARM_IDS), dtype=float)
        self.holding: bool = False
        self.paper_override: bool = False  # user can confirm light paper held in jaws
        self.activity: str = "idle"
        self.pan_deg: float = 0.0
        self.tilt_deg: float = 0.0
        self.last_throw: dict | None = None
        self.on_plan: Callable[[list[list[float]]], None] | None = None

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

    def q_goal(self) -> np.ndarray:
        vals = []
        for sid in ARM_IDS:
            r = self.bus.readings[sid]
            t = r.goal_tick if r.torque else r.tick
            vals.append(tick_to_angle(self.bus.calibration[sid], t))
        return np.array(vals, dtype=float)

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
        # Relative tilt around SCAN_POSE_DEG[5] (wrist pitch j6)
        j6_deg = math.degrees(float(self.q()[5]))
        return round(max(-30.0, min(30.0, j6_deg - SCAN_POSE_DEG[5])), 1)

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
        if self.torque_on and self.bus.readings[GRIPPER_ID].torque:
            return
        self._bias[:] = 0.0
        hold = {sid: self.bus.readings[sid].tick for sid in ALL_IDS}
        await self.bus.write_goals(hold)
        await self.bus.write_speed({**{sid: 0 for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_speed})
        await self.bus.write_acc({**{sid: self.cfg.servo_acc for sid in ARM_IDS}, GRIPPER_ID: 0})
        await self.bus.write_torque_limit(
            {**{sid: self.cfg.arm_torque_limit for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_torque_limit}
        )
        await asyncio.sleep(0.05)
        await self.bus.set_torque(ALL_IDS, True)
        self._cmd_q = self.q()
        await asyncio.sleep(0.08)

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
        speed: float = 0.75,
        label: str = "moving",
        check_clearance: bool = True,
    ) -> dict:
        async with self._lock:
            if not self.connected:
                raise ArmError("Arm not connected")
            self._stop_evt.clear()
            self.activity = label
            await self.enable()
            try:
                q0 = self._cmd_q.copy() if (self._cmd_q is not None and np.max(np.abs(self._cmd_q - self.q())) < 0.18) else self.q()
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

                # Brief settle
                settle_end = time.monotonic() + 0.35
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
                await self.bus.write_goals({GRIPPER_ID: target_tick})
                await asyncio.sleep(0.85)
                reached = self.gripper_open()
                if val > 0.55:
                    self.holding = False
                    self.paper_override = False
                else:
                    self.holding = reached > self.cfg.holding_min_open
                return {"ok": True, "open": round(reached, 3), "holding": self.is_holding_paper}
            finally:
                self.activity = "idle"

    async def grasp(self) -> dict:
        async with self._lock:
            if not self.connected:
                raise ArmError("Arm not connected")
            self._stop_evt.clear()
            self.activity = "grasping"
            await self.enable()
            try:
                closed_tick = self._gripper_tick(0.0)
                await self.bus.write_goals({GRIPPER_ID: closed_tick})
                await asyncio.sleep(0.65)
                reached = self.gripper_open()
                self.holding = reached > self.cfg.holding_min_open
                if self.holding:
                    cur = self.bus.readings[GRIPPER_ID].tick
                    step = self.cfg.grasp_squeeze_ticks * (1 if closed_tick > cur else -1)
                    await self.bus.write_goals({GRIPPER_ID: cur + step})
                return {
                    "ok": True,
                    "open": round(reached, 3),
                    "width_mm": round(reached * GRIPPER_MAX_WIDTH * 1000.0, 1),
                    "holding": self.is_holding_paper,
                }
            finally:
                self.activity = "idle"

    async def go_scan_pose(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, speed: float = 0.65) -> dict:
        pan = max(-75.0, min(75.0, float(pan_deg)))
        tilt = max(-30.0, min(30.0, float(tilt_deg)))
        deg = list(SCAN_POSE_DEG)
        deg[0] = pan
        deg[5] = SCAN_POSE_DEG[5] + tilt
        return await self.move_joints(np.radians(deg), speed=speed, label="scanning")

    async def go_home(self, speed: float = 0.65) -> dict:
        return await self.move_joints(np.radians(HOME_POSE_DEG), speed=speed, label="homing")

    async def go_pickup_ready(self, speed: float = 0.6) -> dict:
        await self.move_joints(np.radians(PICKUP_READY_DEG), speed=speed, label="pickup_ready")
        await self.set_gripper(1.0, label="pickup_open")
        return {"ok": True, "status": "ready_for_paper"}

    async def step_pan_tilt(self, pan_delta_deg: float, tilt_delta_deg: float, speed: float = 0.95) -> dict:
        cur_pan = self.current_pan_deg()
        cur_tilt = self.current_tilt_deg()
        new_pan = max(-75.0, min(75.0, cur_pan + float(pan_delta_deg)))
        new_tilt = max(-30.0, min(30.0, cur_tilt + float(tilt_delta_deg)))
        deg = list(SCAN_POSE_DEG)
        deg[0] = new_pan
        deg[5] = SCAN_POSE_DEG[5] + new_tilt
        return await self.move_joints(np.radians(deg), speed=speed, label="tracking")

    async def execute_throw(self, pan_deg: float | None = None, style: str = "normal", dry: bool = False) -> dict:
        """Safe, high-clearance 7-DoF overhand throw toward `pan_deg`."""
        target_pan = self.current_pan_deg() if pan_deg is None else max(-75.0, min(75.0, float(pan_deg)))
        style = style if style in THROW_RELEASE_TIMING else "normal"
        release_flag = not (dry or style == "fake")
        release_at = THROW_RELEASE_TIMING[style]

        # 1. Smoothly wind up high above base
        wind_deg = [target_pan, *THROW_WINDUP_DEG]
        await self.move_joints(np.radians(wind_deg), speed=0.72, label="winding_up")
        await asyncio.sleep(0.18)

        # 2. High-speed catapult whip & timed mid-arc release
        end_rad = self.kin.clamp(np.radians([target_pan, *THROW_END_DEG]), margin=self.cfg.limit_margin_rad)
        out: dict = {
            "released": False,
            "pan_deg": round(target_pan, 1),
            "style": style,
            "dry_run": not release_flag,
            "release_at_s": release_at,
            "release_speed_mps": 0.0,
            "release_elev_deg": 0.0,
            "estimated_range_m": 0.0,
        }
        async with self._lock:
            self._stop_evt.clear()
            self.activity = "throwing"
            try:
                await self.bus.write_acc({sid: 0 for sid in ALL_IDS})
                await self.bus.write_speed({sid: 0 for sid in ALL_IDS})
                await asyncio.sleep(0.03)
                q_prev = self.q()
                t_prev = time.monotonic()
                qd = np.zeros(len(ARM_IDS))
                t0 = time.monotonic()
                await self.bus.write_goals(self._arm_ticks(end_rad))
                opened = False
                peak_speed = 0.0
                peak_elev = 32.0
                fwd = np.array([math.sin(math.radians(target_pan)), math.cos(math.radians(target_pan)), 0.0])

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
                        if spd > peak_speed and vh > 0.2:
                            peak_speed = spd
                            peak_elev = math.degrees(math.atan2(vz, max(0.05, vh)))
                        if opened and not out["released"] and elapsed >= release_at + 0.03:
                            p = self.kin.fk(q_now)[:3, 3]
                            rng = max(0.25, float(p[1]) + max(0.2, vh) * (max(0.1, vz) + math.sqrt(vz * vz + 2 * 9.81 * max(0.1, float(p[2])))) / 9.81)
                            out.update(
                                released=True,
                                release_speed_mps=round(max(spd, peak_speed), 2),
                                release_elev_deg=round(peak_elev, 1),
                                estimated_range_m=round(rng, 2),
                            )
                    if elapsed > 0.36 and float(np.max(np.abs(qd))) < 0.25:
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
                await self.bus.write_speed({**{sid: 0 for sid in ARM_IDS}, GRIPPER_ID: self.cfg.gripper_speed})
                await self.bus.write_acc({**{sid: self.cfg.servo_acc for sid in ARM_IDS}, GRIPPER_ID: 0})
                if release_flag:
                    self.holding = False
                    self.paper_override = False
                self.activity = "idle"

        await asyncio.sleep(0.2)
        await self.go_scan_pose(pan_deg=target_pan, tilt_deg=0.0, speed=0.75)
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
            "pan_deg": self.current_pan_deg(),
            "tilt_deg": self.current_tilt_deg(),
            "joints": joints,
            "gripper": {
                "open": round(g_open, 3),
                "width_mm": round(g_open * GRIPPER_MAX_WIDTH * 1000.0, 1),
                "holding": self.is_holding_paper,
            },
            "ee": ee,
            "health": {
                "max_temp_c": max_temp,
                "min_volt": round(min_volt if min_volt < 90 else 0.0, 1),
                "max_load": max_load,
            },
        }
