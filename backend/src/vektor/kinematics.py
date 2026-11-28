"""7-DoF Forward/Inverse Kinematics and collision-clearance geometry parsed from URDF."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares

ARM_JOINT_NAMES = tuple(f"rev_motor_{i:02d}" for i in range(1, 8))
GRIPPER_JOINT_NAME = "rev_motor_08"
TIP_LINK = "Gripper_Base_v1_1"

FINGERTIP_Y = 0.1035
TCP_BACKOFF = 0.012
JAW_CENTER_X = 0.0017
GRIPPER_MAX_WIDTH = 0.0536


def _rpy_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(xyz, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy_matrix(tuple(rpy))
    T[:3, 3] = xyz
    return T


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def unit(v) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return arr / n


@dataclass
class JointSpec:
    id: int
    name: str
    pre: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass
class ArmGeometry:
    joints: np.ndarray
    wrist: np.ndarray
    tcp: np.ndarray
    tips: np.ndarray


class Kinematics7DoF:
    def __init__(self, urdf_path: str | Path) -> None:
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}

        chain = []
        link = TIP_LINK
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()

        self.joints: list[JointSpec] = []
        pending = np.eye(4)
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            pending = pending @ _transform(xyz, rpy)
            if j.get("type") == "fixed":
                continue
            lim = j.find("limit")
            self.joints.append(
                JointSpec(
                    id=len(self.joints) + 1,
                    name=j.get("name"),
                    pre=pending,
                    axis=unit([float(v) for v in j.find("axis").get("xyz").split()]),
                    lower=float(lim.get("lower")),
                    upper=float(lim.get("upper")),
                )
            )
            pending = np.eye(4)

        self.tip_post = pending
        self.lower = np.array([j.lower for j in self.joints], dtype=float)
        self.upper = np.array([j.upper for j in self.joints], dtype=float)
        self.n = len(self.joints)

        approach = unit(self.tip_post[:3, :3].T @ -self.joints[-1].axis)
        jaw_joint = next(j for j in root.findall("joint") if j.get("name") == "rev_motor_08_1")
        jaw = -unit([float(v) for v in jaw_joint.find("axis").get("xyz").split()])
        jaw = unit(jaw - approach * float(jaw @ approach))
        R_tool = np.column_stack([jaw, np.cross(approach, jaw), approach])
        self.T_tip_tool = np.eye(4)
        self.T_tip_tool[:3, :3] = R_tool
        self.T_tip_tool[:3, 3] = np.array([JAW_CENTER_X, 0.0, 0.0]) + approach * (FINGERTIP_Y - TCP_BACKOFF)
        half = GRIPPER_MAX_WIDTH / 2.0
        self._tips_tool = np.array([[half, 0.0, TCP_BACKOFF], [-half, 0.0, TCP_BACKOFF]])

    def set_limits(self, lower: list[float], upper: list[float]) -> None:
        self.lower = np.asarray(lower, dtype=float).copy()
        self.upper = np.asarray(upper, dtype=float).copy()

    def clamp(self, q, margin: float = 0.0) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lower + margin, self.upper - margin)

    def joint_frames(self, q) -> list[np.ndarray]:
        T = np.eye(4)
        frames = []
        for j, qi in zip(self.joints, q, strict=True):
            T = T @ j.pre
            R = np.eye(4)
            R[:3, :3] = axis_angle_matrix(j.axis, float(qi))
            T = T @ R
            frames.append(T)
        return frames

    def fk(self, q) -> np.ndarray:
        return self.joint_frames(q)[-1] @ self.tip_post @ self.T_tip_tool

    def _fk_and_axes(self, q):
        T = np.eye(4)
        axes = np.zeros((self.n, 3))
        origins = np.zeros((self.n, 3))
        for i, (j, qi) in enumerate(zip(self.joints, q, strict=True)):
            T = T @ j.pre
            axes[i] = T[:3, :3] @ j.axis
            origins[i] = T[:3, 3]
            R = np.eye(4)
            R[:3, :3] = axis_angle_matrix(j.axis, float(qi))
            T = T @ R
        return T @ self.tip_post @ self.T_tip_tool, axes, origins

    def jacobian(self, q) -> np.ndarray:
        T, axes, origins = self._fk_and_axes(q)
        p = T[:3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return J

    def geometry(self, q) -> ArmGeometry:
        frames = self.joint_frames(q)
        T_tip = frames[-1] @ self.tip_post
        T_tool = T_tip @ self.T_tip_tool
        tips = (T_tool[:3, :3] @ self._tips_tool.T).T + T_tool[:3, 3]
        return ArmGeometry(
            joints=np.array([F[:3, 3] for F in frames]),
            wrist=T_tip[:3, 3].copy(),
            tcp=T_tool[:3, 3].copy(),
            tips=tips,
        )

    def solve_ik(self, target_pos, approach=None, q_seed=None, margin: float = 0.06) -> tuple[bool, np.ndarray]:
        pos = np.asarray(target_pos, dtype=float)
        a_t = unit(approach) if approach is not None else None
        lo = self.lower + margin
        hi = self.upper - margin
        q0 = self.clamp(q_seed, margin) if q_seed is not None else 0.5 * (lo + hi)

        def residual(q):
            T, _, _ = self._fk_and_axes(q)
            parts = [T[:3, 3] - pos]
            if a_t is not None:
                parts.append(0.12 * (T[:3, 2] - a_t))
            parts.append(0.01 * (q - q0))
            return np.concatenate(parts)

        sol = least_squares(residual, q0, bounds=(lo, hi), method="trf", max_nfev=80).x
        T = self.fk(sol)
        pos_err = float(np.linalg.norm(T[:3, 3] - pos))
        return pos_err < 0.012, sol


def min_jerk(tau: float) -> float:
    tau = min(1.0, max(0.0, tau))
    return tau * tau * tau * (10.0 - 15.0 * tau + 6.0 * tau * tau)


@dataclass
class Trajectory:
    waypoints: np.ndarray
    duration: float
    _cum: np.ndarray

    @classmethod
    def between(cls, q0, q1, max_speed: float, max_accel: float, min_duration: float = 0.22) -> "Trajectory":
        q0 = np.asarray(q0, dtype=float)
        q1 = np.asarray(q1, dtype=float)
        n = max(2, int(math.ceil(float(np.max(np.abs(q1 - q0))) / 0.05)) + 1)
        W = np.linspace(q0, q1, n)
        seg = np.max(np.abs(np.diff(W, axis=0)), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        length = float(cum[-1])
        duration = max(min_duration, 1.875 * length / max_speed, math.sqrt(5.7735 * length / max_accel))
        return cls(waypoints=W, duration=duration, _cum=cum)

    @property
    def end(self) -> np.ndarray:
        return self.waypoints[-1]

    def sample(self, t: float) -> np.ndarray:
        length = float(self._cum[-1])
        if length <= 1e-9:
            return self.waypoints[-1].copy()
        s = min_jerk(t / self.duration) * length
        i = int(np.searchsorted(self._cum, s, side="right")) - 1
        i = min(max(i, 0), len(self.waypoints) - 2)
        span = self._cum[i + 1] - self._cum[i]
        f = 0.0 if span <= 1e-12 else (s - self._cum[i]) / span
        return self.waypoints[i] + f * (self.waypoints[i + 1] - self.waypoints[i])
