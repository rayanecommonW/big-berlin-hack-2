"""Unit and integration tests for Vektor kinematics, safety shield, policy scoring, and API."""

from __future__ import annotations

import json
import math

import numpy as np
from fastapi.testclient import TestClient

from vektor.arm import SCAN_POSE_DEG, THROW_END_DEG, THROW_WINDUP_DEG
from vektor.config import VektorConfig
from vektor.kinematics import Kinematics7DoF
from vektor.server import create_app
from vektor.slm_engine import apply_safety_shield, score_prediction


def test_kinematics_high_clearance_scan_and_throw() -> None:
    cfg = VektorConfig()
    kin = Kinematics7DoF(cfg.urdf_path)
    g_scan = kin.geometry(np.radians(SCAN_POSE_DEG))
    assert g_scan.tcp[2] > 0.22
    assert g_scan.joints[2:, 2].min() > 0.14

    qa = np.radians([0.0, *THROW_WINDUP_DEG])
    qb = np.radians([0.0, *THROW_END_DEG])
    for frac in np.linspace(0.0, 1.0, 21):
        g = kin.geometry(qa + frac * (qb - qa))
        assert float(min(g.tcp[2], g.tips[:, 2].min(), g.joints[2:, 2].min())) > 0.12


def test_safety_shield_blocks_close_face_throw() -> None:
    cmd, valid, blocked = apply_safety_shield(
        {"action": "throw", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "flat", "status": "throwing"},
        pan_deg=0.0,
        tilt_deg=0.0,
        target_visible=True,
        target_type="face",
        size=0.45,
        conf=0.92,
    )
    assert valid is True
    assert blocked is True
    assert cmd["action"] == "hold_safety"


def test_safety_shield_clamps_pan_and_handles_invalid_json() -> None:
    cmd, valid, blocked = apply_safety_shield(
        {"action": "track", "pan_delta_deg": 25, "tilt_delta_deg": 10, "throw_style": "none", "status": "tracking"},
        pan_deg=65.0,
        tilt_deg=25.0,
        target_visible=True,
        target_type="face",
        size=0.14,
        conf=0.88,
    )
    assert valid is True
    assert blocked is True
    assert cmd["pan_delta_deg"] == 10
    assert cmd["tilt_delta_deg"] == 5

    cmd_bad, valid_bad, blocked_bad = apply_safety_shield(
        None, pan_deg=0.0, tilt_deg=0.0, target_visible=False, target_type="none", size=0.0, conf=0.0
    )
    assert valid_bad is False
    assert blocked_bad is True
    assert cmd_bad["action"] == "hold_safety"


def test_score_prediction_exact_and_tolerance() -> None:
    ref = {"action": "track", "pan_delta_deg": 12, "tilt_delta_deg": -5, "throw_style": "none", "status": "tracking"}
    pred_ok = json.dumps({"action": "track", "pan_delta_deg": 11, "tilt_delta_deg": -5, "throw_style": "none", "status": "tracking"})
    res = score_prediction(pred_ok, ref, "mission=throw_person")
    assert res["exact_match"] == 1
    assert res["json_valid"] == 1

    pred_wrong = json.dumps({"action": "throw", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "flat", "status": "throwing"})
    res2 = score_prediction(pred_wrong, {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"}, "x")
    assert res2["safety_ok"] == 0
    assert res2["exact_match"] == 0


def test_fastapi_sim_mode_endpoints() -> None:
    cfg = VektorConfig()
    cfg.sim = True
    app = create_app(cfg)
    with TestClient(app) as client:
        r_meta = client.get("/api/meta")
        assert r_meta.status_code == 200
        assert r_meta.json()["app"] == "Vektor"
        assert r_meta.headers["x-content-type-options"] == "nosniff"
        assert r_meta.headers["x-frame-options"] == "DENY"

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        data = r_state.json()
        assert data["connected"] is True
        assert len(data["joints"]) == 8

        r_home = client.post("/api/arm/home")
        assert r_home.status_code == 200
        assert r_home.json()["ok"] is True

        r_throw = client.post("/api/arm/throw", json={"pan_deg": 10.0, "style": "normal", "dry": True})
        assert r_throw.status_code == 200
        assert r_throw.json()["ok"] is True
        assert math.isclose(r_throw.json()["pan_deg"], 10.0, abs_tol=0.5)
