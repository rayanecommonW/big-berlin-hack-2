"""Unit and integration tests for Vektor kinematics, 2-POV stereo triangulation, safety shield, policy scoring, and API."""

from __future__ import annotations

import json
import math

import numpy as np
from fastapi.testclient import TestClient

from vektor.arm import (
    BACK_END_DEG,
    BACK_WINDUP_DEG,
    REAR_SCAN_POSE_DEG,
    SCAN_POSE_DEG,
    THROW_END_DEG,
    THROW_WINDUP_DEG,
)
from vektor.config import VektorConfig
from vektor.kinematics import Kinematics7DoF
from vektor.server import create_app
from vektor.slm_engine import apply_safety_shield, score_prediction
from vektor.vision import triangulate_two_rays
from vektor.voice import parse_voice_intent


def test_kinematics_high_clearance_scan_and_throw() -> None:
    cfg = VektorConfig()
    kin = Kinematics7DoF(cfg.urdf_path)

    # Front scan pose (+Y)
    g_scan = kin.geometry(np.radians(SCAN_POSE_DEG))
    assert g_scan.tcp[2] > 0.22
    assert g_scan.joints[2:, 2].min() > 0.14

    # Rear over-the-shoulder scan pose (-Y behind table)
    g_rear = kin.geometry(np.radians(REAR_SCAN_POSE_DEG))
    assert g_rear.tcp[2] > 0.22
    assert g_rear.joints[2:, 2].min() > 0.14
    T_rear = kin.fk(np.radians(REAR_SCAN_POSE_DEG))
    assert float(T_rear[1, 2]) < -0.5  # Approach points cleanly toward -Y

    # Forward throw sweep clearance
    qa = np.radians([0.0, *THROW_WINDUP_DEG])
    qb = np.radians([0.0, *THROW_END_DEG])
    for frac in np.linspace(0.0, 1.0, 21):
        g = kin.geometry(qa + frac * (qb - qa))
        assert float(min(g.tcp[2], g.tips[:, 2].min(), g.joints[2:, 2].min())) > 0.12

    # Over-the-shoulder backward throw sweep clearance (clears laptop & table)
    ba = np.radians([0.0, *BACK_WINDUP_DEG])
    bb = np.radians([0.0, *BACK_END_DEG])
    for frac in np.linspace(0.0, 1.0, 21):
        g = kin.geometry(ba + frac * (bb - ba))
        assert float(min(g.tcp[2], g.tips[:, 2].min(), g.joints[2:, 2].min())) > 0.12


def test_two_pov_stereo_triangulation_exact_math() -> None:
    target = np.array([0.12, -1.35, 0.48], dtype=float)
    o1 = np.array([-0.08, -0.25, 0.27], dtype=float)
    o2 = np.array([0.08, -0.25, 0.27], dtype=float)
    d1 = target - o1
    d1 /= np.linalg.norm(d1)
    d2 = target - o2
    d2 /= np.linalg.norm(d2)
    tri = triangulate_two_rays(o1, d1, o2, d2)
    assert tri is not None
    assert math.isclose(tri["pos"][0], target[0], abs_tol=0.005)
    assert math.isclose(tri["pos"][1], target[1], abs_tol=0.005)
    assert math.isclose(tri["pos"][2], target[2], abs_tol=0.005)
    assert tri["gap_m"] < 0.002
    assert tri["parallax_deg"] > 6.0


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
    res2 = score_prediction(
        pred_wrong,
        {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"},
        "x",
    )
    assert res2["safety_ok"] == 0
    assert res2["exact_match"] == 0


def test_voice_intent_routing() -> None:
    shoot_empty = parse_voice_intent("Hey shoot at me!", is_holding=False)
    assert shoot_empty.kind == "mission"
    assert shoot_empty.mission == "throw_person"
    assert shoot_empty.grab_first is True

    grab_throw = parse_voice_intent("Hey, can you grab the ball for me and throw it at me?", is_holding=True)
    assert grab_throw.kind == "mission"
    assert grab_throw.mission == "throw_person"
    assert grab_throw.grab_first is True
    assert grab_throw.user_cmd == "high en cloche"

    # Everything else is strictly ignored (single-command mode)
    assert parse_voice_intent("Hey look at me", is_holding=False).kind == "ignore"
    assert parse_voice_intent("Park and rest", is_holding=False).kind == "ignore"
    assert parse_voice_intent("Stop freeze!", is_holding=True).kind == "ignore"
    assert parse_voice_intent("What's the weather like?", is_holding=False).kind == "ignore"


def test_fastapi_sim_mode_endpoints(tmp_path) -> None:
    cfg = VektorConfig()
    cfg.sim = True
    cfg.rest_pose_path = tmp_path / "rest_pose.json"
    cfg.recordings_dir = tmp_path / "runs"
    app = create_app(cfg)
    with TestClient(app) as client:
        r_meta = client.get("/api/meta")
        assert r_meta.status_code == 200
        assert r_meta.json()["app"] == "Vektor"
        assert r_meta.headers["x-content-type-options"] == "nosniff"
        assert r_meta.headers["x-frame-options"] == "DENY"
        assert "microphone=(self)" in r_meta.headers["permissions-policy"]

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        data = r_state.json()
        assert data["connected"] is True
        assert len(data["joints"]) == 8
        assert "vision" in data

        r_home = client.post("/api/arm/home")
        assert r_home.status_code == 200
        assert r_home.json()["ok"] is True

        # Safe physical rest pose endpoints
        r_save_rest = client.post("/api/arm/rest/save")
        assert r_save_rest.status_code == 200
        assert r_save_rest.json()["ok"] is True
        r_rest = client.post("/api/arm/rest", json={"release_after": False})
        assert r_rest.status_code == 200
        assert r_rest.json()["ok"] is True

        # Rear dry throw behind the table
        r_throw = client.post("/api/arm/throw", json={"pan_deg": 10.0, "style": "normal", "dry": True, "behind": True})
        assert r_throw.status_code == 200
        assert r_throw.json()["ok"] is True
        assert r_throw.json()["behind"] is True
        assert math.isclose(r_throw.json()["pan_deg"], 10.0, abs_tol=0.5)

        r_sim_tgt = client.post(
            "/api/sim/target",
            json={"pan_deg": 4.0, "tilt_deg": 0.0, "size": 0.14, "target_type": "face", "present": True},
        )
        assert r_sim_tgt.status_code == 200

        # 2-POV stereo triangulation endpoint
        r_tri = client.post("/api/arm/triangulate")
        assert r_tri.status_code == 200
        assert r_tri.json()["ok"] is True
        assert len(r_tri.json()["pos"]) == 3

        # Table paper grab endpoint
        r_grab = client.post("/api/arm/grab_paper")
        assert r_grab.status_code == 200
        assert r_grab.json()["ok"] is True
        assert r_grab.json()["holding"] is True

        r_paper = client.post("/api/arm/paper_loaded", json={"holding": True})
        assert r_paper.status_code == 200
        assert r_paper.json()["holding"] is True

        # History vault starts strictly empty (zero seeded runs), then records snapshots cleanly (plus path traversal guard)
        assert client.get("/api/history").json()["runs"] == []
        r_snap = client.post("/api/history/snapshot")
        assert r_snap.status_code == 200
        run_id = r_snap.json()["run"]["id"]
        r_hist = client.get("/api/history")
        assert r_hist.status_code == 200
        assert any(r["id"] == run_id for r in r_hist.json()["runs"])
        r_shot = client.get(f"/api/history/{run_id}/shot/snapshot?download=1")
        assert r_shot.status_code == 200
        assert "attachment;" in r_shot.headers["content-disposition"]
        assert client.get("/api/history/..%2Fetc/shot/passwd").status_code in (400, 404)
        assert client.delete(f"/api/history/{run_id}").status_code == 200

        # 3D world-face memory fades/expires stale heads strictly within 1.0 s max
        import time

        from vektor.vision import VisionPacket

        rt = app.state.runtime
        rt.world_faces = [
            {
                "id": "face-old",
                "target_type": "face",
                "pos": [0.0, -1.2, 0.4],
                "conf": 0.9,
                "depth_m": 1.2,
                "method": "pinhole_live",
                "live": True,
                "primary": True,
                "timestamp": time.time() - 1.05,
            },
            {
                "id": "face-fading",
                "target_type": "face",
                "pos": [0.2, -1.1, 0.4],
                "conf": 0.9,
                "depth_m": 1.1,
                "method": "pinhole_live",
                "live": True,
                "primary": False,
                "timestamp": time.time() - 0.4,
            },
        ]
        faces_after = rt._update_world_memory(VisionPacket())
        assert [f["id"] for f in faces_after] == ["face-fading"]
        assert faces_after[0]["live"] is False
        assert 0.35 <= faces_after[0]["age_s"] < 1.0

        # Local voice status & one-shot lock until Park resets it
        r_voice = client.get("/api/voice/status")
        assert r_voice.status_code == 200
        assert r_voice.json()["locked"] is False
        app.state.runtime.voice_locked = True
        assert client.get("/api/voice/status").json()["locked"] is True
        r_blocked = client.post("/api/voice/utterance", content=b"1234", headers={"Content-Type": "audio/webm"})
        assert r_blocked.status_code == 200
        assert r_blocked.json()["rejected"] == "locked_until_park"
        assert client.post("/api/arm/rest", json={"release_after": False}).json()["voice_locked"] is False
        assert client.get("/api/voice/status").json()["locked"] is False

        r_estop = client.post("/api/stop")
        assert r_estop.status_code == 200
