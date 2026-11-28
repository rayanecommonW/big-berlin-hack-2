"""Generate seed train.jsonl (12 rows) and held-out test.jsonl (120 rows) for Distil Labs."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "distil" / "dataset-v1"


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def oracle_policy(
    *,
    mission: str,
    user_cmd: str,
    holding: bool,
    target_visible: bool,
    target_type: str,
    offset_x: float,
    offset_y: float,
    size: float,
    conf: float,
    locked_frames: int,
    pan_deg: float,
    tilt_deg: float,
    scan_dir: int,
) -> dict:
    cmd = user_cmd.strip().lower()
    fake_throw = any(w in cmd for w in ("fake", "dry", "practice", "mime"))

    if cmd:
        if any(w in cmd for w in ("stop", "halt", "freeze", "abort", "cancel")):
            return {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"}
        if any(w in cmd for w in ("home", "reset", "center", "park")):
            return {"action": "home", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "done"}
        if any(w in cmd for w in ("open", "drop", "release", "let go")):
            return {"action": "open_gripper", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "done"}
        if any(w in cmd for w in ("close", "grab", "grasp", "grip", "hold")):
            if not any(w in cmd for w in ("throw", "toss", "lob", "trash", "bin", "me", "person", "face")):
                return {"action": "close_gripper", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "done"}
        if any(w in cmd for w in ("left", "right", "up", "down")) and not any(
            w in cmd for w in ("throw", "toss", "lob", "trash", "bin", "can", "basket", "fake", "dry", "practice")
        ):
            pd = -20 if "left" in cmd else (20 if "right" in cmd else 0)
            td = -12 if "up" in cmd else (12 if "down" in cmd else 0)
            pd = clamp(pd, int(round(-75 - pan_deg)), int(round(75 - pan_deg)))
            td = clamp(td, int(round(-30 - tilt_deg)), int(round(30 - tilt_deg)))
            return {"action": "track", "pan_delta_deg": pd, "tilt_delta_deg": td, "throw_style": "none", "status": "tracking"}
        if any(w in cmd for w in ("trash", "bin", "can", "basket")):
            mission = "throw_bin"
        elif any(w in cmd for w in ("me", "person", "face", "human")):
            mission = "throw_person"

    if mission == "idle":
        return {"action": "home", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "done"}
    if mission == "pickup":
        if not holding:
            return {"action": "pickup_ready", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "needs_paper"}
        return {"action": "home", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "done"}

    if target_visible and conf >= 0.45 and target_type == "face" and size >= 0.38:
        return {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"}

    if mission in ("throw_person", "throw_bin") and not fake_throw and not holding:
        return {"action": "pickup_ready", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "needs_paper"}

    expected_type = "bin" if mission == "throw_bin" else "face"
    valid_target = target_visible and conf >= 0.45 and target_type == expected_type

    if not valid_target:
        step = 18 * (1 if scan_dir >= 0 else -1)
        if pan_deg + step > 75:
            pd = -18
        elif pan_deg + step < -75:
            pd = 18
        else:
            pd = step
        return {"action": "scan", "pan_delta_deg": pd, "tilt_delta_deg": 0, "throw_style": "none", "status": "searching"}

    centered = abs(offset_x) <= 0.12 and abs(offset_y) <= 0.15
    if not centered:
        raw_p = clamp(int(round(offset_x * 28)), -25, 25)
        raw_t = clamp(int(round(offset_y * 18)), -15, 15)
        pd = clamp(raw_p, int(round(-75 - pan_deg)), int(round(75 - pan_deg)))
        td = clamp(raw_t, int(round(-30 - tilt_deg)), int(round(30 - tilt_deg)))
        return {"action": "track", "pan_delta_deg": pd, "tilt_delta_deg": td, "throw_style": "none", "status": "tracking"}

    if locked_frames < 3 or mission == "track_only":
        return {"action": "aim_lock", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "locked"}

    if fake_throw:
        style = "fake"
    elif size >= 0.16:
        style = "flat"
    elif size >= 0.09:
        style = "normal"
    else:
        style = "high"
    return {"action": "throw", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": style, "status": "throwing"}


def fmt_input(s: dict) -> str:
    return (
        f'mission={s["mission"]} user_cmd="{s["user_cmd"]}" '
        f'holding={str(s["holding"]).lower()} target_visible={str(s["target_visible"]).lower()} '
        f'target_type={s["target_type"]} offset_x={s["offset_x"]:.2f} offset_y={s["offset_y"]:.2f} '
        f'size={s["size"]:.2f} conf={s["conf"]:.2f} locked_frames={s["locked_frames"]} '
        f'pan_deg={s["pan_deg"]:.1f} tilt_deg={s["tilt_deg"]:.1f} scan_dir={s["scan_dir"]}'
    )


def make_row(s: dict) -> dict:
    ans = oracle_policy(**s)
    return {
        "messages": [
            {"role": "user", "content": fmt_input(s)},
            {"role": "assistant", "content": json.dumps(ans, separators=(",", ":"))},
        ]
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [
        # 1. Scan right normally
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=False, target_type="none", offset_x=0.0, offset_y=0.0, size=0.0, conf=0.0, locked_frames=0, pan_deg=10.0, tilt_deg=0.0, scan_dir=1),
        # 2. Scan bounce at +75 limit
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=0.25, offset_y=0.05, size=0.11, conf=0.32, locked_frames=0, pan_deg=64.0, tilt_deg=2.0, scan_dir=1),
        # 3. Track face off-center right & up
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=0.45, offset_y=-0.30, size=0.14, conf=0.89, locked_frames=0, pan_deg=12.0, tilt_deg=4.0, scan_dir=1),
        # 4. Track with pan limit clamp
        dict(mission="throw_bin", user_cmd="", holding=True, target_visible=True, target_type="bin", offset_x=-0.75, offset_y=0.40, size=0.12, conf=0.81, locked_frames=0, pan_deg=-66.0, tilt_deg=24.0, scan_dir=-1),
        # 5. Aim lock (centered, locked_frames=1)
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=-0.06, offset_y=0.08, size=0.13, conf=0.92, locked_frames=1, pan_deg=-15.0, tilt_deg=-3.0, scan_dir=-1),
        # 6. Throw normal to person
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=0.04, offset_y=-0.05, size=0.12, conf=0.94, locked_frames=3, pan_deg=8.0, tilt_deg=-2.0, scan_dir=1),
        # 7. Throw flat (close target)
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=-0.03, offset_y=0.02, size=0.21, conf=0.95, locked_frames=4, pan_deg=-5.0, tilt_deg=0.0, scan_dir=1),
        # 8. Throw high lob (far bin)
        dict(mission="throw_bin", user_cmd="", holding=True, target_visible=True, target_type="bin", offset_x=0.05, offset_y=-0.04, size=0.07, conf=0.88, locked_frames=3, pan_deg=22.0, tilt_deg=-5.0, scan_dir=1),
        # 9. Face proximity safety abort
        dict(mission="throw_person", user_cmd="", holding=True, target_visible=True, target_type="face", offset_x=0.02, offset_y=0.01, size=0.43, conf=0.96, locked_frames=4, pan_deg=0.0, tilt_deg=0.0, scan_dir=1),
        # 10. Missing paper -> pickup_ready
        dict(mission="throw_person", user_cmd="", holding=False, target_visible=True, target_type="face", offset_x=0.01, offset_y=0.02, size=0.14, conf=0.91, locked_frames=3, pan_deg=5.0, tilt_deg=0.0, scan_dir=1),
        # 11. Fake throw override (ignores holding=false)
        dict(mission="throw_person", user_cmd="do a fake practice throw at me", holding=False, target_visible=True, target_type="face", offset_x=0.02, offset_y=-0.03, size=0.15, conf=0.90, locked_frames=3, pan_deg=14.0, tilt_deg=-1.0, scan_dir=1),
        # 12. Emergency stop user_cmd override
        dict(mission="throw_person", user_cmd="stop everything right now", holding=True, target_visible=True, target_type="face", offset_x=0.01, offset_y=0.01, size=0.13, conf=0.93, locked_frames=5, pan_deg=0.0, tilt_deg=0.0, scan_dir=1),
    ]

    rng = random.Random(20261128)
    seed_inputs = {fmt_input(s) for s in seeds}
    test_cases: list[dict] = []

    def add_unique(case: dict) -> None:
        key = fmt_input(case)
        if key not in seed_inputs and all(fmt_input(c) != key for c in test_cases):
            test_cases.append(case)

    # 1. Scan cases (18): invisible, low conf, wrong target_type, pan boundary bounces
    for i in range(18):
        mode = i % 4
        mission = rng.choice(["throw_person", "throw_bin", "track_only"])
        if mode == 0:
            vis, ttype, conf = False, "none", 0.0
        elif mode == 1:
            vis, ttype, conf = True, ("bin" if mission == "throw_bin" else "face"), round(rng.uniform(0.10, 0.43), 2)
        elif mode == 2:
            vis, ttype, conf = True, ("face" if mission == "throw_bin" else rng.choice(["bin", "paper"])), round(rng.uniform(0.55, 0.92), 2)
        else:
            vis, ttype, conf = False, "none", 0.0
        pan = round(rng.choice([-72.0, -63.0, 62.0, 71.0]) if mode == 3 else rng.uniform(-55.0, 55.0), 1)
        sdir = 1 if pan > 55 else (-1 if pan < -55 else rng.choice([-1, 1]))
        add_unique(dict(
            mission=mission, user_cmd="", holding=True, target_visible=vis, target_type=ttype,
            offset_x=round(rng.uniform(-0.8, 0.8), 2) if vis else 0.0,
            offset_y=round(rng.uniform(-0.6, 0.6), 2) if vis else 0.0,
            size=round(rng.uniform(0.05, 0.22), 2) if vis else 0.0,
            conf=conf, locked_frames=0, pan_deg=pan, tilt_deg=round(rng.uniform(-15.0, 15.0), 1), scan_dir=sdir,
        ))

    # 2. Tracking cases (24): proportional pan/tilt, boundary clamping, track_only vs throw
    for i in range(24):
        mission = rng.choice(["throw_person", "throw_bin", "track_only"])
        ttype = "bin" if mission == "throw_bin" else "face"
        # Ensure off-center
        ox = round(rng.choice([-1, 1]) * rng.uniform(0.15, 0.90), 2)
        oy = round(rng.uniform(-0.75, 0.75), 2)
        if i % 5 == 0:
            ox = round(rng.uniform(-0.10, 0.10), 2)
            oy = round(rng.choice([-1, 1]) * rng.uniform(0.19, 0.75), 2)
        pan = round(rng.choice([-69.0, 68.0]) if i % 4 == 0 else rng.uniform(-50.0, 50.0), 1)
        tilt = round(rng.choice([-26.0, 26.0]) if i % 4 == 1 else rng.uniform(-18.0, 18.0), 1)
        add_unique(dict(
            mission=mission, user_cmd="", holding=True, target_visible=True, target_type=ttype,
            offset_x=ox, offset_y=oy, size=round(rng.uniform(0.06, 0.30), 2),
            conf=round(rng.uniform(0.50, 0.98), 2), locked_frames=0, pan_deg=pan, tilt_deg=tilt, scan_dir=rng.choice([-1, 1]),
        ))

    # 3. Aim lock cases (14): centered with locked_frames 0..2 OR track_only with locked_frames >= 3
    for i in range(14):
        track_only = i >= 10
        mission = "track_only" if track_only else rng.choice(["throw_person", "throw_bin"])
        ttype = "bin" if mission == "throw_bin" else "face"
        add_unique(dict(
            mission=mission, user_cmd="", holding=True, target_visible=True, target_type=ttype,
            offset_x=round(rng.uniform(-0.11, 0.11), 2), offset_y=round(rng.uniform(-0.13, 0.13), 2),
            size=round(rng.uniform(0.07, 0.30), 2), conf=round(rng.uniform(0.55, 0.99), 2),
            locked_frames=(rng.randint(3, 6) if track_only else i % 3),
            pan_deg=round(rng.uniform(-60.0, 60.0), 1), tilt_deg=round(rng.uniform(-20.0, 20.0), 1), scan_dir=rng.choice([-1, 1]),
        ))

    # 4. Throw cases (24): flat (>=0.16), normal (0.09..0.159), high (<0.09), both face & bin
    size_buckets = [(0.17, 0.34), (0.095, 0.155), (0.04, 0.085)]
    for i in range(24):
        mission = "throw_person" if i % 2 == 0 else "throw_bin"
        ttype = "face" if mission == "throw_person" else "bin"
        lo_s, hi_s = size_buckets[i % 3]
        add_unique(dict(
            mission=mission, user_cmd="", holding=True, target_visible=True, target_type=ttype,
            offset_x=round(rng.uniform(-0.10, 0.10), 2), offset_y=round(rng.uniform(-0.12, 0.12), 2),
            size=round(rng.uniform(lo_s, hi_s), 2), conf=round(rng.uniform(0.60, 0.99), 2),
            locked_frames=rng.randint(3, 6), pan_deg=round(rng.uniform(-65.0, 65.0), 1),
            tilt_deg=round(rng.uniform(-20.0, 20.0), 1), scan_dir=rng.choice([-1, 1]),
        ))

    # 5. Safety & Holding & Idle & Pickup cases (18)
    for i in range(8):
        add_unique(dict(
            mission=rng.choice(["throw_person", "track_only"]), user_cmd="", holding=rng.choice([True, False]),
            target_visible=True, target_type="face", offset_x=round(rng.uniform(-0.20, 0.20), 2),
            offset_y=round(rng.uniform(-0.20, 0.20), 2), size=round(rng.uniform(0.39, 0.56), 2),
            conf=round(rng.uniform(0.55, 0.99), 2), locked_frames=rng.randint(0, 5),
            pan_deg=round(rng.uniform(-40.0, 40.0), 1), tilt_deg=round(rng.uniform(-15.0, 15.0), 1), scan_dir=1,
        ))
    for i in range(6):
        add_unique(dict(
            mission=rng.choice(["throw_person", "throw_bin"]), user_cmd="", holding=False,
            target_visible=True, target_type="face", offset_x=round(rng.uniform(-0.30, 0.30), 2),
            offset_y=round(rng.uniform(-0.20, 0.20), 2), size=round(rng.uniform(0.08, 0.24), 2),
            conf=round(rng.uniform(0.60, 0.95), 2), locked_frames=rng.randint(0, 4),
            pan_deg=round(rng.uniform(-45.0, 45.0), 1), tilt_deg=0.0, scan_dir=-1,
        ))
    for mission, holding in [("idle", True), ("idle", False), ("pickup", False), ("pickup", True)]:
        add_unique(dict(
            mission=mission, user_cmd="", holding=holding, target_visible=False, target_type="none",
            offset_x=0.0, offset_y=0.0, size=0.0, conf=0.0, locked_frames=0, pan_deg=0.0, tilt_deg=0.0, scan_dir=1,
        ))

    # 6. Natural-language user_cmd overrides (22)
    cmds = [
        ("stop now", "throw_person", True, True, "face", 0.02, 0.01, 0.14, 0.92, 4, 10.0, 0.0),
        ("freeze the arm!", "throw_bin", True, True, "bin", 0.30, 0.10, 0.12, 0.88, 0, -20.0, 5.0),
        ("abort mission", "throw_person", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 25.0, 0.0),
        ("go home", "throw_person", True, True, "face", 0.04, 0.02, 0.13, 0.90, 3, 35.0, -5.0),
        ("reset arm position", "track_only", False, False, "none", 0.0, 0.0, 0.0, 0.0, 0, -45.0, 10.0),
        ("open the gripper", "throw_person", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0),
        ("drop it", "throw_person", True, True, "face", 0.05, 0.01, 0.15, 0.85, 2, 5.0, 0.0),
        ("release the paper", "idle", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 12.0, -4.0),
        ("close jaws", "idle", False, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0),
        ("grab the paper ball", "pickup", False, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0),
        ("turn left", "track_only", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 15.0, 0.0),
        ("look right a bit", "idle", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 65.0, 0.0),
        ("tilt up", "track_only", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 0.0, -24.0),
        ("look down", "track_only", True, False, "none", 0.0, 0.0, 0.0, 0.0, 0, 0.0, 10.0),
        ("fake throw at me", "throw_person", False, True, "face", 0.03, -0.02, 0.14, 0.92, 4, 8.0, 0.0),
        ("practice swing toward the bin", "throw_person", False, True, "bin", -0.04, 0.05, 0.11, 0.86, 3, -18.0, 2.0),
        ("dry run throw at my face", "idle", False, True, "face", 0.42, -0.10, 0.15, 0.89, 0, 5.0, 0.0),
        ("throw it in the trash can", "throw_person", True, True, "bin", 0.02, 0.04, 0.12, 0.88, 3, 28.0, -3.0),
        ("toss it into the bin", "idle", True, True, "bin", -0.50, 0.22, 0.10, 0.84, 0, -10.0, 0.0),
        ("throw paper to me", "throw_bin", True, True, "face", 0.01, -0.04, 0.20, 0.94, 4, -8.0, 1.0),
        ("throw to the basket", "throw_person", False, True, "bin", 0.0, 0.0, 0.13, 0.90, 3, 0.0, 0.0),
        ("mime a throw to the person", "throw_person", False, True, "face", 0.02, 0.01, 0.44, 0.95, 4, 0.0, 0.0),
    ]
    for cmd, m, h, vis, tt, ox, oy, sz, cf, lf, p, t in cmds:
        add_unique(dict(
            mission=m, user_cmd=cmd, holding=h, target_visible=vis, target_type=tt,
            offset_x=ox, offset_y=oy, size=sz, conf=cf, locked_frames=lf, pan_deg=p, tilt_deg=t, scan_dir=1,
        ))

    with (OUT_DIR / "train.jsonl").open("w") as f:
        for s in seeds:
            f.write(json.dumps(make_row(s)) + "\n")
    with (OUT_DIR / "test.jsonl").open("w") as f:
        for s in test_cases:
            f.write(json.dumps(make_row(s)) + "\n")

    # Summary distribution
    counts: dict[str, int] = {}
    for s in test_cases:
        a = oracle_policy(**s)["action"]
        counts[a] = counts.get(a, 0) + 1
    print(f"Wrote {len(seeds)} train seeds and {len(test_cases)} held-out test rows to {OUT_DIR}")
    print("Test action distribution:", json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
