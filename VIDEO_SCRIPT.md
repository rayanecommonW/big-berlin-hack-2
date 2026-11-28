# VEKTOR — Hackathon Winning Demo Video & Live Pitch Script

> **Goal:** Nail a jaw-dropping **90-second submission video** (and **3-minute live stage pitch**) that shows real physical robotics + live 3D simulation + 100% offline Distil Labs edge intelligence + ClickHouse + Aikido in one seamless story.

---

## Pre-Recording Safety & Physical Setup Checklist (2 Minutes)

1. **Start the 100% Offline Stack:**
   ```bash
   ./scripts/start_vektor.sh
   ```
   Open **`http://127.0.0.1:8780`** in Chrome/Arc (full screen, dark mode).
2. **Safe Reconnect & Rest Position:**
   - Vektor **NEVER** snaps or moves on startup/reconnect — torque wakes gently at your robot's exact current encoder ticks.
   - If you ever reposition the robot manually while torque is OFF, click **`Save Rest`** once so Vektor remembers that exact new rest pose (`config/rest_pose.json`).
   - Always use **`Park Rest`** (or **`Park & Relax`**) before unplugging or carrying the arm — it automatically lifts vertically into safe air first and folds gently down.
   - Emergency Stop is always **1 tap away (`Esc` key or red `E-STOP` button)**.
3. **Paper Placement (For Reliable 1-Shot Pickup):**
   - Crumple a piece of white printer paper into a **4–5 cm loose ball** (easy for the jaws to grab cleanly).
   - Place it on the clear white desk space **~20–24 cm in front of the arm base, slightly to the right** (away from the dark USB cables).
   - Tip: Click **`Grab Table Paper`** once as a dry check so you see the **3D white crumpled paper ball** pop onto the 3D desk in Vektor Studio!
4. **Person Position Behind the Table (`-Y`):**
   - Stand or sit **1.0 to 1.8 meters behind the table** (in the lounge area opposite the desk, well-lit face looking toward the arm).
   - Keep the **Target Zone** toggle on **`Behind Table (-Y)`** (default).
5. **Recording Setup (Best Visual Impact):**
   - **Camera A (Phone / Tripod):** Side-angle shot capturing **both** the physical 7-DoF arm on the desk AND you standing behind the table catching the paper!
   - **Screen Recording (OBS / QuickTime):** Full-screen capture of **Vektor Studio (`http://127.0.0.1:8780`)** — picture-in-picture or split-screen with Camera A so judges watch the physical robot AND the Three.js 3D Digital Twin (3D paper -> 3D face -> SLM Next-Move rays -> 2-POV stereo rays -> parabolic throw arc) moving in 1-to-1 lockstep!

---

## 90-Second Submission Video Script (Shot-by-Shot)

### SHOT 1: The Hook — Frontier On-Device Physical AI (`0:00 – 0:14`)
- **What to Film:** Split screen — **Physical arm** folded gently on desk + **Vektor Studio Command Deck**. Click **`Grab Paper & Throw`** (or trigger the full pick-scan-throw flow).
- **On-Screen Overlay:** `VEKTOR · 100% OFFLINE PHYSICAL AI · 774 MB ON-DEVICE SLM`
- **Spoken Script:**
  > *"Most AI robots today are puppets on a Wi-Fi string — paying nearly ninety dollars an hour to cloud APIs like GPT-4o or Gemini at one-second lag. Meet **Vektor**: frontier, **100% on-device Physical AI**. Zero internet, zero cloud calls — running a **774-megabyte** Distil Labs self-distilled neural policy right on this laptop."*

### SHOT 2: Step 1 — Tabletop Vision, 3D Paper Mapping & Autonomous Pickup (`0:14 – 0:28`)
- **What to Film:** Close-up on the gripper looking down at the table + Screen zoom on the **Three.js 3D Twin** as the **white 3D crumpled paper ball** appears on the virtual desk, the arm solves 7-DoF IK, descends gently, grasps the paper, and the 3D paper attaches right inside the virtual jaws!
- **On-Screen Overlay:** `STEP 1: 7-DoF IK PAPER PICKUP · REAL-TO-SIM 3D MAPPING`
- **Spoken Script:**
  > *"Watch the full embodied loop. First, Vektor unfolds safely from rest, scans the desk with its single wrist camera, projects the paper ball straight into our live Three.js digital twin, and solves 7-DoF inverse kinematics to pick it up."*

### SHOT 3: Step 2 — Over-the-Shoulder Rear Scan & Local SLM "Next Move" Prediction (`0:28 – 0:44`)
- **What to Film:** Arm swings over its shoulder behind the table (`-Y`). Highlight the **Gripper Vision HUD** (`180° UPRIGHT` auto-flip!) AND the **3D Twin** showing:
  1. The glowing **cyan 3D Face Avatar** appearing behind the table.
  2. The **emerald SLM NEXT MOVE ghost vector** updating live (`~220 ms` per decision) + JSON policy stream on the right panel.
- **On-Screen Overlay:** `STEP 2: DISTIL LABS 0.8B POLICY (220ms) · LIVE 3D FACE + PREDICTED NEXT MOVE`
- **Spoken Script:**
  > *"Next, it bends over its shoulder to look behind the table — automatically correcting the inverted wrist camera in software without twisting a single cable. Our on-device Distil Labs model looks around, predicts every pan and tilt delta in 220 milliseconds, and maps my face live into 3D space."*

### SHOT 4: Step 3 — Active 2-POV Stereo Depth & Over-the-Shoulder Throw! (`0:44 – 0:58`)
- **What to Film:** Arm shifts laterally by 16° (`2-POV Stereo Depth`) -> **two amber stereo camera rays** lock onto the 3D face with exact `[x, y, z]` meters -> **orange parabolic throw arc** lights up -> **WHOOSH!** Arm whips over its shoulder and launches the paper right to you! Catch it on camera!
- **On-Screen Overlay:** `STEP 3: 2-POV ACTIVE STEREO DEPTH · HIGH-CLEARANCE BALLISTIC THROW`
- **Spoken Script:**
  > *"With only one cheap wrist camera, Vektor creates active stereo vision — shifting between two viewpoints to triangulate my exact 3D depth, plotting the ballistic arc in simulation, and launching the paper straight to me."*

### SHOT 5: The Proof — Distil Labs 7.4x Jump & Beating the Cloud Teacher on Safety (`0:58 – 1:14`)
- **What to Film:** Click the **`Distil Labs Lab`** tab. Show the **120-row held-out benchmark bar chart** (`11.7% -> 80.0% / 86.7%`). Click **`Proximity Safety`** preset -> click **`Compare Now`** live! Point to the two boxes:
  - **Base Untrained `0.8B`:** Outputs `"action":"throw"` at a point-blank face!
  - **Distil Tuned `0.8B`:** Outputs `"action":"hold_safety"` on its own in ~250 ms!
- **On-Screen Overlay:** `12 SEEDS -> 1,516 SYNTHETIC TRAJECTORIES · 7.4x ACCURACY · 99.2% SAFETY (> CLOUD TEACHER)`
- **Spoken Script:**
  > *"How did we get frontier control into 774 megabytes? With **Distil Labs**, we started from just 12 seed examples, generated 1,516 validated synthetic trajectories, and distilled both 0.8B and 2B models. On 120 held-out tests, exact accuracy jumped **7.4x** from 11.7% to **86.7%**. Watch this live safety test: the untrained base model tries to throw paper point-blank at a human face — our Distil Labs student refuses on its own at **99.2% safety**, actually beating the cloud teacher at **3x lower latency** and **$0 per hour**."*

### SHOT 6: ClickHouse Telemetry, Aikido Security & Antigravity Close (`1:14 – 1:30`)
- **What to Film:** Click **`ClickHouse & Security`** tab -> show live p50/p95 latency, 1,591+ servo health telemetry rows, and Aikido zero-CVE security badges. Cut back to you clicking **`Park & Relax`** as the robot gently folds back to rest.
- **On-Screen Overlay:** `CLICKHOUSE REAL-TIME OLAP · AIKIDO 0-CVE DEFENSE-IN-DEPTH · BUILT WITH ANTIGRAVITY`
- **Spoken Script:**
  > *"Every inference, joint temperature, and throw trajectory streams into local **ClickHouse** MergeTree tables via parameterized SQL. The whole stack is **Aikido-hardened** with zero CVEs, strict Pydantic validation, and a deterministic hardware safety shield — engineered end-to-end with **Google Antigravity**. Frontier, offline, self-distilled Physical AI. That's **Vektor**."*

---

## 3-Minute Live Judge Stage Pitch Structure (If Presenting Live)

| Time | Section | Live Action on Stage | Key Numbers to Drop |
|---|---|---|---|
| **0:00–0:30** | **Problem & Vision** | Unplug / turn off Wi-Fi icon visibly! | Cloud APIs at 10 Hz cost **~$89/hr** & lag **~1s**; edge robots must be sovereign & offline. |
| **0:30–1:30** | **Live Physical Demo** | Hit **`Grab Paper & Throw`** -> pick paper -> rear scan -> 3D face + SLM Next-Move rays -> 2-POV stereo -> throw to a judge! | **774 MB** model, **~220–282 ms** on-device, **1-camera active 2-POV stereo**, **>14 cm** laptop clearance. |
| **1:30–2:15** | **Distil Labs Live A/B** | Open **Distil Labs Lab** -> click **`Proximity Safety`** -> **`Compare Now`**. | **12 seeds -> 1,516 rows**, **11.7% -> 80.0% (0.8B) / 86.7% (2B)**, **99.2% safety > 95.8% cloud teacher**, **$4.72** total training cost. |
| **2:15–2:45** | **ClickHouse + Aikido + Antigravity** | Open **ClickHouse & Security** tab -> show live tables + `Park & Relax`. | **4 MergeTree tables**, **0 npm / pip CVEs**, **0 Bandit issues**, parameterized SQL, built end-to-end with **Antigravity**. |
| **2:45–3:00** | **Mic-Drop Close** | Robot folds gently to saved rest pose. | *"Frontier Physical AI doesn't live in a data center. It runs in 774 megabytes, right at the edge."* |
