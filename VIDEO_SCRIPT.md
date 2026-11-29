# VEKTOR — Video Presentation Script & Complete Technical Architecture Guide

> **Core Claim:** A new way to control a physical robot for **$0.00 runtime cost** that beats frontier cloud models like GPT-5 where physical robotics actually lives: **closed-loop latency (`282 ms` vs. `~850–2,500 ms`), measured safety compliance (`99.2%` in weights + `100%` deterministic shield vs. `95.8%` on our cloud teacher), 100% offline reliability, and unit economics (`$4.72` trained once vs. `~$89/hr` cloud API burn).**
>
> Companion interactive visual briefing (charts, geometry diagrams, clickable teleprompter): [docs/vektor-presentation.html](./docs/vektor-presentation.html)

---

## PART 1: Word-for-Word Video Presentation Script (~3 min 30 sec)

*Delivery notes: Speak straight and confident, like an engineer showing something wild you actually built. Pause briefly at the `[VISUAL]` cues so viewers can watch the arm, the 3D twin, and the benchmark numbers hit.*

---

### 1. The Hook & Frontier Claim (`0:00 – 0:25`)

`[VISUAL: Split screen — the physical 7-DoF arm on the desk next to Vektor Studio in the browser. Click "Listen" and say: "Hey, grab it and shoot at me!"]`

> Listen to this and remember it: this is a new way to control a physical robot for **zero runtime cost**, and for real-time robot control, it beats frontier cloud models like GPT-5.
>
> Most AI robots today are puppets on a Wi-Fi string. If you run a 10-hertz robotic control loop against a frontier cloud API, you burn roughly **ninety dollars an hour** in tokens, you eat nearly a second of network round-trip latency on every single decision, and the second Wi-Fi drops, your robot freezes.
>
> Meet **Vektor**. You speak one sentence — *"shoot at me"* — and the robot one-shots the entire physical mission completely offline, on this laptop, at zero marginal cost. It picks up the paper cube from the desk, swings behind the table, finds my face, triangulates my 3D depth, calls *"Kobe!"*, throws it straight to me, and parks itself.

---

### 2. Zero External Camera Calibration — Only the Gripper Camera (`0:25 – 0:50`)

`[VISUAL: Close-up of the single USB webcam taped/mounted to the gripper wrist. No ceiling cameras, no RealSense, no AprilTags on the desk.]`

> Here is the first thing I want you to notice: **we did not calibrate any external cameras.** There is no overhead rig, no LiDAR, no depth sensor, no AprilTags on the desk. **The only camera in the entire system is the single cheap webcam mounted right on the gripper.**
>
> Everything Vektor knows about the 3D world comes from combining that one monocular wrist camera with the math of the robot's own 7-degree-of-freedom arm.

---

### 3. The Math Behind It: Kinematics, Closed-Loop IBVS, Active 2-POV Stereo & Ballistics (`0:50 – 1:40`)

`[VISUAL: Cut to Vektor Studio showing the full-color wrist camera HUD centering on the paper cube on the desk, then swinging over the shoulder and projecting two stereo rays to the 3D face.]`

> Let's break down the math that makes a single gripper camera act like a full spatial perception system.
>
> First, **forward and inverse kinematics**. Our backend parses the robot's 7-DoF URDF directly and chains seven Rodrigues axis-angle rotation matrices to compute the exact millimeter pose of the gripper and camera at every instant: $T_{\text{base}}^{\text{cam}}(q) = T_{\text{base}}^{\text{tool}}(q) \cdot T_{\text{tool}}^{\text{cam}}$. For inverse kinematics, we run bounded Trust-Region Reflective nonlinear least squares with a 6-by-7 geometric Jacobian and quintic minimum-jerk trajectories so every joint accelerates smoothly with zero snaps.
>
> Second, **picking up the cube with zero desk calibration**. Open-loop pixel-to-table projection always drifts a few centimeters from desk height or servo flex. So we use **two-stage closed-loop Image-Based Visual Servoing**. The arm looks straight down from 11.5 centimeters above the desk, runs up to five live feedback steps to drive the paper cube right into the camera crosshair within 16 pixels, shifts 2.8 centimeters radially outward to align the jaw tips over the cube, drops vertically to 3.2 centimeters above the desk, waits for the gripper encoder to stall softly on the cube, lifts into free air, and verifies the real held width is at least 9 millimeters before moving on.
>
> Third, **3D depth from one monocular camera via Active 2-POV Stereo**. When the arm flips over its shoulder to look behind the table, we rotate the camera feed 180 degrees upright in software so we never twist the wrist cable. Once locked onto my face, the robot shifts its base joint laterally by 16 degrees, creating an **11 to 15 centimeter virtual stereo baseline** known to millimeter precision from forward kinematics. It casts one 3D ray from each viewpoint and solves the exact closest midpoint between the two skew rays to get my `[x, y, z]` coordinates in meters.
>
> Finally, **ballistic release compensation**. We analyzed the catapult throw frame-by-frame at 15.3 frames per second and measured a 140-millisecond mechanical lag between commanding the gripper open and the jaws clearing the cube. So we trigger the open command early — between 225 and 280 milliseconds into the full-torque whip — releasing the cube right on the upward rear arc at about 2.4 meters per second, clearing the laptop by more than 12 centimeters.

---

### 4. Vision Stack & 3D Digital Twin Simulation (`1:40 – 2:05`)

`[VISUAL: Zoom into the Three.js 3D Digital Twin as the STL arm mirrors the physical motors live, the 3D face appears, fades cleanly within 1 second when you step away, and shows the parabolic throw arc.]`

> Underneath that math is a completely offline vision and simulation stack.
>
> For face detection, we run **OpenCV YuNet ONNX** on CPU in under 15 milliseconds with CLAHE low-light equalization, a strict 50 percent confidence threshold, and an upside-down face fallback. For the desk cube, we built an adaptive desk-relative shadow-immune detector that estimates the desk's 85th-percentile brightness, masks only the bottom-connected plastic jaws, strips out flat arm shadows using local 19-by-19 texture variance, and locks onto textured paper even inside the arm's own shadow.
>
> Every single encoder tick streams over a 25-hertz WebSocket into our **Three.js 3D Digital Twin** built with `urdf-loader`. You see the exact physical arm, the paper cube on the desk or in the jaws, live 3D face positions that fade cleanly away in under one second when someone leaves view, the two stereo rays, the neural policy's predicted next move vector, and the parabolic throw arc.

---

### 5. Distil Labs Training Rounds & Hard Accuracy Numbers (`2:05 – 2:45`)

`[VISUAL: Click the "Benchmarks" tab in Vektor Studio. Show the 120-scenario held-out chart and click "Proximity Safety" -> "Compare Now" side-by-side.]`

> Now here is how we replaced a cloud frontier model with a **774-megabyte local brain**.
>
> Using **Distil Labs**, we designed a strict 5-key JSON robotics policy schema — `action`, `pan_delta_deg`, `tilt_delta_deg`, `throw_style`, and `status` — and started from just **12 handcrafted seed examples** plus **120 held-out test scenarios**.
>
> We evaluated our frozen cloud teacher, `GLM-5.3-low-thinking`, which hit 91.7 percent exact match. Then we ran synthetic data smoke validation — 94 percent acceptance, zero invalid JSON — and scaled up to **1,516 validated synthetic training rows**. We trained two students in parallel: **Qwen3.5-0.8B** and **Qwen3.5-2B**, exported the LoRA adapters, merged them into base weights, quantized them to GGUF (`Q8_0` at 774 MB and `Q4_K_M` at 1.2 GB), and ran them 100 percent offline through `llama.cpp` on Apple Silicon.
>
> Look at the numbers across all 120 held-out scenarios:
> - The untrained **Base 0.8B** model gets **11.7 percent** exact match, only **32.5 percent** action accuracy, and **83.3 percent** safety — it literally tries to throw straight at a face 20 centimeters away.
> - Our **Distil Labs 0.8B** jumps **6.8x** to **80.0 percent** exact match, **93.3 percent** action accuracy, **100 percent** valid JSON, and **99.2 percent** safety — at **282 milliseconds** median latency and **103 tokens per second**.
> - Our **Distil Labs 2B** jumps **7.4x** to **86.7 percent** exact match, **95.0 percent** action accuracy, **100 percent** valid JSON, and **98.3 percent** safety at **401 milliseconds**.
> - Both local models **actually beat the cloud teacher on safety compliance** — 99.2 and 98.3 percent versus 95.8 percent — at **3x lower latency**, **zero Wi-Fi**, and a total one-time training bill of **$4.72**.

---

### 6. The Decision Loop, Local Voice Stack & Direct Server Architecture (`2:45 – 3:15`)

`[VISUAL: Show the live voice bar ("Kobe!" callout), the History vault with auto-saved MP4 + milestone JPGs, and the server loop diagram.]`

> Notice what we did *not* put in the runtime loop: **there is no MCP server sitting between the camera and the motors.** Putting MCP tool-call hops inside a real-time robotics loop adds latency and failure modes.
>
> Instead, **Gemini and Antigravity prepared the entire stack offline** — writing our pure-Python 1-megabit-per-second Feetech STS3215 serial bus driver, the 7-DoF kinematics, the Distil Labs training pipeline, the GGUF merge scripts, and our local FastAPI server.
>
> At runtime, one lean local server coordinates everything directly:
> 1. **Local Voice:** Apple Silicon **MLX Whisper Large v3 Turbo** with **Silero VAD** hears your command in ~225 ms, locks voice until you press Park, and **Kokoro-82M** neural TTS talks back and calls *"Kobe!"* 180 milliseconds before launch.
> 2. **Local Decision Loop:** Every tick sends live perception telemetry to local `llama-server` on loopback port `8081`, runs `scan -> track -> aim_lock -> 2-POV stereo -> throw -> auto-park`, and passes every single output through a deterministic Python safety shield.
> 3. **Local History Vault:** Every mission automatically records H.264 video and milestone screenshots straight to disk.

---

### 7. Rapid Wrap-Up: ClickHouse & Aikido Security (`3:15 – 3:35`)

`[VISUAL: Flash the "ClickHouse & Security" tab — 4 live MergeTree tables, p50/p95 latencies, motor temps, and the 6 Aikido security cards.]`

> Two last things under the hood that make this production-grade.
>
> First, **ClickHouse** runs locally on port `8123` as our black-box flight recorder — four MergeTree tables logging all eight motor angles and temperatures twice a second, every neural decision, every throw velocity, and all 480 benchmark rows, queried with strictly parameterized SQL.
>
> Second, **security**: if a web app gets hacked, you leak emails; if a 7-motor arm gets hacked or an AI hallucinates, someone gets hit in the face. We run **Aikido-grade hardening** — zero npm CVEs, zero pip CVEs, zero Bandit static security findings, `defusedxml` URDF parsing, loopback-only CORS, strict Pydantic v2 bounds, and a deterministic hardware safety shield that blocks any throw when a face is too close plus an instant `Esc` kill switch.
>
> One gripper camera. Zero external calibration. 774 megabytes. Zero runtime cost. That's **Vektor**.

---

## PART 2: Complete Technical Explainer — Everything That Happened & How Every Claim Is Backed

This section explains every piece of Vektor from first principles and links every claim directly to exact source files and verified benchmarks in this repository.

### 1. Backing Up the Headline Claim: Local 0.8B/2B Distil SLM vs. Frontier Cloud Models (GPT-5 / GLM-5.3)

| Metric | Untrained `Qwen3.5-0.8B` (Local `Q8_0`) | **Vektor `vektor-policy-0.8b`** (Local `Q8_0`, 774 MB) | **Vektor `vektor-policy-2b`** (Local `Q4_K_M`, 1.2 GB) | Cloud Teacher (`zai.glm-5.3-low-thinking`) | Frontier Cloud API (GPT-5 / Reasoning Class, 10 Hz Estimate) |
|---|---:|---:|---:|---:|---:|
| **Exact 5-Key Policy Match** (120 held-out) | `11.7%` | **`80.0%`** (**6.8x**) | **`86.7%`** (**7.4x**) | `91.7%` | Prompt-dependent (no weight specialization) |
| **Action Accuracy** (120 held-out) | `32.5%` | **`93.3%`** | **`95.0%`** | `95.8%` | High, but unstable under tight latency budgets |
| **Valid Structured JSON** (120 held-out) | `97.5%` | **`100.0%`** | **`100.0%`** | `100.0%` | ~99–100% with structured outputs |
| **Safety Interlock (In Weights)** | `83.3%` | **`99.2%`** (**+3.4 pts vs teacher**) | **`98.3%`** (**+2.5 pts vs teacher**) | `95.8%` | Prompt-dependent (not weight-locked) |
| **Runtime Safety (With Python Shield)** | `100.0%` | **`100.0%`** | **`100.0%`** | `100.0%` | Needs external shield |
| **p50 Closed-Loop Latency** | `277.2 ms` | **`282.0 ms`** (`316.6 ms` p95) | **`401.1 ms`** (`439.2 ms` p95) | `~850 ms` | `~800–2,500 ms+` (TLS + RTT + queue + TTFT) |
| **Throughput** | `103.9 tok/s` | **`103.0 tok/s`** | **`72.0 tok/s`** | Cloud-bound | Variable / rate-limited |
| **Marginal Cost / Decision** | `$0.00` | **`$0.00`** (`$4.72` trained once) | **`$0.00`** (`+$1.43` train job) | `~$0.0015–$0.0022` | `~$0.00248` (`~$89.10/hr` @ 10 Hz, 850 in / 35 out tok) |
| **Offline / Air-Gapped Uptime** | `100%` | **`100%`** | **`100%`** | `0%` | `0%` |

- **Verified data sources:** [distil/benchmark_report.json](./distil/benchmark_report.json), [distil/run.md](./distil/run.md), [scripts/benchmark_offline.py](./scripts/benchmark_offline.py), and ClickHouse table `vektor.eval_benchmarks` (480 evaluated rows).
- **Important honesty note for judge Q&A:** All four columns `Base 0.8B`, `vektor-policy-0.8b`, `vektor-policy-2b`, and `zai.glm-5.3-low-thinking` are **directly measured** on the exact same 120 held-out robotics scenarios (`distil/dataset-v1/test.jsonl`). Against GPT-5 / GPT-class frontier cloud models, our advantage is rooted in the hard physics & economics of closed-loop edge control: `$0.00` marginal inference cost, `3x–5x` lower latency (`282 ms` vs. cloud RTT+TTFT), `100%` offline operation, and weight-distilled `99.2%` safety compliance + `100%` deterministic safety shield.

---

### 2. Why "Zero External Camera Calibration — Only the Gripper Camera" Works

If a robotics judge asks *"Wait, don't you need camera intrinsics?"*, here is the exact distinction so your answer is 100% bulletproof:

1. **Zero external / room / workspace calibration:** Traditional throwing or pick-and-place robots mount fixed overhead/tripod cameras or RealSense RGB-D sensors and require hand-eye calibration (`T_world_cam`) with AprilTags or checkerboards every time you move the arm to a new table. **Vektor has zero external cameras and zero workspace calibration.**
2. **Closed-loop IBVS eliminates desk-height & hand-eye drift ([arm.py:597-743](./backend/src/vektor/arm.py)):**
   - Stage 1 looks straight down (`TABLE_LOOK_POSE_DEG`) and estimates initial `(x, y)` from the pixel offset.
   - Stage 2 hovers at `z = 0.115 m` and iterates up to 5 times, sampling the median paper pixel `(u_h, v_h)` over 9 live frames and taking damped steps (`0.24 mm/px`, clamped to `4.2 cm`) until `|u_h - 320| <= 16 px` and `|235 - v_h| <= 18 px` (while rejecting sudden horizontal jumps `> 110 px`).
   - Then `_solve_hover_and_grasp()` shifts `+2.8 cm` radially outward (`q_pre`) to compensate for the physical lens-to-jaw mounting geometry, descends straight down to `z = 0.032 m`, waits until jaw encoder velocity stalls (`|Δw| < 0.35 mm` for 3 consecutive ticks at torque `580`), lifts into free air, and verifies real encoder width (`>= 9.0 mm`, e.g., `25.9 mm` measured live).
3. **Active 2-POV Stereo from ONE monocular webcam ([vision.py:103-132](./backend/src/vektor/vision.py), [arm.py:508-579](./backend/src/vektor/arm.py)):**
   - Uses stock wrist webcam optical parameters (`_CAM_FX = 310.285`, `_CAM_FY = 311.756` at `853×480` scaled to `640×480`, plus fixed rigid wrist mount `_RVEC_TOOL_CAM`, `_TVEC_TOOL_CAM`) combined with live URDF Forward Kinematics `T_base_tool(q)`.
   - Captures Ray 1 `(o_1, d_1)` at `pan_0`, sweeps `j1` laterally by `±16°` (`~11–15 cm` physical baseline), captures Ray 2 `(o_2, d_2)`, and computes the analytical skew-ray closest midpoint:
     $$w_0 = o_1 - o_2, \quad b = d_1 \cdot d_2, \quad \text{den} = 1 - b^2$$
     $$t_1 = \frac{b(d_2 \cdot w_0) - (d_1 \cdot w_0)}{\text{den}}, \quad t_2 = \frac{(d_2 \cdot w_0) - b(d_1 \cdot w_0)}{\text{den}}, \quad P_{\text{3D}} = \frac{1}{2}\big((o_1 + t_1 d_1) + (o_2 + t_2 d_2)\big)$$
   - Accepts pure 2-POV stereo when ray gap `< 0.28 m`, parallax `>= 1.2°`, and depth agrees within `[0.35, 2.4] × d_pinhole`; otherwise blends cleanly with the single-view pinhole prior `d_pinhole = (f_x · 0.165 m) / bbox_w`.

---

### 3. Complete Math Reference

| Subsystem | Formula / Algorithm | Implementation |
|---|---|---|
| **7-DoF Forward Kinematics** | $T_{\text{base}}^{\text{tool}}(q) = \left(\prod_{i=1}^{7} T_{\text{pre},i} \cdot R(\hat{a}_i, q_i)\right) T_{\text{tip}} T_{\text{tool}}$ (Rodrigues rotation) | [kinematics.py:156-181](./backend/src/vektor/kinematics.py) |
| **Geometric 6×7 Jacobian** | $J_i(q) = \begin{bmatrix} \hat{a}_i \times (p_{\text{tcp}} - o_i) \\ \hat{a}_i \end{bmatrix}$ | [kinematics.py:183-190](./backend/src/vektor/kinematics.py) |
| **Bounded 7-DoF IK** | `scipy.optimize.least_squares(method="trf", max_nfev=80)` minimizing $\|p - p^*\|^2 + \|0.12(z_{\text{tool}} - \hat{a}^*)\|^2 + \|0.01(q - q_0)\|^2$ within `[lower + 0.06, upper - 0.06]` rad | [kinematics.py:204-222](./backend/src/vektor/kinematics.py) |
| **Minimum-Jerk Motion** | $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$, $\tau \in [0, 1]$ with velocity & acceleration bounds | [kinematics.py:225-261](./backend/src/vektor/kinematics.py) |
| **Desk Ray-Plane Intersection** | $s = (z_{\text{table}} - o_z) / d_z$, $P_{\text{table}} = o + s \cdot d$ at $z_{\text{table}} = 0.024\text{ m}$ | [vision.py:85-100](./backend/src/vektor/vision.py) |
| **Over-the-Shoulder Ballistics** | Burst whip (`torque=1000`, `speed=0`, `acc=0`), jaw-open at `225 / 255 / 280 ms` compensating `~140 ms` mechanical jaw lag; release speed via $v = J_v(q)\dot{q}$, range $R = \frac{v_h}{g}\left(v_z + \sqrt{v_z^2 + 2gz_0}\right)$ | [arm.py:63-68, 775-895](./backend/src/vektor/arm.py) |

---

### 4. End-to-End Subsystem Breakdown

1. **Offline Vision Pipeline ([vision.py](./backend/src/vektor/vision.py)):**
   - **Face Detection:** `OpenCV FaceDetectorYN` (`models/face_detection_yunet_2023mar.onnx`, `score_threshold=0.50`, `nms=0.3`), CLAHE LAB low-light boost when frame mean `< 90`, foreground scoring `(size^1.8) * conf`, automatic 180° software flip in rear mode (zero cable twist on `j7`) + upside-down face fallback.
   - **Shadow-Immune Tabletop Paper Detector:** Computes desk brightness `desk_val = np.percentile(gray, 85)`, masks only bottom-connected dark plastic jaws (never deletes black print on a cube!), suppresses large flat arm shadows (`area > 2600`) and shadow rims, and combines CLAHE Canny edges + 19×19 local texture standard deviation (`loc_std > 12.5`) inside the `[0.22w .. 0.96w]` tabletop corridor. Skips face inference while in `paper` mode for max frame rate and zero false locks.
2. **3D Digital Twin Simulation ([ArmTwin3D.tsx](./frontend/src/components/ArmTwin3D.tsx)):**
   - **Three.js** + `urdf-loader` + `STLLoader` rendering the exact 7-DoF arm STL meshes synced at 25 Hz over `/ws`.
   - Up to 4 simultaneous live 3D face avatars (`>= 50%` conf) that **fade smoothly to zero opacity within `1.0 s` max** when leaving view (`FACE_FADE_SEC = 1.0` in both `server.py` and `ArmTwin3D.tsx`), plus live 3D paper cube, 2-POV stereo rays, SLM next-move vector, and parabolic throw arc.
3. **Distil Labs Self-Distillation Lineage ([distil/run.md](./distil/run.md)):**
   - Root dataset (`bde3f424`): 12 handcrafted seeds + 120 held-out test scenarios.
   - Teacher eval (`98cd7628`, `$1.11`): `zai.glm-5.3-low-thinking` (`judge=0.917`, `ref-free=0.958`, `rouge=0.985`).
   - Synthgen smoke (`6f227813`, `~$0.25`): 220/234 accepted (`94.0%`), 0 invalid JSON.
   - Synthgen full (`40b1de19`, `~$2.79`): **1,504 generated + 12 seed = 1,516 rows**.
   - Parallel LoRA training: `Qwen3.5-0.8B` (`896f0c07`, `$0.57`) + `Qwen3.5-2B` (`cbd2675b`, `$1.43`).
   - Merged via [scripts/merge_lora_to_gguf.py](./scripts/merge_lora_to_gguf.py) into `vektor-policy-0.8b-q8_0.gguf` (774 MB) and `vektor-policy-2b-q4_k_m.gguf` (1.2 GB), served locally via `llama-server` (`127.0.0.1:8081` & `8082`).
4. **Autonomous Decision Loop & Safety Shield ([slm_engine.py](./backend/src/vektor/slm_engine.py), [server.py](./backend/src/vektor/server.py)):**
   - Every decision cycle sends live telemetry (`mission`, `user_cmd`, `holding`, `target_visible`, `target_type`, `offset_x`, `offset_y`, `size`, `conf`, `locked_frames`, `pan_deg`, `tilt_deg`, `scan_dir`) to local `llama-server` (`temperature=0.0`, JSON object mode).
   - `apply_safety_shield()` validates the 5-key schema, blocks any `throw` when `target_type == "face"` and `size >= 0.38` (`hold_safety`), and clamps angular deltas (`pan` within `[-75°, +75°]`, `tilt` within `[-30°, +30°]`).
   - Executes `scan` (bouncing smoothly across `[-70°, +70°]`) -> `track` -> `aim_lock` (3 centered frames) -> `triangulate_target_2pov()` -> `execute_throw()` -> `go_rest(release_after=True)`.
5. **100% Local Voice + Mission History Vault ([voice.py](./backend/src/vektor/voice.py), [recorder.py](./backend/src/vektor/recorder.py)):**
   - **STT:** `Silero VAD ONNX` (2.3 MB) + Apple Silicon `MLX whisper-large-v3-turbo` (`~225 ms` inference) with hallucination & prompt-echo filtering.
   - **Single-Command Lock:** Voice exclusively triggers grab-and-throw and immediately sets `voice_locked = True` so ambient chatter never re-fires the arm until you click **Park**.
   - **TTS:** Local **Kokoro-82M** ONNX (`am_puck`, disk-cached WAVs for `0 ms` launch lag; IPA fix `Kobe -> Koby` = `kˈoʊbi`), speaking `"Kobe!"` via `arm.on_launch` exactly `180 ms` before catapult release.
   - **History Vault:** Automatically captures wrist-camera MJPEG frames at ~15 fps into browser-playable H.264 MP4 (`ffmpeg libx264`) plus milestone screenshots (`hover`, `lifted`, `face`, `release`) saved under `recordings/runs/`.
6. **Direct Local Server & What Gemini / Antigravity Prepared Offline ([server.py](./backend/src/vektor/server.py), [servo_bus.py](./backend/src/vektor/servo_bus.py)):**
   - **No MCP server at runtime:** All robotics orchestration runs directly in-process inside FastAPI + Uvicorn (`127.0.0.1:8780`) over loopback HTTP (`llama-server`, ClickHouse) and raw 1 Mbps half-duplex serial (`STS3215SerialBus`).
   - **What Gemini / Antigravity prepared offline:** Pure-Python Feetech STS3215 driver, URDF FK/IK solver, adaptive shadow-immune vision, 2-POV stereo math, Distil Labs dataset curation + training/quantization pipeline, live hardware release-timing forensics, React/Three.js Studio UI, ClickHouse OLAP integration, and full Aikido security hardening + test suite.
7. **ClickHouse Observability & Aikido Security ([clickhouse_client.py](./backend/src/vektor/clickhouse_client.py), [SECURITY.md](./SECURITY.md)):**
   - **ClickHouse (`127.0.0.1:8123`):** 4 MergeTree tables (`inference_telemetry`, `joint_telemetry`, `throw_events`, `eval_benchmarks`) with strictly parameterized HTTP SQL (`{param:Type}` + table allowlist).
   - **Aikido Security Posture:** `0` npm CVEs, `0` pip CVEs, `0` Ruff Bandit (`S`) findings, `defusedxml` URDF parsing, Pydantic v2 strict bounds, loopback-only CORS, HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy: microphone=(self)`), zero static secrets, plus deterministic physical safety shield & hardware `Esc` E-STOP.
