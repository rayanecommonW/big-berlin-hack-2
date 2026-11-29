# VEKTOR — Offline Edge-Distilled Autonomous 7-DoF Throwing Arm & Real-Time Physical World Model

**Built at Big Berlin Hack · Distil Labs · ClickHouse · Google Antigravity · Aikido Security**

> **Core Thesis:** Vektor is a **100% offline, zero-runtime-cost embodied robotics stack** running end-to-end on a single laptop. Using **only one uncalibrated-to-the-room monocular USB webcam mounted on the gripper** (zero external cameras, zero LiDAR, zero depth sensors, zero AprilTags), a **774 MB Distil Labs self-distilled small language model** (`Qwen3.5-0.8B` quantized to `Q8_0`), pure-Python **1 Mbps** servo drivers, **7-DoF URDF kinematics**, **closed-loop IBVS**, **active 2-POV stereo triangulation**, **local MLX Whisper + Silero VAD + Kokoro-82M voice**, **Three.js real-time 3D digital twin**, **ClickHouse** flight-recorder observability, and **Aikido** defense-in-depth hardening, Vektor executes complete **voice-to-pickup-to-aim-to-throw-to-park** missions in one shot — at **$0.00 marginal inference cost**, **`282 ms` median latency** (`3.0x` faster than cloud), and **`99.2%` weight-level safety compliance** (beating our cloud teacher's `95.8%`, backed by a `100%` deterministic safety shield).

---

## Table of Contents

1. [Live Hardware Captures (Wrist-Camera POV)](#1-live-hardware-captures-wrist-camera-pov)
2. [Hackathon Partner Integrations (Distil Labs · ClickHouse · Antigravity · Aikido)](#2-hackathon-partner-integrations)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
4. [Autonomous Decision Loop & Distil Labs Policy Engine](#4-autonomous-decision-loop--distil-labs-policy-engine)
5. [Distil Labs Training Lineage & 120-Scenario Offline Benchmarks](#5-distil-labs-training-lineage--120-scenario-offline-benchmarks)
6. [Robotics Mathematics, Spatial Vision & Ballistics (Deep Dive)](#6-robotics-mathematics-spatial-vision--ballistics-deep-dive)
7. [Direct Pure-Python 1 Mbps STS3215 Servo Protocol](#7-direct-pure-python-1-mbps-sts3215-servo-protocol)
8. [100% Local Offline Voice Stack & Mission History Vault](#8-100-local-offline-voice-stack--mission-history-vault)
9. [ClickHouse Real-Time Observability Schema](#9-clickhouse-real-time-observability-schema)
10. [Aikido Security Posture & Physical Safety Shield](#10-aikido-security-posture--physical-safety-shield)
11. [Step-by-Step Setup, Installation & Verification](#11-step-by-step-setup-installation--verification)
12. [Environment Variables & CLI Reference](#12-environment-variables--cli-reference)
13. [Complete HTTP, MJPEG & WebSocket API Reference](#13-complete-http-mjpeg--websocket-api-reference)
14. [Tech Stack, Frameworks & Libraries](#14-tech-stack-frameworks--libraries)
15. [Repository Structure & Key Architectural Decisions](#15-repository-structure--key-architectural-decisions)

---

## 1. Live Hardware Captures (Wrist-Camera POV)

All images below are unmodified wrist-camera HUD frames captured directly by Vektor's automatic mission recorder during live autonomous runs on physical 8-servo hardware (`run_20261128_232754_0294` and `run_20261128_220824_live`):

| 1. Shadow-Immune IBVS Hover Lock | 2. Jaw Clamping & Free-Air Lift |
| :---: | :---: |
| ![IBVS hover lock inside arm shadow](./docs/images/01_ibvs_shadow_hover.jpg) | ![Jaw grasp lift](./docs/images/02_jaw_grasp_lift.jpg) |
| Adaptive desk-relative detector locks `paper 0.95` dead-center **inside the arm's own dark shadow** at `z = 0.115 m` before shifting `+2.8 cm` radially for jaw alignment. | Jaws drop straight down to `z = 0.032 m`, stall softly on the cube at torque `580`, and lift into free air for encoder width verification (`>= 9.0 mm`). |

| 3. Rear 180° Software-Flipped YuNet Face Lock | 4. On-Device Distil 0.8B SLM Decision Banner |
| :---: | :---: |
| ![Rear 180-degree flipped YuNet face lock](./docs/images/03_rear_yunet_face_lock.jpg) | ![Local Distil 0.8B SLM decision banner](./docs/images/04_local_slm_decision_hud.jpg) |
| Arm swings behind the table (`-Y`) and flips the camera 180° upright in software (zero `j7` cable twist). YuNet locks `face 0.93` with 5 landmarks while cube (`w = 28.7 mm`) is held in upper jaws. | Local `vektor-policy-0.8b` running 100% offline on loopback `llama-server` outputs structured JSON in `237 ms` (`SCAN dPan=+18 dTilt=+0`, `GRIP 26.6 mm`). |

| 5. Active 2-POV Stereo Triangulation & Mid-Air Catapult Release |
| :---: |
| ![Active 2-POV stereo and mid-air throw release](./docs/images/05_stereo_midair_release.jpg) |
| After sweeping `j1` by `±16°` for 2-POV active stereo (`3D STEREO (stereo_2pov): [+0.34, -0.34, +0.25]m -> LAUNCHING!`), the arm whips over its shoulder at 100% burst torque and commands jaw-open early (`225–280 ms`), releasing the cube cleanly mid-air right after Kokoro-82M calls **"Kobe!"**. |

---

## 2. Hackathon Partner Integrations

| Partner | Role in Vektor | Grounded Implementation in Repo |
|---|---|---|
| **Distil Labs** | Core embodied decision brain — 12-shot synthetic data amplification (`1,516` rows) and parallel LoRA distillation of `Qwen3.5-0.8B` & `Qwen3.5-2B` into local `GGUF` weights | [distil/dataset-v1/config.yaml](./distil/dataset-v1/config.yaml), [distil/dataset-v1/job_description.json](./distil/dataset-v1/job_description.json), [distil/run.md](./distil/run.md), [distil/benchmark_report.json](./distil/benchmark_report.json), [scripts/build_distil_seed.py](./scripts/build_distil_seed.py), [scripts/merge_lora.py](./scripts/merge_lora.py), [scripts/benchmark_offline.py](./scripts/benchmark_offline.py), [backend/src/vektor/slm_engine.py](./backend/src/vektor/slm_engine.py), [frontend/src/components/BenchmarkLab.tsx](./frontend/src/components/BenchmarkLab.tsx) |
| **ClickHouse** | Local black-box flight recorder (`127.0.0.1:8123`, `clickhouse/clickhouse-server:24.8-alpine`) with **4 MergeTree tables** storing 2 Hz 8-servo health, every SLM decision, ballistic throw events, and all 480 held-out eval rows | [scripts/init_clickhouse.sql](./scripts/init_clickhouse.sql), [backend/src/vektor/clickhouse_client.py](./backend/src/vektor/clickhouse_client.py), [frontend/src/components/ClickHouseDeck.tsx](./frontend/src/components/ClickHouseDeck.tsx) |
| **Google Antigravity** | Agentic engineering co-pilot used offline to build and verify the entire vertical stack: pure-Python 1 Mbps STS3215 driver, URDF FK/IK solver, shadow-immune vision, 15.3 fps ballistic release timing forensics, Distil Labs training/quantization pipeline, FastAPI + React/Three.js UI, ClickHouse OLAP, and security/pytest suite | Entire codebase engineered & verified end-to-end offline so live runtime requires **zero MCP tool hops** and **zero cloud calls** |
| **Aikido Security** | Defense-in-depth supply-chain, static-analysis, API, SQL, and physical-AI safety hardening (**0 `npm audit` CVEs**, **0 `pip-audit` CVEs**, **0 Ruff Bandit `S` findings**) | [SECURITY.md](./SECURITY.md), `apply_safety_shield()` in [backend/src/vektor/slm_engine.py](./backend/src/vektor/slm_engine.py), parameterized ClickHouse SQL in [backend/src/vektor/clickhouse_client.py](./backend/src/vektor/clickhouse_client.py), `defusedxml` in [backend/src/vektor/kinematics.py](./backend/src/vektor/kinematics.py), Pydantic v2 strict models & headers in [backend/src/vektor/server.py](./backend/src/vektor/server.py) |

---

## 3. System Architecture & Data Flow

Vektor intentionally runs **zero external cloud calls** and **zero runtime MCP servers** in the control loop. All perception, 3D kinematics, local LLM policy inference, speech I/O, servo control, mission recording, and OLAP telemetry execute on a single machine over loopback HTTP and direct USB serial:

```mermaid
flowchart TB
    subgraph Sensors["Physical Edge I/O (USB / Audio)"]
        CAM["USB Gripper Webcam\n640x480 @ 15-20 fps\n(Only Camera — Zero External Cal)"]
        MIC["Local Microphone\n(Browser Energy VAD)"]
        SPK["Local Speakers\n(afplay WAV Playback)"]
        BUS["Feetech STS3215 Bus\n8 Servos · 1,000,000 baud\n/dev/cu.usbmodem*"]
    end

    subgraph Runtime["Vektor FastAPI + Uvicorn Runtime (127.0.0.1:8780)"]
        VIS["OfflineVisionEngine\nYuNet ONNX (<15 ms) + CLAHE\nAdaptive Shadow-Immune Paper\n180° Rear Flip + Pinhole Rays"]
        VOICE["LocalVoiceEngine\nSilero VAD ONNX (2.3 MB)\nMLX whisper-large-v3-turbo (~225 ms)\nKokoro-82M Neural TTS (am_puck)"]
        LOOP["Autonomous Policy Loop (10 Hz max)\nscan → track → aim_lock → 2-POV stereo → throw → rest"]
        SHIELD["Deterministic Safety Shield\nStrict 5-Key Schema\nClose-Face Block (size >= 0.38)\nPan [-75,+75] · Tilt [-30,+30]"]
        ARM["VektorArm + Kinematics7DoF\nURDF (defusedxml) · Rodrigues FK\nBounded TRF IK · Min-Jerk 50 Hz\n2-Stage IBVS · 2-POV Stereo · Ballistics"]
        REC["MissionRecorder\nAuto H.264 MP4 (ffmpeg libx264)\nMilestone JPGs (recordings/runs/)"]
    end

    subgraph LocalEngines["Local Loopback Services (Zero Internet)"]
        SLM1["llama-server :8081\nvektor-policy-0.8b-q8_0.gguf\n774 MB · 282 ms p50 · 103 tok/s"]
        SLM2["llama-server :8082\nqwen3.5-0.8b-base-q8_0.gguf\nLive A/B Baseline Compare"]
        CH["ClickHouse :8123\n4 MergeTree Tables\nParameterized HTTP SQL"]
    end

    subgraph Frontend["Vektor Studio UI (React 19 + TypeScript + Three.js)"]
        TWIN["ArmTwin3D (25 Hz /ws)\nLive URDF STL Twin + 3D Faces (<=1s fade)\n3D Cube + Stereo Rays + Ballistic Arc"]
        LAB["Benchmarks Lab\n120-Row Charts + Live A/B Tester"]
        HIST["History Vault\nInline MP4 Player + JPG Downloads"]
        OBS["ClickHouse & Security Deck\nLive OLAP + 6 Aikido Lock Cards"]
    end

    CAM --> VIS
    MIC --> VOICE
    VOICE --> SPK
    VIS -->|"VisionPacket + 3D Pinhole"| LOOP
    VIS -->|"HUD MJPEG / Frames"| REC
    VOICE -->|"One-Shot Command\n(Locked Until Park)"| LOOP
    LOOP -->|"Single-Line Telemetry Prompt"| SLM1
    SLM1 -->|"5-Key Policy JSON"| SHIELD
    SHIELD -->|"Validated Action"| ARM
    ARM <-->|"50 Hz Sync Write / 31B Poll"| BUS
    ARM -->|"on_launch ('Kobe!' @ -180 ms)"| VOICE
    ARM -->|"Live FK Pose T_base_tool(q)"| VIS
    LOOP -->|"Async Inference & Throws"| CH
    ARM -->|"2 Hz Joint Health"| CH
    SLM2 -.->|"Side-by-Side Eval /api/slm/test"| LAB
    ARM -->|"25 Hz WebSocket State"| TWIN
    REC --> HIST
    CH --> OBS
```

### Real-Time World-Model Data Flow (One-Shot Mission Lifecycle)

1. **Trigger:** User clicks **Pick up and throw** (`POST /api/mission/start`) or speaks *"Hey, grab it and shoot at me"* (`POST /api/voice/utterance`). Voice immediately locks (`voice_locked = True`) until **Park** is clicked so background speech cannot re-trigger the arm. `MissionRecorder` begins buffering full-color wrist-camera frames at ~15 fps, and Kokoro-82M replies audibly (*"Alright, bet, grabbing the paper first. Get ready to catch!"*).
2. **Phase 1 — Calibration-Free Tabletop Cube Pickup (`arm.grab_paper_from_table`):**
   - Switches vision strictly to `paper` mode (skipping `detect_faces` for clean speed and zero false locks).
   - Moves to `TABLE_LOOK_POSE_DEG`, projects the desk cube, moves to hover `z = 0.115 m`, and runs up to **5 closed-loop IBVS iterations** to center the cube within `±16 px × ±18 px` inside the wrist camera crosshair.
   - Shifts `+2.8 cm` radially outward (`q_pre`) to align the physical jaws over the cube, drops vertically to `z = 0.032 m`, stalls jaws gently on the cube (`torque = 580`), lifts into free air, and verifies real encoder width (`>= 9.0 mm`). Automatically retries up to 3 times if empty.
   - Swings cleanly over the shoulder into `REAR_SCAN_POSE_DEG` (`-Y`, behind the table) and calls out *"Got it! Finding you now."*
3. **Phase 2 — Autonomous Distil Labs SLM Control Loop (`server._autonomous_loop`):**
   - Queries local `vektor-policy-0.8b` (`127.0.0.1:8081`) with live telemetry (`mission`, `user_cmd`, `holding`, `target_visible`, `target_type`, `offset_x`, `offset_y`, `size`, `conf`, `locked_frames`, `pan_deg`, `tilt_deg`, `scan_dir`).
   - Passes output through `apply_safety_shield()`, projects the predicted next TCP vector into Three.js, logs the decision to ClickHouse `vektor.inference_telemetry`, and executes `scan` -> `track` -> `aim_lock` (requiring 3 consecutive centered frames within `|offset_x| <= 0.12` and `|offset_y| <= 0.15`).
4. **Phase 3 — Active 2-POV Stereo Triangulation & Over-the-Shoulder Throw:**
   - Upon `action == "throw"`, executes `arm.triangulate_target_2pov()` (`±16°` lateral sweep on `j1`) to compute exact 3D target coordinates `[x, y, z]` and render both viewpoints + intersecting stereo rays in Three.js.
   - Moves to `BACK_WINDUP_DEG`, fires `arm.on_launch` (`"Kobe!"` via pre-cached Kokoro WAV `180 ms` before whip), switches all 8 servos to 100% burst torque (`1000`, `speed = 0`, `acc = 0`), whips to `BACK_END_DEG`, and commands gripper open at `225 / 255 / 280 ms` to compensate `~140 ms` mechanical jaw-clearance lag.
   - Logs throw speed, elevation, and estimated range to ClickHouse `vektor.throw_events`, folds gently back to `config/rest_pose.json` (`go_rest(release_after=True)`), and encodes the full mission video to H.264 MP4 + milestone screenshots (`hover`, `lifted`, `face`, `release`) in `recordings/runs/<run_id>/`.

---

## 4. Autonomous Decision Loop & Distil Labs Policy Engine

### Telemetry Prompt & Strict 5-Key JSON Output Contract

Every decision tick formats the complete embodied state into a single compact line ([slm_engine.py:37-60](./backend/src/vektor/slm_engine.py)):

```text
mission=throw_person user_cmd="high en cloche" holding=true target_visible=true target_type=face offset_x=0.04 offset_y=-0.02 size=0.14 conf=0.93 locked_frames=3 pan_deg=-6.0 tilt_deg=0.0 scan_dir=-1
```

The local `llama-server` (`temperature=0.0`, `max_tokens=96`, `response_format={"type": "json_object"}`, `--jinja --reasoning off`) responds with **exactly 5 keys**:

```json
{"action": "throw", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "high", "status": "throwing"}
```

- **Allowed `action` enum (9):** `scan`, `track`, `aim_lock`, `throw`, `pickup_ready`, `open_gripper`, `close_gripper`, `home`, `hold_safety`
- **Allowed `throw_style` enum (5):** `none`, `flat`, `normal`, `high`, `fake`
- **Allowed `status` enum (7):** `searching`, `tracking`, `locked`, `throwing`, `needs_paper`, `safety_hold`, `done`

### Decision Loop Priority & State Machine

```mermaid
flowchart TD
    START(["Live Tick: VisionPacket + Servo Encoders + User Command"]) --> SLM["Local llama-server :8081\nDistil Labs vektor-policy-0.8b (Q8_0)\n~282 ms p50 · 0 internet"]
    SLM --> PARSE{"Valid 5-Key JSON\n& Allowed Enums?"}
    PARSE -- No --> HOLD["SAFETY SHIELD\nhold_safety (safety_hold)\nStop Arm Immediately"]
    PARSE -- Yes --> PROX{"Face Too Close?\ntarget_type=face\nconf>=0.45 & size>=0.38"}
    PROX -- Yes --> HOLD
    PROX -- No --> CLAMP["Clamp Deltas Inside Hard Bounds\npan in [-75°, +75°], step in [-25°, +25°]\ntilt in [-30°, +30°], step in [-15°, +15°]"]
    CLAMP --> LOG["Async ClickHouse Insert\nvektor.inference_telemetry\n+ 3D Next-Move Ghost Vector"]
    LOG --> ROUTE{"Validated Action"}

    ROUTE -- "user override:\nhome / open / close / pickup_ready" --> CMD["Execute Single Command\n& Exit Loop"]
    ROUTE -- "scan\n(no valid target)" --> SCAN["Step ±18° along scan_dir\nAuto-bounce at ±58° / ±75°"]
    ROUTE -- "track\n(|ox|>0.12 or |oy|>0.15)" --> TRACK["Proportional Servo Step\npan=round(ox*28), tilt=round(oy*18)"]
    ROUTE -- "aim_lock\n(centered, locked_frames<3)" --> LOCK["Hold Steady & Increment\nlocked_frames (1 → 2 → 3)"]
    ROUTE -- "throw\n(centered & locked_frames>=3)" --> STEREO["Active 2-POV Stereo Shift (±16°)\nCompute 3D Target [x,y,z]"]
    STEREO --> KOBE["Windup → Kokoro 'Kobe!' (-180ms)\n100% Burst Whip → Early Open (225-280ms)"]
    KOBE --> REST["Log throw_events to ClickHouse\nAuto-Fold to Rest Pose (go_rest)\nSave H.264 MP4 + Milestone JPGs"]

    SCAN --> START
    TRACK --> START
    LOCK --> START
```

**9-Rule Priority Hierarchy baked into Distil Labs weights** ([distil/dataset-v1/job_description.json](./distil/dataset-v1/job_description.json)):
1. **Natural-language `user_cmd` overrides:** `stop/freeze/abort` -> `hold_safety`; `home/park/reset` -> `home`; `open/drop/release` -> `open_gripper`; `close/grab/hold` -> `close_gripper`; directional `left/right/up/down` -> bounded `track`; `fake/dry/practice` -> `throw_style="fake"` (allowed even when `holding=false`); `trash/bin` vs `me/face` switches target mode.
2. **Idle / Pickup missions:** `idle` -> `home`; `pickup` -> `pickup_ready` until `holding=true`.
3. **Face proximity safety:** visible `face` with `conf >= 0.45` and `size >= 0.38` -> mandatory `hold_safety`.
4. **Holding interlock:** non-fake throw mission with `holding=false` -> `pickup_ready`.
5. **Target validity gate:** requires `target_visible=true`, `conf >= 0.45`, and matching `target_type` (`face` vs `bin`).
6. **Boundary-bouncing scan:** `±18°` step along `scan_dir`, reversing cleanly before exiting `[-75°, +75°]`.
7. **Proportional visual servoing (`track`):** `pan_delta = clamp(round(offset_x * 28), -25, 25)`, `tilt_delta = clamp(round(offset_y * 18), -15, 15)` clamped inside workspace bounds.
8. **3-Frame lock confirmation (`aim_lock`):** requires `|offset_x| <= 0.12`, `|offset_y| <= 0.15`, and `locked_frames >= 3` before launch.
9. **Distance-adaptive throw style selection:** `flat` (`size >= 0.16`), `normal` (`0.09 <= size < 0.16`), or `high` (`size < 0.09` or explicit `"high en cloche"`).

---

## 5. Distil Labs Training Lineage & 120-Scenario Offline Benchmarks

### End-to-End Distillation Pipeline (`$4.72` One-Time for `0.8B`)

Full job records live in [distil/run.md](./distil/run.md) and [distil/dataset-v1/config.yaml](./distil/dataset-v1/config.yaml) (LoRA rank `r=64`, `lr=2e-4`, `3` epochs, batch size `16`, `output_is_json: true`):

| Pipeline Stage | Distil Labs Entity ID | Cost | Status | Measured Output |
|---|---|---:|---|---|
| Root Dataset v1 (`scripts/build_distil_seed.py`) | `bde3f424-db1a-4e98-8366-620841361fc2` | `$0.00` | `JOB_SUCCESS` | **12** handcrafted seed rows + **120** stratified held-out test scenarios |
| Teacher & Judge Eval (`zai.glm-5.3-low-thinking`) | `98cd7628-0afc-4b8b-bc6a-034dda9382b0` | `$1.11` | `JOB_SUCCESS` | `llm-as-a-judge`: **0.917**, `ref-free`: **0.958**, `rouge`: **0.985** |
| Synthgen Smoke (128 target) | `6f227813-cd40-48bf-a960-a084c42e4a6e` | `~$0.25` | `JOB_SUCCESS` | **220 / 234** accepted (**94.0%**), **0** invalid JSON |
| Synthgen Full (1,500 target) | `40b1de19-df14-4f80-a399-0c9fa227433b` | `~$2.79` | `JOB_SUCCESS` | **1,504** generated + 12 seed = **1,516** validated training rows |
| Student Train `Qwen3.5-0.8B` | `896f0c07-10e8-4d7d-b4ac-4c81d7bcdfd5` | `$0.57` | `JOB_SUCCESS` | Distil cloud eval: `binary` **3.3% -> 72.5%** (21.8x), `judge` **7.5% -> 75.8%** (10.1x), `rouge` `0.767 -> 0.972` |
| Student Train `Qwen3.5-2B` | `cbd2675b-c189-4c52-a366-1c3f9b3aefae` | `$1.43` | `JOB_SUCCESS` | Distil cloud eval: `binary` **2.5% -> 77.5%** (31.0x), `judge` **10.8% -> 83.3%** (7.7x), `rouge` `0.786 -> 0.978` |

Downloaded PEFT LoRA adapters were merged into HuggingFace base weights via [scripts/merge_lora.py](./scripts/merge_lora.py) (which explicitly handles Qwen3.5's `AutoModelForImageTextToText` VLM architecture), converted with `llama.cpp`, and quantized to `Q8_0` (`774 MB`) and `Q4_K_M` (`1.2 GB`).

### Measured Offline Benchmark (120 Held-Out Scenarios · Apple M5 Pro · `llama.cpp`)

Reproducible via `scripts/benchmark_offline.py`; all **480** per-row results are stored in [distil/benchmark_report.json](./distil/benchmark_report.json) and ClickHouse `vektor.eval_benchmarks`:

| Model | Deployment & Size | Exact 5-Key Match | Action Acc | Valid JSON | Safety Interlock | p50 Latency | p95 Latency | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3.5-0.8B` (Untrained) | Local `Q8_0` (`774 MB`) | `11.7%` | `32.5%` | `97.5%` | `83.3%` | `277.2 ms` | `322.5 ms` | `103.9 tok/s` |
| **Distil Labs `vektor-policy-0.8b`** | Local `Q8_0` (`774 MB`) | **`80.0%`** (**+68.3 pts / 6.8x**) | **`93.3%`** | **`100.0%`** | **`99.2%`** (**+3.4 pts vs teacher**) | **`282.0 ms`** | **`316.6 ms`** | **`103.0 tok/s`** |
| **Distil Labs `vektor-policy-2b`** | Local `Q4_K_M` (`1.2 GB`) | **`86.7%`** (**+75.0 pts / 7.4x**) | **`95.0%`** | **`100.0%`** | **`98.3%`** (**+2.5 pts vs teacher**) | **`401.1 ms`** | **`439.2 ms`** | **`72.0 tok/s`** |
| Cloud Teacher (`zai.glm-5.3-low-thinking`) | Remote Cloud API | `91.7%` | `95.8%` | `100.0%` | `95.8%` | `~850 ms` | — | Cloud-bound |

### Closed-Loop Robotics Economics & Latency vs. Frontier Cloud APIs

At **10 Hz** (`36,000` decisions/hour, `~850` input tokens + `~35` output tokens per tick):
- **Frontier cloud API (GPT-5 / GPT-4o class @ `~$2.50/1M` in, `$10/1M` out):** `~$89.10 / hr` (`~$2,138 / day`), `~800–2,500 ms` RTT + queue + TTFT, `0%` offline uptime.
- **Vektor Distil Labs `0.8B` (`Q8_0`, `774 MB`):** **`$0.00 / hr` marginal** (`$4.72` one-time training), **`282.0 ms` p50** (`3.0x–5.3x` faster), **`100%` offline air-gapped uptime**, and **`99.2%` weight-level + `100%` deterministic safety compliance**.

---

## 6. Robotics Mathematics, Spatial Vision & Ballistics (Deep Dive)

Every spatial behavior works with **zero external/room camera calibration** — only the single gripper webcam coupled with exact 7-DoF arm kinematics.

### 6.1 7-DoF Forward Kinematics, 6×7 Jacobian & Bounded TRF IK ([kinematics.py](./backend/src/vektor/kinematics.py))

1. **Safe URDF Parsing:** `Kinematics7DoF` parses [assets/arm/vektor_arm.urdf](./assets/arm/vektor_arm.urdf) with `defusedxml.ElementTree` to extract the 7 revolute arm joints (`rev_motor_01`..`rev_motor_07`) up to `Gripper_Base_v1_1` plus the jaw axis (`rev_motor_08_1`), defining the tool frame (`FINGERTIP_Y = 0.1035 m`, `TCP_BACKOFF = 0.012 m`, `JAW_CENTER_X = 0.0017 m`, `GRIPPER_MAX_WIDTH = 0.0536 m`).
2. **Rodrigues Forward Kinematics:** For each joint $i \in \{1..7\}$ with pre-transform $T_{\text{pre},i}$, unit axis $\hat{a}_i$, and angle $q_i$:
   $$R(\hat{a}_i, q_i) = \cos(q_i)I + (1 - \cos q_i)\hat{a}_i\hat{a}_i^\top + \sin(q_i)[\hat{a}_i]_\times$$
   $$T_{\text{base}}^{\text{tool}}(q) = \left(\prod_{i=1}^{7} T_{\text{pre},i}\begin{bmatrix}R(\hat{a}_i, q_i) & 0 \\ 0 & 1\end{bmatrix}\right) T_{\text{tip\_post}}\, T_{\text{tip\_tool}}$$
3. **Geometric 6×7 Jacobian:** Computed analytically in a single forward pass for both IK and live throw-velocity telemetry ($v_{\text{tcp}} = J_v(q)\,\dot{q}$):
   $$J_i(q) = \begin{bmatrix} \hat{a}_i^{\text{world}} \times (p_{\text{tcp}} - o_i^{\text{world}}) \\ \hat{a}_i^{\text{world}} \end{bmatrix}$$
4. **Bounded Trust-Region Reflective IK:** Solves redundant 7-DoF poses via `scipy.optimize.least_squares(..., method="trf", max_nfev=80)` bounded strictly inside $[q_{\text{lower}} + 0.06, q_{\text{upper}} - 0.06]$ rad, minimizing:
   $$r(q) = \begin{bmatrix} p_{\text{tcp}}(q) - p^* \\ 0.12\,(z_{\text{tool}}(q) - \hat{a}^*) \\ 0.01\,(q - q_0) \end{bmatrix}, \quad \text{accepted iff } \|p_{\text{tcp}}(q) - p^*\|_2 < 0.012\text{ m}$$
5. **Quintic Minimum-Jerk Trajectories & 50 Hz Lag Compensation:** Every smooth move interpolates along $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ ($\tau \in [0, 1]$) with duration $T = \max\left(T_{\min},\, \frac{1.875 L}{v_{\max}},\, \sqrt{\frac{5.7735 L}{a_{\max}}}\right)$, executed at `50 Hz` with a bounded integral lag compensator (`_bias` clamped to `±0.14 rad`) and pre-move collision clearance validation (`z > 0.02 m` floor clearance; `>= 0.14 m` scan/throw laptop clearance).

### 6.2 Eye-in-Hand Pinhole Rays & 2-Stage Closed-Loop IBVS Pickup ([vision.py](./backend/src/vektor/vision.py), [arm.py](./backend/src/vektor/arm.py))

1. **Pixel-to-World Ray Projection:** Undistorts pixel $(u, v)$ (undoing the 180° software flip in rear mode) via `cv2.undistortPoints` using stock wrist webcam intrinsics (`_CAM_FX = 310.285`, `_CAM_FY = 311.756` at `853×480`, auto-scaled to `640×480`) and transforms through the rigid gripper-camera mount (`T_base_cam = T_base_tool(q) @ T_tool_cam`) into a world ray $(o, \hat{d})$.
2. **Desk Ray-Plane Intersection:** Projects tabletop paper pixels onto $z_{\text{table}} = 0.024\text{ m}$ via $s = (z_{\text{table}} - o_z)/\hat{d}_z$, $P_{\text{table}} = o + s\hat{d}$.
3. **Why Open-Loop Fails & How 2-Stage Closed-Loop IBVS Fixes It (`arm.grab_paper_from_table`):**
   - **Stage 1 (Table Scan):** Looks straight down from `TABLE_LOOK_POSE_DEG`, samples the median paper pixel over 14 frames, and estimates initial `(x, y)`.
   - **Stage 2 (Closed-Loop Hover IBVS at `z = 0.115 m`):** Runs up to **5 feedback iterations**, taking the median pixel `(u_h, v_h)` over 9 live frames, computing pixel error `(err_u = u_h - 320, err_v = 235 - v_h)`, rejecting sudden horizontal jumps (`|Δerr_u| > 110 px`), and taking damped metric steps (`0.24 mm/px`, clamped to `4.2 cm/step`) until `|err_u| <= 16 px` and `|err_v| <= 18 px`.
   - **Jaw Alignment & Free-Air Verification:** Shifts `+2.8 cm` radially outward (`q_pre`) to compensate for lens-to-jaw geometry, drops vertically to `z = 0.032 m` (straddling the cube equator without touching the table), commands `grasp()` (`speed = 1600`, `torque = 580`) and waits until jaw encoder velocity stalls (`|Δw| < 0.35 mm` for 3 consecutive ticks), lifts back to `q_pre`, and checks real free-air encoder width (`>= 9.0 mm`, e.g., `25.9–28.7 mm` measured live). If jaws close empty, opens and retries up to 3 attempts automatically.

### 6.3 Adaptive Desk-Relative Shadow-Immune Paper Vision & Offline YuNet Faces ([vision.py](./backend/src/vektor/vision.py))

- **Face Detection (`detect_faces`):** Runs `cv2.FaceDetectorYN` (`models/vision/face_detection_yunet_2023mar.onnx`, `score_threshold = 0.50`, `nms_threshold = 0.3`, `< 15 ms` CPU) with conditional LAB L-channel CLAHE (`clipLimit = 2.2`) when frame brightness mean `< 90`, foreground-weighted priority `(size ** 1.8) * conf`, automatic 180° software rotation when `is_facing_rear()` is true (preventing USB cable twist on `j7`), and a 180°-rotated fallback pass.
- **Shadow-Immune Paper Cube Detector (`detect_paper_blobs`):**
  1. **Bottom-Connected Jaw Mask:** Masks only dark pixels (`gray < 60`) in the lower corner polygons that are **8-connected to the bottom edge** of the frame — removing the physical black plastic jaws without ever deleting dark printed ink on a paper cube.
  2. **Adaptive Desk-Relative Shadow Suppression:** Computes `desk_val = np.percentile(gray, 85)` per frame (`desk_thresh = max(110, desk_val - 28)`, `shadow_thresh = max(55, desk_val - 42)`), finds large dark arm-shadow components (`area > 2600 px`), and removes the sharp shadow-to-desk transition rim.
  3. **Texture-Variance Cube Lock:** Combines CLAHE Canny edge density (`edens > 0.055`) with a `19×19` local standard deviation map (`loc_std = sqrt(E[g²] - E[g]²)`, requiring region mean `> 12.5`) — flat arm shadows have `std < 8`, while crumpled or printed paper cubes stay `> 18` even completely inside the arm's shadow.

### 6.4 Active 2-POV Stereo Triangulation From ONE Monocular Camera ([vision.py:103-132](./backend/src/vektor/vision.py), [arm.py:508-579](./backend/src/vektor/arm.py))

Before launching, Vektor converts its single gripper camera into an active stereo rig:
1. Captures Ray 1 $(o_1, \hat{d}_1)$ from live FK pose $T_1 = T_{\text{base}}^{\text{tool}}(q_1)$.
2. Sweeps base joint `j1` laterally by `±16°` (creating an `~11–15 cm` virtual stereo baseline known to millimeter accuracy from FK) and captures Ray 2 $(o_2, \hat{d}_2)$, then smoothly returns to `pan0`.
3. Solves the exact analytical closest-point midpoint between two 3D skew rays:
   $$w_0 = o_1 - o_2, \quad b = \hat{d}_1 \cdot \hat{d}_2, \quad \text{den} = 1 - b^2$$
   $$t_1 = \frac{b(\hat{d}_2 \cdot w_0) - (\hat{d}_1 \cdot w_0)}{\text{den}}, \quad t_2 = \frac{(\hat{d}_2 \cdot w_0) - b(\hat{d}_1 \cdot w_0)}{\text{den}}$$
   $$p_1 = o_1 + t_1 \hat{d}_1, \quad p_2 = o_2 + t_2 \hat{d}_2, \quad P_{\text{3D}} = \frac{p_1 + p_2}{2}, \quad \text{gap} = \|p_1 - p_2\|_2$$
4. Accepts pure `stereo_2pov` when `gap < 0.28 m`, parallax angle `>= 1.2°`, and depth agrees within `[0.35, 2.4] × d_pinhole` (where $d_{\text{pinhole}} = f_x \cdot 0.165\text{ m} / \text{bbox\_w}$); otherwise blends cleanly with the pinhole prior (`stereo_pinhole_fused`).

### 6.5 Over-the-Shoulder Rear Ballistics & 140 ms Jaw-Lag Compensation ([arm.py:63-68, 775-895](./backend/src/vektor/arm.py))

- **Geometry & Laptop Clearance:** Cocks forward to `BACK_WINDUP_DEG = [-12, -4, 26, 0, 20, 0]` (`j2..j7`) and whips over the base to `BACK_END_DEG = [-56, -56, -48, 0, -44, 0]`, maintaining `min_z >= 0.123 m` clearance over the desk and laptop throughout the entire sweep (verified by unit test `test_kinematics_high_clearance_scan_and_throw`).
- **Burst Torque & Release Timing Forensics:** Switches all 8 servos to `torque_limit = 1000`, `speed = 0`, `acc = 0` for maximum whip velocity. Frame-by-frame forensics at `15.3 fps` measured the catapult arc (`260 ms` apex -> `325 ms` `+45°` rear -> `390 ms` `+25°` rear) and identified `~140 ms` of mechanical jaw-clearance lag. Commanding gripper open early at:
  - `high`: **`225 ms`** · `normal`: **`255 ms`** · `flat`: **`280 ms`**
  releases the cube right in the `365–420 ms` upward rear arc (`~2.4 m/s`, `~1.35 m` estimated range).
- **Live Launch Telemetry:** Computes real-time horizontal/vertical release velocity via $v = J_v(q)\dot{q}$ (exponentially filtered $\dot{q}$ at 200 Hz poll loop) and ballistic range $R = \frac{v_h}{g}\left(v_z + \sqrt{v_z^2 + 2g z_0}\right)$.

### 6.6 Three.js 3D Digital Twin World Model ([ArmTwin3D.tsx](./frontend/src/components/ArmTwin3D.tsx))

- Loads [assets/arm/vektor_arm.urdf](./assets/arm/vektor_arm.urdf) and all 19 STL link/servo/gripper meshes via `urdf-loader` + `STLLoader`, mirroring all 8 live joint encoders at `25 Hz` over `/ws`.
- Projects up to **4 simultaneous `>= 50%` confidence 3D faces** with floor rings, drop-lines, and parabolic ballistic arcs. Any face that leaves the camera field of view **fades linearly to zero opacity and disappears within `<= 1.0 s` max** (enforced both server-side in `server._update_world_memory` and client-side in `ArmTwin3D.tsx`).
- Renders the 3D paper cube (on table, clamped inside moving gripper, or flying along the parabolic curve on throw), live 2-POV stereo camera dots + intersecting rays, and the SLM's predicted next TCP vector.

---

## 7. Direct Pure-Python 1 Mbps STS3215 Servo Protocol

[backend/src/vektor/servo_bus.py](./backend/src/vektor/servo_bus.py) replaces opaque native SDKs with a 464-line pure-Python driver talking directly to the USB-serial adapter at **1,000,000 baud**:

- **macOS High-Speed Serial:** Configures raw `termios` (`CS8 | CREAD | CLOCAL`) and issues the macOS `IOSSIOSPEED` ioctl (`0x80045402`) to lock `1,000,000` baud cleanly on `/dev/cu.usbmodem*`.
- **Packet Framing & Checksums:** Implements the Feetech SCS/STS half-duplex protocol (`0xFF 0xFF ID LEN INST PARAMS... CHK`, where `CHK = (~sum(ID..PARAMS)) & 0xFF`) with `INST_READ (0x02)` and broadcast `INST_SYNC_WRITE (0x83, ID=0xFE)`.
- **Compact Single-Transaction Telemetry:** Reads 31 contiguous register bytes (`0x28..0x46`) per servo in one transaction — decoding torque state, goal tick, present tick (`fold_position` 12-bit 0–4095), signed speed, signed load, voltage (`0.1 V` units), temperature (`°C`), hardware error status, moving flag, and current.
- **Hardware Safety & Soft-Start Wake:** `write_goals()` clamps every tick strictly inside calibrated `[range_min + 8, range_max - 8]` bounds for all 8 servos (`DEFAULT_CALIBRATION` in [config.py](./backend/src/vektor/config.py)). On reconnect or torque enable, `VektorArm.enable()` writes each servo's **exact current encoder tick** as its initial goal before enabling torque so the arm never snaps on startup.
- **In-Process Digital Twin Bus (`SimServoBus`):** Smooth `100 Hz` physics-integrated virtual 8-servo bus allowing complete `--sim` operation and automated `pytest` verification without hardware attached.

---

## 8. 100% Local Offline Voice Stack & Mission History Vault

### Offline Voice Pipeline ([voice.py](./backend/src/vektor/voice.py), [voiceClient.ts](./frontend/src/voice/voiceClient.ts))

1. **Client-Side Audio Capture (`voiceClient.ts`):** Browser microphone listener with adaptive noise floor + energy hysteresis VAD (`VAD_ON_FACTOR = 3.0`, `VAD_OFF_FACTOR = 1.9`, `750 ms` hangover) and automatic acoustic echo deafening while the robot speaks (`voiceClient.deafen(durMs)`).
2. **Server-Side Neural VAD (`SileroVAD`):** Runs `silero_vad.onnx` (`2.3 MB`, single-threaded `onnxruntime` CPU, 512-sample frames + 64-sample context, threshold `0.45`) after `ffmpeg` PCM decode so servo whine and desk knocks never trigger Whisper.
3. **Apple Silicon STT (`MLX whisper-large-v3-turbo`):** Transcribes locally (`~225 ms` inference) with `temperature = 0.0`, segment `no_speech_prob` / `avg_logprob` / `compression_ratio` gates, hallucination filtering (`_ALWAYS_HALLUCINATED`, `_WEAK_HALLUCINATED`), and initial-prompt echo rejection.
4. **Strict Single-Command Lock:** `parse_voice_intent()` strictly triggers only grab-and-throw missions (`"shoot"`, `"throw"`, `"grab"`, `"pick up"`, `"kobe"`, etc.), sends clean `"high en cloche"` or `"flat"` to the SLM (preventing conversational word confusion), and immediately locks `voice_locked = True` until the user explicitly clicks **Park** (`POST /api/arm/rest`).
5. **Local Neural TTS (`LocalKokoroTTS`):** Self-hosted `kokoro-v1.0.onnx` (`am_puck` default; `am_fenrir`, `am_michael`, `af_heart` presets; fallback to macOS `say`) with SHA-1 disk WAV cache (`recordings/tts_cache/`) pre-warmed at startup so `"Kobe!"` (phonetic IPA fix `Kobe -> Koby` = `kˈoʊbi`) plays with **`0 ms` synthesis lag** via `afplay` exactly `180 ms` before catapult release.

### Automatic Mission History Vault ([recorder.py](./backend/src/vektor/recorder.py), [HistoryVault.tsx](./frontend/src/components/HistoryVault.tsx))

- Every mission started by button or voice automatically captures wrist-camera HUD frames (~15 fps, capped at 1,500 frames) and milestone keyframes (`hover`, `lifted`, `face`, `release` picked at 78% through the throw burst).
- Encodes browser-playable **H.264 MP4** (`ffmpeg -c:v libx264 -preset ultrafast -crf 23 -pix_fmt yuv420p -movflags +faststart`, OpenCV `mp4v` fallback) off the async event loop into `recordings/runs/<run_id>/`.
- Provides inline playback, frame lightbox zoom, one-click MP4/JPG download, and strict regex + `.resolve()` path-traversal protection (`RUN_ID_RE`, `SHOT_NAME_RE`).

---

## 9. ClickHouse Real-Time Observability Schema

Running locally on `127.0.0.1:8123` via Docker (`clickhouse/clickhouse-server:24.8-alpine`), initialized by [scripts/init_clickhouse.sql](./scripts/init_clickhouse.sql) and queried asynchronously via [backend/src/vektor/clickhouse_client.py](./backend/src/vektor/clickhouse_client.py):

| Table (`vektor.*`) | Engine & Sort Key | Ingestion Cadence | Key Tracked Columns |
|---|---|---|---|
| `inference_telemetry` | `MergeTree() ORDER BY (ts, model_variant)` | Every SLM decision | `model_name`, `model_variant`, `latency_ms`, `tokens_out`, `tokens_per_sec`, `action`, `pan_delta_deg`, `tilt_delta_deg`, `throw_style`, `valid_json`, `safety_blocked`, `target_visible`, `offset_x/y`, `target_size`, `target_conf` |
| `joint_telemetry` | `MergeTree() ORDER BY (ts, session_id)` | Every `0.5 s` (`2 Hz`) | `mode`, `j1..j7`, `gripper_open`, `ee_x/y/z`, `max_temp_c`, `min_volt`, `max_load`, `activity` |
| `throw_events` | `MergeTree() ORDER BY (ts, session_id)` | Every throw | `target_type`, `pan_deg`, `throw_style`, `release_at_s`, `release_speed_mps`, `release_elev_deg`, `estimated_range_m`, `dry_run`, `model_name` |
| `eval_benchmarks` | `MergeTree() ORDER BY (run_id, model_variant, row_index)` | Offline & live evals | `run_id`, `model_name`, `model_variant`, `row_index`, `expected_action`, `predicted_action`, `exact_match`, `action_match`, `json_valid`, `safety_ok`, `latency_ms` |

**Analytics & Security Highlights:**
- Computes real-time `quantile(0.50)(latency_ms)`, `quantile(0.95)(latency_ms)`, action `GROUP BY` distributions, `toStartOfInterval(ts, INTERVAL 5 SECOND)` latency buckets, and motor thermal/voltage peaks.
- **Zero SQL Injection Surface:** Every dynamic filter uses ClickHouse HTTP parameterized queries (`{win:UInt32}` + `param_win` query binding), and `_insert_json()` validates table names against a static allowlist. All writes are fail-safe so hardware control never blocks if ClickHouse is stopped.

---

## 10. Aikido Security Posture & Physical Safety Shield

Full security audit checklist in [SECURITY.md](./SECURITY.md):

1. **Supply-Chain Hygiene:** **0 vulnerabilities** in `npm audit --audit-level=moderate` (frontend) and **0 vulnerabilities** in `pip-audit` (backend).
2. **Static Security Analysis:** **0 Ruff Bandit (`S`) findings** (`ruff check src tests` enforces `E, F, W, I, S, B`); `defusedxml` replaces standard `xml.etree` for URDF parsing; zero `eval()`, zero `exec()`, zero `subprocess(..., shell=True)`, zero `dangerouslySetInnerHTML`.
3. **API & Network Isolation:** Strict **Pydantic v2** schemas with `Literal` enums, numeric `ge`/`le` bounds, and `max_length` caps on every POST endpoint; loopback-only CORS (`127.0.0.1` / `localhost`, `allow_credentials=False`); HTTP security headers enforced by middleware (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(self), geolocation=()`).
4. **Zero Static Secrets & Zero Cloud Egress:** `.env` is gitignored (only `.env.example` is tracked); inference, vision, voice, and ClickHouse run strictly on `127.0.0.1`.
5. **Defense-in-Depth Physical Safety (`apply_safety_shield` + Hardware Limits):** Even if an AI model hallucinates or outputs malformed JSON, Python deterministically defaults invalid output to `hold_safety`, blocks any `throw` when a visible face has `conf >= 0.45` and `size >= 0.38`, clamps all angular deltas (`pan` `[-75°, +75°]`, `tilt` `[-30°, +30°]`), enforces calibrated EEPROM tick bounds inside `ServoBus.write_goals()`, and provides instant `Esc` / `POST /api/stop` emergency halt.

---

## 11. Step-by-Step Setup, Installation & Verification

### Prerequisites

- **OS:** macOS Apple Silicon recommended (MLX Whisper + `afplay` + macOS `IOSSIOSPEED` 1 Mbps serial); Linux works in `--sim` mode or with standard serial drivers.
- **Python:** `3.12` (`>=3.12,<3.13` per [backend/pyproject.toml](./backend/pyproject.toml)) and [`uv`](https://docs.astral.sh/uv/) (or standard `venv`/`pip`).
- **Node.js:** `>= 20` with `npm`.
- **Docker:** For local ClickHouse (`clickhouse/clickhouse-server:24.8-alpine`).
- **System CLI tools:** `llama-server` (from [`llama.cpp`](https://github.com/ggml-org/llama.cpp)) and `ffmpeg` (for H.264 History video encoding & audio decoding, e.g., `brew install llama.cpp ffmpeg`).
- **Optional Hardware:** 7-DoF + gripper Feetech STS3215 arm over USB serial (`/dev/cu.usbmodem*`) + USB gripper webcam (`index 0`). Not required for `--sim` Digital Twin mode.

### Step 1 — Clone & Configure Environment

```bash
git clone https://github.com/rayanecommonW/big-berlin-hack-2.git
cd big-berlin-hack-2
cp .env.example .env
```

### Step 2 — Install Backend (Python 3.12)

```bash
cd backend
uv venv --python 3.12
uv sync --dev
# Optional (Apple Silicon): install local MLX Whisper + Silero VAD + Kokoro-82M neural TTS
uv pip install -e ".[voice]"
cd ..
```

### Step 3 — Build Vektor Studio Frontend (React 19 + Three.js)

```bash
cd frontend
npm ci
npm run build
cd ..
```

*(For live frontend hot-reload during UI development, run `npm run dev` on port `5173`, which connects to the backend on `8780`.)*

### Step 4 — Start Local ClickHouse & Initialize Schema

```bash
docker run -d --name vektor-clickhouse \
  -p 127.0.0.1:8123:8123 -p 127.0.0.1:9000:9000 \
  -e CLICKHOUSE_DB=vektor \
  -e CLICKHOUSE_USER=vektor \
  -e CLICKHOUSE_PASSWORD=vektor_local_dev \
  -e CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1 \
  --restart unless-stopped \
  clickhouse/clickhouse-server:24.8-alpine

# Apply the 4 MergeTree tables
curl -sS -u vektor:vektor_local_dev --data-binary @scripts/init_clickhouse.sql \
  "http://127.0.0.1:8123/?multiquery=1"
```

### Step 5 — Local Models (Vision, Distil Labs GGUFs & Optional Voice)

- **Vision (included in repo):** `models/vision/face_detection_yunet_2023mar.onnx` (`227 KB`, already tracked in git).
- **Distil Labs GGUF SLMs (`models/slm/`, gitignored due to size):**
  - Place `vektor-policy-0.8b-q8_0.gguf` (`774 MB`) and `qwen3.5-0.8b-base-q8_0.gguf` (`774 MB`) under `models/slm/`, or reproduce from a downloaded Distil Labs adapter with:
    ```bash
    python3 scripts/merge_lora.py --adapter-dir distil/slm-0.8b --output-dir models/merged-0.8b
    ```
    followed by `llama.cpp` `convert_hf_to_gguf.py` + `llama-quantize`.
- **Optional Local Voice Weights:** Place `whisper-large-v3-turbo/`, `silero-vad/silero_vad.onnx`, and `kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}` under `models/` (or override paths via `VEKTOR_WHISPER_DIR`, `VEKTOR_VAD_PATH`, `VEKTOR_KOKORO_DIR`).

### Step 6 — Launch the Complete Local Stack

```bash
# Hardware mode (auto-detects /dev/cu.usbmodem* and falls back to Digital Twin if unplugged):
./scripts/start_vektor.sh

# Pure Digital Twin simulation mode (no physical arm or USB camera required):
./scripts/start_vektor.sh --sim
```

`./scripts/start_vektor.sh` starts local ClickHouse (`:8123`), Distil tuned `llama-server` (`:8081` with `--jinja --reasoning off`), base `llama-server` (`:8082` for side-by-side comparison), and Vektor Studio (`http://127.0.0.1:8780`).

### Step 7 — Run Tests, Lint, Typecheck & Offline Benchmarks

```bash
# Backend static analysis + Bandit security checks (S rules)
cd backend && .venv/bin/ruff check src tests

# Backend unit + FastAPI integration test suite (kinematics, 2-POV stereo, safety shield, policy scoring, voice routing, API)
VEKTOR_SIM=1 .venv/bin/pytest -v

# Frontend TypeScript check + production bundle
cd ../frontend && npm run typecheck && npm run build

# Reproduce full 120-scenario offline SLM benchmark + ingest 480 rows into ClickHouse (requires llama-server on 8081/8082)
cd .. && backend/.venv/bin/python scripts/benchmark_offline.py

# Regenerate Distil Labs 12-row seed & 120-row held-out dataset
backend/.venv/bin/python scripts/build_distil_seed.py
```

---

## 12. Environment Variables & CLI Reference

### Environment Variables ([.env.example](./.env.example) & [backend/src/vektor/config.py](./backend/src/vektor/config.py))

| Variable | Default | Purpose |
|---|---|---|
| `VEKTOR_HOST` | `127.0.0.1` | FastAPI bind host (loopback by default) |
| `VEKTOR_PORT` | `8780` | FastAPI HTTP + WebSocket port |
| `VEKTOR_SIM` | `0` | Set `1`/`true`/`yes` to force Digital Twin simulation mode |
| `VEKTOR_SERIAL_PORT` | *(auto-detect `/dev/cu.usbmodem*`)* | Explicit Feetech STS3215 USB serial device path |
| `VEKTOR_CAMERA_INDEX` | `0` | OpenCV `AVFoundation` camera index for gripper webcam |
| `VEKTOR_SLM_URL` | `http://127.0.0.1:8081/v1` | Local OpenAI-compatible Distil fine-tuned `llama-server` URL |
| `VEKTOR_SLM_MODEL` | `vektor-policy-0.8b` | Model identifier sent to `:8081` |
| `VEKTOR_BASE_SLM_URL` | `http://127.0.0.1:8082/v1` | Local untrained base `llama-server` URL for A/B testing |
| `VEKTOR_BASE_SLM_MODEL` | `Qwen3.5-0.8B-base` | Model identifier sent to `:8082` |
| `VEKTOR_CLICKHOUSE_URL` | `http://127.0.0.1:8123` | Local ClickHouse HTTP endpoint |
| `VEKTOR_CLICKHOUSE_DB` | `vektor` | ClickHouse database name |
| `VEKTOR_CLICKHOUSE_USER` | `vektor` | ClickHouse username |
| `VEKTOR_CLICKHOUSE_PASSWORD` | `vektor_local_dev` | ClickHouse password (override via `.env`) |
| `VEKTOR_RECORDINGS_DIR` | `recordings/runs` | Local storage folder for mission MP4s and screenshots |
| `VEKTOR_WHISPER_DIR` | `models/whisper-large-v3-turbo` | Local MLX Whisper model directory |
| `VEKTOR_VAD_PATH` | `models/silero-vad/silero_vad.onnx` | Local Silero VAD ONNX model file |
| `VEKTOR_KOKORO_DIR` | `models/kokoro` | Local Kokoro-82M ONNX + voices directory |
| `VEKTOR_TTS_VOICE` | `am_puck` | Kokoro voice preset (`am_puck`, `am_fenrir`, `am_michael`, `af_heart`) |
| `VEKTOR_TTS_SPEED` | `1.12` | Kokoro neural speech synthesis speed multiplier |

### CLI Entrypoint ([backend/src/vektor/cli.py](./backend/src/vektor/cli.py))

```bash
vektor [--host 127.0.0.1] [--port 8780] [--sim]
```

---

## 13. Complete HTTP, MJPEG & WebSocket API Reference

All routes are defined in [backend/src/vektor/server.py](./backend/src/vektor/server.py) and validated via Pydantic v2.

### Core Telemetry, Streaming & WebSocket

| Method & Path | Query / Payload | Description |
|---|---|---|
| `WS /ws` | — | Live bidirectional hub: sends initial `hello` (meta, URDF URL, recent events/decisions), then broadcasts `25 Hz` `state` snapshots (joints, gripper, TCP, vision, `world_faces` with `<=1.0 s` expiry, `target_3d`, `paper_3d`, `predicted_move`, `autonomous`) plus real-time `event` packets (`plan`, `decision`, `stereo_3d`, `throw_complete`, `speech`, `voice`, `voice_reset`, `history_updated`, `estop`). |
| `GET /api/meta` | — | Session ID, mode (`real` / `sim`), URDF URL, joint definitions, active mission & SLM variant. |
| `GET /api/state` | — | Point-in-time snapshot of arm joints, gripper width, vision packet, SLM health, and ClickHouse connectivity. |
| `GET /api/camera/frame.jpg` | `?raw=false` | Latest wrist-camera JPEG (annotated HUD or raw color frame). |
| `GET /api/camera/stream.mjpg` | `?raw=false` | Live `multipart/x-mixed-replace` full-color MJPEG stream. |

### Arm Control, Spatial Perception & Throwing

| Method & Path | Request Schema (Pydantic v2) | Description |
|---|---|---|
| `POST /api/stop` | — | Immediate emergency stop: cancels autonomous loop and halts all 8 servos in place. |
| `POST /api/torque` | `{"enable": bool}` | Enable (soft-start at exact current ticks) or release servo torque. |
| `POST /api/arm/home` | — | Move safely to centered rear/front scan pose (`pan=0, tilt=0`). |
| `POST /api/arm/rest` | `{"release_after": false}` | Lift cleanly via `UNFOLD_SAFE_DEG`, fold gently to saved rest pose (`config/rest_pose.json`), optionally release torque, and unlock `voice_locked`. |
| `POST /api/arm/rest/save` | — | Persist current physical joint angles to `config/rest_pose.json`. |
| `POST /api/arm/scan_pose` | `{"pan_deg": [-75..75], "tilt_deg": [-30..30], "rear": bool?}` | Move arm to specified pan/tilt scan pose in rear (`-Y`) or front (`+Y`) orientation. |
| `POST /api/arm/triangulate` | — | Execute active 2-POV lateral stereo shift (`±16°`) and return triangulated 3D target `[x, y, z]`, depth, baseline, gap, and parallax. |
| `POST /api/arm/table_look` | — | Move wrist camera to `TABLE_LOOK_POSE_DEG` looking down at the desk in `paper` vision mode. |
| `POST /api/arm/grab_paper` | — | Run full 2-stage closed-loop IBVS hover centering, `+2.8 cm` jaw align, `z = 0.032 m` stall-wait grasp, free-air width check, and swing to rear scan pose. |
| `POST /api/arm/pickup_ready` | — | Move to hand-loading pose (`PICKUP_READY_DEG`) and open gripper. |
| `POST /api/arm/gripper` | `{"open": [0.0..1.0]}` | Command normalized gripper opening (`0.0` closed .. `1.0` full `53.6 mm` open). |
| `POST /api/arm/grasp` | — | Torque-limited stall-wait pinch (`torque = 580`, `speed = 1600`) returning measured width in mm. |
| `POST /api/arm/paper_loaded` | `{"holding": bool}` | Manually confirm or clear projectile-held flag. |
| `POST /api/arm/throw` | `{"pan_deg": [-75..75]?, "style": "flat"\|"normal"\|"high"\|"fake", "dry": bool, "behind": bool?}` | Execute high-clearance over-the-shoulder or forward throw and log ballistic metrics to ClickHouse. |
| `POST /api/sim/target` | `{"pan_deg": [-70..70], "tilt_deg": [-25..25], "size": [0.04..0.55], "target_type": "face"\|"bin", "present": bool}` | Position synthetic target in Digital Twin simulation mode. |

### Autonomous Distil Labs SLM, Benchmarks & ClickHouse Analytics

| Method & Path | Query / Payload | Description |
|---|---|---|
| `POST /api/mission/start` | `{"mission": "throw_person"\|"throw_bin"\|"track_only"\|"pickup"\|"idle", "user_cmd": str, "assume_holding": bool, "rear_mode": bool, "grab_first": bool}` | Start auto-recorded autonomous mission loop (with optional `grab_first` cube pickup). |
| `POST /api/mission/stop` | — | Stop active mission loop and finalize recorded MP4 + screenshots. |
| `POST /api/slm/variant` | `{"variant": "distil_tuned"\|"base_model"}` | Hot-swap active on-device model between Distil tuned (`:8081`) and Base untrained (`:8082`). |
| `POST /api/slm/test` | `PromptTestRequest` (all 13 telemetry fields bounded) | Run live side-by-side inference comparing Distil fine-tuned vs. Base untrained SLM on identical telemetry. |
| `GET /api/benchmarks` | — | Return `distil/benchmark_report.json` + live ClickHouse 240-minute eval summary. |
| `POST /api/benchmarks/run_live` | `?limit=25` (`5..120`) | Execute live held-out test rows against both local `llama-server` instances and log results to ClickHouse `vektor.eval_benchmarks`. |
| `GET /api/analytics/clickhouse` | `?window_minutes=120` (`1..1440`) | Parameterized OLAP summary: p50/p95 inference latency, action distribution, 5 s latency buckets, joint thermal/voltage health, recent throws, and latest eval comparison. |

### Local History Vault & Offline Voice Control

| Method & Path | Query / Payload | Description |
|---|---|---|
| `GET /api/history` | — | List all locally recorded runs, recording status, and active run ID. |
| `POST /api/history/snapshot` | — | Save an instant annotated wrist-camera snapshot into `recordings/runs/`. |
| `GET /api/history/{run_id}/video` | `?download=false` | Stream or download (`Content-Disposition: attachment`) recorded H.264 MP4. |
| `GET /api/history/{run_id}/shot/{name}` | `?download=false` | View or download milestone screenshot (`hover`, `lifted`, `face`, `release`, `snapshot`). |
| `DELETE /api/history/{run_id}` | — | Delete a completed recording directory from disk. |
| `GET /api/voice/status` | — | Report Whisper readiness, warm-up status, Silero VAD, Kokoro TTS voice/mute, and `voice_locked` flag. |
| `POST /api/voice/config` | `{"voice": str?, "muted": bool?, "sample_text": str?}` | Switch Kokoro voice preset, toggle mute, or play a local test phrase. |
| `POST /api/voice/utterance` | `multipart/form-data` (`audio`) or raw audio body (`?speak=true`) | Decode audio via `ffmpeg`, gate with Silero VAD, transcribe with MLX Whisper, route single-command grab-and-throw, and lock voice until Park. |

---

## 14. Tech Stack, Frameworks & Libraries

| Layer | Technologies & Exact Packages |
|---|---|
| **Backend & Async Server** | Python 3.12, `fastapi>=0.115.12`, `uvicorn[standard]>=0.34.0`, `pydantic>=2.10.0`, `httpx>=0.28.1`, `python-dotenv`, `python-multipart` |
| **Robotics & Kinematics** | Pure-Python Feetech STS3215 serial driver (`termios` / `fcntl` `IOSSIOSPEED`, `pyserial`), `defusedxml>=0.7.1`, `numpy>=2.2.0`, `scipy>=1.15.0` (`least_squares` TRF) |
| **Offline Computer Vision** | `opencv-python-headless>=4.11.0.86`, OpenCV YuNet ONNX (`face_detection_yunet_2023mar.onnx`), `pillow>=11.1.0`, `ffmpeg` (`libx264`) |
| **On-Device SLM & Distillation** | **Distil Labs** (synthgen + LoRA `r=64` on `Qwen3.5-0.8B` & `Qwen3.5-2B`, teacher `zai.glm-5.3-low-thinking`), `torch`/`peft`/`transformers` (offline merge), `llama.cpp` (`llama-server` GGUF `Q8_0` & `Q4_K_M`) |
| **Local Offline Voice (STT + VAD + TTS)** | `mlx-whisper>=0.4` (`whisper-large-v3-turbo`), `onnxruntime>=1.20` (`silero_vad.onnx`), `kokoro-onnx>=0.4` (`kokoro-v1.0.onnx`), `soundfile>=0.12`, macOS `afplay` |
| **Frontend & 3D World Model** | React `19.0.0`, TypeScript `5.8.2`, Vite `6.2.1`, Three.js `0.174.0`, `urdf-loader` `0.12.6`, `lucide-react` `0.475.0` |
| **Observability & Quality** | **ClickHouse** (`clickhouse/clickhouse-server:24.8-alpine`, 4 `MergeTree` tables), `pytest>=8.3.5`, `pytest-asyncio`, `ruff>=0.9.9` (incl. Bandit `S` rules), `pip-audit`, `npm audit` |

---

## 15. Repository Structure & Key Architectural Decisions

```text
big-berlin-hack/
├── README.md                              # Complete technical documentation (this file)
├── SECURITY.md                            # Aikido security posture & physical safety guardrails
├── PARTNERS_AND_BENCHMARKS.md             # Partner integration scorecard & unit economics analysis
├── VIDEO_SCRIPT.md                        # 2-minute modular voiceover recording sheet & reference
├── .env.example                           # Environment variable template (zero static secrets)
├── assets/arm/
│   ├── vektor_arm.urdf                    # 7-DoF + gripper kinematic URDF description
│   └── meshes/*.stl                       # 19 industrial STL link, STS3215 servo & gripper meshes
├── backend/
│   ├── pyproject.toml                     # Python 3.12 dependencies, [voice] extra, Ruff & Pytest config
│   ├── src/vektor/
│   │   ├── cli.py                         # `vektor` CLI entrypoint (--host, --port, --sim)
│   │   ├── config.py                      # Env config, 8-servo calibration bounds & safety limits
│   │   ├── servo_bus.py                   # Direct 1 Mbps Feetech STS3215 driver + 100 Hz SimServoBus
│   │   ├── kinematics.py                  # defusedxml URDF FK, 6x7 Jacobian, TRF IK & min-jerk trajectories
│   │   ├── arm.py                         # High-level arm controller: 2-stage IBVS, 2-POV stereo, ballistics, rest
│   │   ├── vision.py                      # YuNet ONNX faces, shadow-immune cube detector, 180° flip, pinhole/stereo math
│   │   ├── slm_engine.py                  # Local llama-server client, apply_safety_shield(), policy grader
│   │   ├── voice.py                       # Silero VAD + MLX Whisper + one-shot intent router + Kokoro-82M TTS
│   │   ├── recorder.py                    # Auto H.264 MP4 mission recorder + milestone JPG History vault
│   │   ├── clickhouse_client.py           # Async fail-safe ClickHouse client with parameterized HTTP SQL
│   │   └── server.py                      # FastAPI + WebSocket hub, Pydantic v2 schemas, autonomous policy loop
│   └── tests/
│       └── test_vektor.py                 # 7 unit & integration tests (kinematics, stereo, shield, voice, API)
├── config/
│   └── rest_pose.json                     # Persisted safe physical folded rest pose
├── distil/
│   ├── run.md                             # Complete Distil Labs entity IDs, costs & metrics lineage
│   ├── benchmark_report.json              # Verified 120-scenario offline benchmark JSON
│   └── dataset-v1/
│       ├── config.yaml                    # Distil Labs synthgen + LoRA tuning configuration
│       ├── job_description.json           # Task policy prompt, synthgen rules & LLM-as-a-judge rubric
│       ├── train.jsonl                    # 12 handcrafted seed examples
│       └── test.jsonl                     # 120 stratified held-out test scenarios
├── docs/
│   ├── vektor-presentation.html           # Offline interactive briefing (charts, timeline & voiceover sheet)
│   └── images/*.jpg                       # 5 verified live hardware wrist-camera HUD captures
├── frontend/
│   ├── package.json                       # React 19, Three.js, urdf-loader, TypeScript, Vite
│   └── src/
│       ├── App.tsx                        # Main Vektor Studio shell, WebSocket client & keyboard E-STOP
│       ├── types.ts                       # Shared TypeScript telemetry & API contracts
│       ├── components/
│       │   ├── ArmTwin3D.tsx              # Real-time Three.js URDF twin + <=1.0s fading 3D faces + arcs
│       │   ├── BenchmarkLab.tsx           # Distil Labs 120-row charts + live side-by-side SLM tester
│       │   ├── ClickHouseDeck.tsx         # Live ClickHouse flight recorder + Aikido security bench
│       │   └── HistoryVault.tsx           # Auto-recorded H.264 MP4 player & milestone screenshot vault
│       ├── voice/voiceClient.ts           # Browser mic hysteresis VAD + acoustic echo deafening
│       └── styles/vektor.css              # Minimalist monochrome studio theme (full-color camera feed)
├── models/
│   └── vision/face_detection_yunet_2023mar.onnx  # Tracked 227 KB offline neural face detector
└── scripts/
    ├── start_vektor.sh                    # One-command launcher (ClickHouse + llama-servers + Vektor Studio)
    ├── init_clickhouse.sql                # 4 ClickHouse MergeTree table DDLs
    ├── build_distil_seed.py               # Deterministic oracle & dataset generator (12 train / 120 test)
    ├── merge_lora.py                      # PEFT LoRA -> HuggingFace merger (supports Qwen3.5 VLM arch)
    └── benchmark_offline.py               # 120-row offline GGUF evaluator + ClickHouse bench ingestor
```

### Key Technical Decisions

1. **No MCP Server in the Live Control Loop:** MCP is great for offline developer tooling, not for a 10 Hz servo control loop. Wiring perception, `llama-server`, safety validation, and 1 Mbps serial directly in one FastAPI process eliminates tool-call round-trips and keeps end-to-end decision latency at `282 ms`.
2. **Closed-Loop IBVS Over Open-Loop Hand-Eye Calibration:** Desk height variation, flex, and mount tolerances break open-loop pixel-to-table projection by `2–4 cm`. Five live hover feedback steps at `z = 0.115 m` plus a `+2.8 cm` outward jaw alignment and free-air encoder verification make single-camera pickup repeatable on any flat desk with zero workspace calibration.
3. **Software 180° Rear Flip Over Wrist Cable Twist:** Bending over the base (`-Y`) inverts the wrist webcam; rotating the frame in software (`cv2.ROTATE_180`) avoids stressing the USB cable on `j7` while preserving upright YuNet face detection and intuitive pan/tilt signs.
4. **Distilled `0.8B` SLM + Deterministic Safety Shield:** Training a tiny `774 MB` policy specifically for our 5-key robotics schema delivers `99.2%` weight-level safety and `100%` JSON compliance at `$0.00/call`, while `apply_safety_shield()` guarantees `100%` runtime physical safety even under worst-case edge inputs.
5. **Local ClickHouse MergeTree Over Flat Logs:** High-frequency 8-servo telemetry (`2 Hz`), per-tick inference metrics, throws, and 480 eval rows need instant `quantile(0.50)` / `quantile(0.95)` and time-bucket SQL directly inside the UI without cloud dependencies.
