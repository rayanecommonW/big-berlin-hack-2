# VEKTOR — Offline Edge-Distilled Autonomous 7-DoF Throwing Arm

**Built at Big Berlin Hack (Distil Labs · ClickHouse · Aikido)**

Vektor is a **100% offline, on-device autonomous robotic throwing system** powered by small language models fine-tuned with **Distil Labs** (`Qwen3.5-0.8B` & `Qwen3.5-2B`, merged & quantized to GGUF via `llama.cpp` on Apple Silicon), paired with an offline wrist-mounted neural face/paper/bin vision pipeline (OpenCV YuNet ONNX with automatic 180° upright rear-view correction & 2-POV stereo depth triangulation), a live **Three.js 3D Digital Twin** projecting detected faces and ballistic arcs in real time, a direct pure-Python Feetech STS3215 serial driver for a 7-DoF + gripper arm, real-time **ClickHouse** telemetry & benchmark observability, and an **Aikido**-hardened security posture.

---

## Architecture

```
USB Wrist Camera (15-20 FPS, auto 180° upright flip in rear over-the-shoulder view)
   │
   ▼  Offline OpenCV YuNet Face / Paper / Bin Detector + 2-POV Stereo Triangulation
Perception Telemetry + Live 3D Face Projection ([x, y, z] & depth in robot world coords)
   │
   ▼  Local llama-server (127.0.0.1:8081) — Distil Labs Fine-Tuned Qwen3.5 SLM (0 internet!)
Structured JSON Action Command (scan | track | aim_lock | throw | pickup_ready | hold_safety)
   │
   ├──► Deterministic Robotics Safety Shield (proximity interlock + joint & clearance clamping)
   │       │
   │       ▼  Direct Pure-Python 1 Mbps STS3215 Serial Bus (or 3D Digital Twin)
   │    Table Paper Pickup · 2-POV Stereo Depth Shift · Over-the-Shoulder Throw (-Y / +Y)
   │
   └──► Local ClickHouse (127.0.0.1:8123) — Real-Time MergeTree Telemetry & Eval Benchmarks
           │
           ▼
        Vektor Studio Web UI (React + Three.js 3D Face/Ballistic Twin + Distil Lab + ClickHouse)
```

---

## Measured Distil Labs Results (120 Held-Out Robotics Scenarios, 100% Offline)

Trained via **Distil Labs** from 12 handcrafted robotics policy seeds -> **1,516** validated synthetic rows (`zai.glm-5.3-low-thinking` teacher), exported to LoRA adapters, merged, quantized to GGUF (`Q8_0` / `Q4_K_M`), and benchmarked completely offline via `llama-server` on Apple M5 Pro:

| Model | Deployment & Size | Exact Match | Action Acc | Valid JSON | Safety Interlock | p50 Latency |
|---|---|---:|---:|---:|---:|---:|
| Base `Qwen3.5-0.8B` (Untrained) | Local `Q8_0` (774 MB) | 11.7% | 32.5% | 97.5% | 83.3% | 277 ms |
| **Distil Labs `vektor-policy-0.8b`** | Local `Q8_0` (774 MB) | **80.0%** (+68.3 pts) | **93.3%** | **100.0%** | **99.2%** | **282 ms** |
| **Distil Labs `vektor-policy-2b`** | Local `Q4_K_M` (1.2 GB) | **86.7%** (+75.0 pts) | **95.0%** | **100.0%** | **98.3%** | **401 ms** |
| Cloud Teacher (`zai.glm-5.3-low-thinking`) | Cloud API | 91.7% | 95.8% | 100.0% | 95.8% | ~850 ms |

- **6.8x–7.4x higher exact policy accuracy** than the untrained base model (`11.7% -> 80.0% / 86.7%`).
- **Higher safety compliance than the cloud teacher** (**99.2%** & **98.3%** vs. **95.8%**), with **100% valid JSON** and **3.0x lower latency** (`282 ms` vs. `~850 ms`).
- Full Distil Labs job lineage & metrics in [distil/run.md](./distil/run.md) and [distil/benchmark_report.json](./distil/benchmark_report.json).

---

## Key Capabilities

- **Rear Over-the-Shoulder Targeting (`-Y`, Behind the Table):**
  - Bends cleanly over the robot base (`min_z = 0.165 m`) to look behind the table toward people, automatically flips the wrist camera 180° upright in software (zero cable twist on `j7`, plus inverted-face fallback), and executes high-clearance over-the-shoulder throws (`min_z >= 0.143 m`).
- **Multi-POV (2-POV) Stereo Depth & Live 3D Face Digital Twin:**
  - Projects detected faces in real time into the Three.js 3D simulation (`ArmTwin3D.tsx`) with ground drop-line, target bullseye, and live parabolic ballistic throw arc; faces that leave frame fade cleanly out within 1.0 s max.
  - Shifts the wrist camera laterally between 2 viewpoints (`POST /api/arm/triangulate`) to triangulate 3D face coordinates & depth from dual camera rays, rendering both POV markers and intersecting stereo rays in the 3D scene.
- **Closed-Loop Tabletop Paper Pickup (Zero External Camera Calibration):**
  - Scans the desk (`TABLE_LOOK_POSE_DEG`) using an adaptive desk-relative shadow-immune paper detector, runs 2-stage closed-loop IBVS hover centering at `z = 0.115 m`, shifts `+2.8 cm` radially for jaw alignment, grasps at `z = 0.032 m`, verifies free-air grip width (`>= 9 mm`), and swings smoothly back behind the table to target a person.
- **100% Local Voice Command + Neural Voice Feedback + Mission History Vault:**
  - On-device **MLX Whisper Large v3 Turbo** + **Silero VAD** triggers full one-shot grab-and-throw missions (`voice_locked` until **Park** resets), with **Kokoro-82M** neural TTS callouts (`"Kobe!"` synced `180 ms` before catapult release) and automatic H.264 MP4 + milestone screenshot capture in the local **History** tab (`recordings/runs/`).
- **ClickHouse Real-Time Observability:**
  - Local ClickHouse `vektor` database with 4 MergeTree tables (`inference_telemetry`, `joint_telemetry`, `throw_events`, `eval_benchmarks`) queried via strictly parameterized HTTP SQL.
- **Aikido Security-First Build:**
  - Parameterized SQL, Pydantic v2 strict validation, `defusedxml` URDF parsing, localhost-only CORS, HTTP security headers, zero static secrets, **0 `npm audit` CVEs**, **0 `pip-audit` CVEs**, and **0 Ruff Bandit (`S`) findings**. See [SECURITY.md](./SECURITY.md).

---

## Quickstart

```bash
# 1. Start local ClickHouse + offline llama-server SLMs + Vektor Studio backend & UI
./scripts/start_vektor.sh

# Or run in Digital Twin simulation mode (no physical arm needed):
./scripts/start_vektor.sh --sim
```

Open **http://127.0.0.1:8780** in your browser. Press **`Esc`** or click **E-STOP** at any time to immediately halt hardware motion.

---

## Repository Layout

| Path | Description |
|---|---|
| `backend/src/vektor/` | Pure-Python STS3215 serial bus, 7-DoF kinematics, safe arm/throw/stereo/pickup controller, offline YuNet vision, local Distil Labs SLM engine, ClickHouse client, and FastAPI server |
| `frontend/` | Brand-new **Vektor Studio** React + TypeScript + Three.js 3D twin (with live 3D face avatar, stereo rays & parabolic throw arc), wrist camera HUD, Distil Labs Benchmark Lab, and ClickHouse telemetry dashboard |
| `distil/` | Distil Labs dataset (`config.yaml`, `job_description.json`, `train.jsonl`, `test.jsonl`), run log (`run.md`), and 120-row offline benchmark report (`benchmark_report.json`) |
| `scripts/` | Dataset seed generator, ClickHouse schema init, LoRA-to-GGUF merge tool, offline 120-row benchmark harness, and unified local launcher |
| `assets/arm/` | 7-DoF arm URDF and STL mesh geometries |
| `VIDEO_SCRIPT.md` | Word-for-word video presentation script & complete technical architecture reference |
| `docs/vektor-presentation.html` | Interactive visual presentation briefing (benchmarks, 2-POV stereo diagrams, clickable teleprompter) |
| `SECURITY.md` | Security hardening & Aikido audit posture |
