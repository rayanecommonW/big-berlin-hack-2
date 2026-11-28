# VEKTOR — Offline Edge-Distilled Autonomous 7-DoF Throwing Arm

**Built at Big Berlin Hack (Distil Labs · ClickHouse · Aikido)**

Vektor is a **100% offline, on-device autonomous robotic throwing system** driven by a small language model fine-tuned with **Distil Labs** (`Qwen3.5-0.8B` & `Qwen3.5-2B`, quantized via `llama.cpp` and served locally on Apple Silicon), paired with an offline wrist-mounted neural face/bin vision pipeline (OpenCV YuNet ONNX at 15–30 FPS), a direct pure-Python Feetech STS3215 serial driver for a 7-DoF + gripper arm, real-time **ClickHouse** telemetry & benchmark observability, and an **Aikido**-hardened security posture.

---

## Architecture

```
USB Wrist Camera (15-30 FPS)
   │
   ▼  Offline OpenCV YuNet Face / Bin Detector (<15 ms on CPU)
Perception Telemetry Packet (offset_x, offset_y, size, conf, locked_frames, pan, tilt)
   │
   ▼  Local llama-server (127.0.0.1:8081) — Distil Labs Fine-Tuned Qwen3.5 SLM (0 internet!)
Structured JSON Action Command (scan | track | aim_lock | throw | pickup_ready | hold_safety)
   │
   ├──► Deterministic Robotics Safety Shield (proximity interlock + joint clamping)
   │       │
   │       ▼  Direct Pure-Python 1 Mbps STS3215 Serial Bus (or 3D Digital Twin)
   │    7-DoF Arm Trajectory & High-Clearance Overhand Throw
   │
   └──► Local ClickHouse (127.0.0.1:8123) — Real-Time MergeTree Telemetry & Eval Benchmarks
           │
           ▼
        Vektor Studio Web UI (React + Three.js URDF Twin + Live Camera + Benchmark Lab)
```

---

## Key Highlights

- **Zero-Internet On-Device Robotics Policy (Distil Labs):**
  - Trained on **1,516** validated synthetic scenarios generated from 12 seed examples via `zai.glm-5.3-low-thinking` and evaluated on a **120-row held-out test set** covering visual servoing, pan boundary bouncing, distance-adaptive throw arcs (`flat`, `normal`, `high`, `fake`), natural-language overrides, and face-proximity safety interlocks.
  - Exported from Distil Labs LoRA adapter -> merged HF weights -> quantized GGUF (`Q8_0` / `Q4_K_M`) served locally via `llama-server` with zero cloud calls.
  - Built-in **Distil Labs Lab** UI tab lets judges run live side-by-side comparisons between our Distil Labs fine-tuned model and the untrained base model.
- **Direct Hardware Control + 3D Digital Twin:**
  - Pure-Python Feetech STS3215 half-duplex serial bus driver (1,000,000 baud) with calibrated EEPROM limits, droop compensation, and high-clearance 7-DoF kinematics (`assets/arm/vektor_arm.urdf`).
  - Automatic fallback to an in-process 100 Hz Digital Twin simulator (`--sim`) with live Three.js URDF visualization.
- **Real-Time Observability (ClickHouse):**
  - Local ClickHouse `vektor` database with 4 MergeTree tables (`inference_telemetry`, `joint_telemetry`, `throw_events`, `eval_benchmarks`).
  - Parameterized ClickHouse HTTP queries power live p50/p95 latency metrics, action histograms, servo thermal/voltage health, throw ballistics, and held-out model benchmark comparisons.
- **Security-First Build (Aikido-Ready):**
  - Parameterized ClickHouse SQL, Pydantic v2 strict input validation, localhost-only CORS, HTTP security headers, zero hardcoded secrets, `0` npm vulnerabilities, and zero ruff `S` (Bandit) findings. See [SECURITY.md](./SECURITY.md).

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
| `backend/src/vektor/` | Pure-Python STS3215 serial bus, 7-DoF kinematics, safe arm/throw controller, offline YuNet vision, local Distil Labs SLM engine, ClickHouse client, and FastAPI server |
| `frontend/` | Brand-new **Vektor Studio** React + TypeScript + Three.js URDF digital twin, live wrist camera HUD, Distil Labs Benchmark Lab, and ClickHouse telemetry dashboard |
| `distil/` | Distil Labs dataset (`config.yaml`, `job_description.json`, `train.jsonl`, `test.jsonl`), run log (`run.md`), and benchmark report (`benchmark_report.json`) |
| `scripts/` | Dataset seed generator, ClickHouse schema init, LoRA-to-GGUF merge tool, offline 120-row benchmark harness, and unified local launcher |
| `assets/arm/` | 7-DoF arm URDF and STL mesh geometries |
| `SECURITY.md` | Security hardening & Aikido audit posture |
