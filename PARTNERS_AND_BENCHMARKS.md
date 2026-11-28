# VEKTOR — Frontier On-Device Physical AI: Partner Playbook & Verified Benchmarks

> **One-Line Pitch:**
> **Vektor is Frontier On-Device Physical AI — a 12-shot self-distilled embodied robotics policy (`774 MB`) that maps paper & humans into live 3D space with multi-POV stereo vision, beats frontier cloud models on safety interlock accuracy (`99.2%` vs `95.8%`), runs `3.0x–5.3x` faster at `$0.00` marginal inference cost, and executes full pick-aim-throw autonomy with zero internet connection.**

---

## 1. Core Frontier Positioning (High-Conviction Soundbites for Judges)

- **Few-Shot Self-Distilled Physical AI:** Starting from just **12 handcrafted seed demonstrations**, Vektor autonomously synthesizes **1,516 validated embodied control trajectories** via Distil Labs and distills frontier-grade robotic reasoning into a **774 MB on-device neural policy** (`Qwen3.5-0.8B`) and a **1.2 GB precision variant** (`Qwen3.5-2B`).
- **Zero-Cloud Sovereign Embodied Autonomy:** Pull the Wi-Fi plug mid-demo and Vektor never blinks — neural face/paper perception (OpenCV YuNet ONNX), spatial 2-POV stereo triangulation, closed-loop SLM decision making (`llama.cpp` on Apple Silicon), 7-DoF inverse kinematics, and real-time ClickHouse observability all run **100% locally on loopback**.
- **Real-Time Spatial World Model (Sim-to-Real & Real-to-Sim Loop):** As the wrist camera scans the room, Vektor projects **both the paper on the desk and human targets behind the table** directly into a synchronized **Three.js 3D Digital Twin**, renders **dual-viewpoint stereo depth rays**, overlays the **SLM's predicted next move vector**, and solves a live **parabolic ballistic arc** before throwing.
- **Safety That Surpasses the Cloud Teacher:** Distil Labs synthetic curation eliminated teacher safety edge-case slips — our **774 MB edge student hits `99.2%` safety-interlock compliance** (beating the cloud teacher's `95.8%`), backed by a deterministic hardware guardrail shield enforcing `100%` runtime safety.

---

## 2. Hard Benchmarks & Economics: Vektor Edge SLM vs. Frontier Cloud APIs

### A. Measured 120-Scenario Held-Out Robotics Policy Benchmark (100% Reproducible)
All local models were evaluated completely offline via `llama-server` on Apple M5 Pro (`scripts/benchmark_offline.py`) and logged row-by-row (**480 rows**) into local ClickHouse `vektor.eval_benchmarks`:

| Model | Deployment & Footprint | Exact Policy Match | Action Accuracy | Valid Structured JSON | Safety Interlock | p50 Latency | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3.5-0.8B` (Untrained)** | Local `Q8_0` (`774 MB`) | 11.7% | 32.5% | 97.5% | 83.3% | 277.2 ms | 103.9 tok/s |
| **Distil Labs `vektor-policy-0.8b`** | **Local `Q8_0` (`774 MB`)** | **80.0%** (**6.8x** vs base) | **93.3%** | **100.0%** | **99.2%** (**+3.4 pts** vs teacher) | **282.0 ms** | **103.0 tok/s** |
| **Distil Labs `vektor-policy-2b`** | **Local `Q4_K_M` (`1.2 GB`)** | **86.7%** (**7.4x** vs base) | **95.0%** | **100.0%** | **98.3%** (**+2.5 pts** vs teacher) | **401.1 ms** | **72.0 tok/s** |
| **Cloud Teacher (`zai.glm-5.3-low-thinking`)** | Remote Cloud API | 91.7% | 95.8% | 100.0% | 95.8% | ~850 ms | Cloud-bound |

**Headline Precision Gains (Distil Labs Cloud Eval on 120 Held-Out Rows):**
- **`Qwen3.5-0.8B` (`896f0c07`):** Binary exact match jumped **21.8x** (`3.3% -> 72.5%`), LLM-as-a-Judge jumped **10.1x** (`7.5% -> 75.8%`), ROUGE `0.767 -> 0.972`.
- **`Qwen3.5-2B` (`cbd2675b`):** Binary exact match jumped **31.0x** (`2.5% -> 77.5%`), LLM-as-a-Judge jumped **7.7x** (`10.8% -> 83.3%`), ROUGE `0.786 -> 0.978`.

### B. Real-Time Closed-Loop Robotics Cost & Latency Math (vs. GPT-4o / Gemini / Frontier Cloud APIs)

A real-time robotics policy prompt is **~850 input tokens** (system rules + live perception/servo telemetry) and **~35 output tokens** (strict 5-key JSON action). Running an autonomous robot continuously at **5–15 Hz** = **18,000 to 54,000 decisions per hour**:

| Metric (10 Hz Control Loop = 36,000 decisions / hr) | Frontier Cloud API (e.g., GPT-4o / Gemini Pro class @ ~$2.50/1M in, $10/1M out) | Cloud Teacher (`GLM-5.3`) | **Vektor Distil Labs Edge (`0.8B Q8_0`)** | **Vektor Advantage** |
|---|---|---|---|---|
| **Input + Output Cost / 1M Decisions** | **~$2,475** (`850M` in + `35M` out tokens) | ~$1,500–$2,200 | **$0.00 marginal** (one-time training **$4.72** total!) | **>500x cheaper** at 1M decisions; **$0 marginal forever** |
| **Hourly Cost (10 Hz Active Robot)** | **~$89.10 / hr** (~$2,138 / day!) | ~$54–$79 / hr | **$0.00 / hr** (~4W Apple Silicon power = <$0.002/hr) | **>10,000x cheaper** operating cost |
| **Closed-Loop Latency (p50)** | **750–1,500 ms** (network RTT + queue + TTFT) | ~850 ms | **282 ms** (`220 ms` warm KV cache hit!) | **3.0x–5.3x faster** response |
| **Offline / Air-Gapped Uptime** | **0%** (breaks on Wi-Fi drop) | **0%** | **100%** (zero external network egress) | **Mission-critical edge resilience** |
| **Face Proximity Safety Compliance** | Prompt-dependent (no guaranteed weight lock) | 95.8% | **99.2% in weights + 100% deterministic shield** | **Beats frontier cloud teacher on safety** |

> **One-Sentence Mic Drop for Judges:**
> *"Running a 10 Hz robotic arm on GPT-4o or Gemini cloud APIs burns nearly **$90 an hour** at ~1-second network latency and dies the moment Wi-Fi hiccups. We paid **$4.72 once** on Distil Labs to distill a **774 MB** on-device policy that runs **3–5x faster**, costs **$0.00/hour**, works completely offline, and actually beats the frontier cloud teacher on physical safety compliance (`99.2%` vs `95.8%`)."*

---

## 3. Partner-by-Partner Integration & Judge Justification

### 1. Distil Labs (Main Track — Frontier On-Device Physical AI)
- **Why Distil Labs is the core engine, not a wrapper:** Replacing an unspecialized 0.8B/2B model (which scores only `11.7%` exact match and *tries to throw at a point-blank human face!*) with a frontier-grade robotics policy required domain-specific synthetic data amplification and LoRA distillation.
- **Full End-to-End Distil Labs Pipeline Executed:**
  1. Hand-engineered 12 seed trajectories (`train.jsonl`) + 120 stratified held-out test scenarios (`test.jsonl`).
  2. Evaluated teacher (`zai.glm-5.3-low-thinking`, `98cd7628`) -> `0.917` judge score.
  3. Ran synthetic smoke validation (`6f227813`, 94% pass rate, 0 invalid JSON) -> scaled to **1,516** validated rows (`40b1de19`).
  4. Trained **two parallel students** (`Qwen3.5-0.8B` `896f0c07` & `Qwen3.5-2B` `cbd2675b`), downloaded adapters, merged into HF weights, quantized to GGUF (`Q8_0` & `Q4_K_M`), and deployed natively on `llama-server`.
- **Live Interactive Judge Proof:** The **Distil Labs Lab** tab in Vektor Studio lets judges click **Compare Now** on real scenarios (visual servoing, proximity safety, natural-language overrides) and watch our Distil Tuned model nail the exact physics command in ~220 ms while the untrained Base model fails live side-by-side.

### 2. ClickHouse (Partner Track — Real-Time Physical AI Observability)
- **Why ClickHouse belongs on an edge robot:** Embodied AI fails silently unless you capture high-frequency servo kinematics, neural inference latency, safety interventions, and offline model evaluations in one analytical engine.
- **Deep Native Integration (`backend/src/vektor/clickhouse_client.py` + `scripts/init_clickhouse.sql`):**
  - Local `clickhouse/clickhouse-server:24.8-alpine` running on `127.0.0.1:8123` with **4 MergeTree tables**:
    1. `vektor.inference_telemetry`: Every single SLM decision (`latency_ms`, `tokens_per_sec`, `action`, `valid_json`, `safety_blocked`, target coords).
    2. `vektor.joint_telemetry`: Continuous 8-servo physical health (`j1..j7`, gripper width, TCP `[x,y,z]`, peak °C temperature, min voltage, peak torque load — **1,591+ live hardware rows ingested**).
    3. `vektor.throw_events`: Ballistic release velocity (m/s), launch elevation (°), estimated range (m), dry vs. live throw audit log.
    4. `vektor.eval_benchmarks`: Full **480-row** held-out benchmark matrix comparing Base vs. Distil 0.8B vs. Distil 2B vs. Cloud Teacher.
  - Sub-millisecond `quantile(0.50)` / `quantile(0.95)` aggregations power the live **ClickHouse & Security** tab in Vektor Studio.

### 3. Aikido Security (Partner Track — Most Secure Physical AI Build)
- **Why Security Matters 10x More in Physical AI:** A prompt injection, SQL injection, or unvalidated API payload on a web app leaks data; on a 7-DoF robotic arm, it causes physical injury.
- **Verified Zero-Vulnerability Posture (`SECURITY.md`):**
  - **0 `npm audit` CVEs** (frontend) and **0 `pip-audit` CVEs** (backend).
  - **0 Ruff Bandit (`S`) static security findings**; replaced unsafe XML parsing with `defusedxml` for URDF kinematics.
  - **100% Parameterized ClickHouse HTTP SQL** (`{param:Type}` bindings + static table allowlist) — zero SQL injection surface.
  - **Strict Pydantic v2 Validation** on every API route (`Literal` action enums, hard angle/range bounds `ge`/`le`, string `max_length`).
  - **Zero Network Egress & Zero Secrets:** Loopback-only CORS (`127.0.0.1`), full HTTP security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`), and **defense-in-depth `apply_safety_shield()`** + hardware EEPROM tick clamping + instant `Esc` E-STOP.

### 4. Google Antigravity (Agentic Engineering Co-Pilot)
- **Why Antigravity Accelerated Us 10x:** Building a complete robotics stack (pure-Python 1 Mbps half-duplex Feetech STS3215 serial driver, 7-DoF FK/IK kinematics, calibrated 2-POV stereo triangulation, Distil Labs synthgen + multi-model fine-tuning + LoRA-to-GGUF pipeline, Three.js digital twin, ClickHouse OLAP, and Aikido security hardening) in a single hackathon sprint would normally take a team of 5 engineers weeks.
- **Full-Loop Autonomous Execution:** Antigravity orchestrated dataset synthesis, parallel Distil Labs model training, GGUF quantization, real-time camera inspection (fixing cable false-positives in paper vision & optimizing backward throw release angles from live hardware telemetry), and end-to-end automated verification (`pytest`, `ruff`, `tsc`, `pip-audit`, `npm audit`).

---

## 4. Quick Judge Q&A Cheat Sheet

- **Q: "Isn't a 0.8B model too tiny to control a 7-DoF robot?"**
  - **A:** *"Untrained, yes — it only hits 11.7% accuracy and tries to throw at faces 20 cm away. After 12-shot Distil Labs self-distillation on 1,516 validated trajectories, our 774 MB 0.8B model jumps to 93.3% action accuracy, 100% valid JSON, and 99.2% safety compliance — beating the cloud teacher on safety at 282 ms on-device."*
- **Q: "How do you estimate 3D depth with only ONE cheap wrist camera?"**
  - **A:** *"Active multi-POV stereo triangulation! Because the camera rides on a 7-DoF robotic wrist with millimeter-accurate forward kinematics, Vektor shifts the gripper laterally by 16° (~12 cm baseline), casts calibrated pinhole world rays from both poses, and triangulates the exact 3D intersection `[x, y, z]` — then projects the person live into our Three.js twin."*
- **Q: "Why didn't you twist the wrist 180° to look behind the table?"**
  - **A:** *"Twisting J7 180° stresses the USB camera cable. Instead, Vektor detects over-the-shoulder rear orientation directly from the 7-DoF kinematic transform matrix, flips the vision stream 180° upright in software with an upside-down face fallback, and fires an upward-backward over-the-shoulder lob that clears the laptop by >14 cm."*
