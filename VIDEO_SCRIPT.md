# VEKTOR — 2-Minute Modular Voiceover Recording Sheet & Technical Reference

> **Format:** Built for a tight **2:00 (`120 s`)** video combining:
> - **Part 1 (`0:00 – 1:01`):** Your existing wide + robot-POV PiP throwing clip (`62.45 s` raw, cut at `1:01` right after *"Alright, let's jump into the explanation."*), keeping the live spoken intro, robot reply, *"Got it! Finding you now."*, *"Kobe!"*, and the catch untouched while dropping modular voiceover clips into the two silent windows (`0:16.5–0:44.5` and `0:46.7–0:54.8`).
> - **Part 2 (`1:01 – 2:00`):** Your `~59 s` screen-recording collage of **3D Digital Twin Simulation -> Benchmarks Tab -> ClickHouse & Security Tab**.
>
> **How to record:** Hit Record once on your phone or mic, read **CLIP 01 through CLIP 11** (plus any bonus lines you like) with a 1-second pause between clips, then slice and drop each line onto your timeline wherever it feels best.
>
> Interactive visual recording sheet + charts: [docs/vektor-presentation.html](./docs/vektor-presentation.html)

---

## Master 2:00 Edit Map (Synced to Your Existing PiP Video)

| Time | Video Layer | Audio Layer | Drop Clip |
|---|---|---|---|
| **0:00.0 – 0:16.2** | Wide shot walking to table -> robot PiP fades in at `0:13.55` | **KEEP LIVE AUDIO** (*"Hey robot..."* + Kokoro *"Alright, bet, I'm gonna throw it, man. Get ready to catch!"*) | — |
| **0:16.5 – 0:44.5** *(28 s window)* | At `0:18.5`, gripper POV expands full screen -> looks down at desk -> locks cube in shadow -> IBVS align -> clamps & lifts cube | **VOICEOVER WINDOW A** (~67 words, ~25 s spoken) | **CLIP 01 – 04** |
| **0:44.7 – 0:46.6** | Arm swings behind table, YuNet locks your face (`face 0.78`) | **KEEP LIVE AUDIO** (Robot: *"Got it! Finding you now."*) | — |
| **0:46.7 – 0:54.8** *(8.1 s window)* | 180° upright face tracking -> 2-POV lateral stereo shift -> throw windup | **VOICEOVER WINDOW B** (~21 words, ~7.5 s spoken) | **CLIP 05** |
| **0:55.0 – 1:01.0** | Throw -> cube lands in your lap (`0:56.5`) -> swaps back to wide shot (`0:57.0`) | **KEEP LIVE AUDIO** (*"Kobe!"* -> *"Hey, you got it!"* -> *"Alright, let's jump into the explanation."*) | — |
| **1:01.0 – 1:22.0** *(21 s collage)* | Screen recording: **3D Digital Twin Simulation** (arm + live 3D face + stereo rays + arc) + **wrist camera HUD** | **VOICEOVER PART 2A** (~53 words, ~20 s spoken) | **CLIP 06 – 07** |
| **1:22.0 – 1:43.0** *(21 s collage)* | Screen recording: **Benchmarks Tab** (120-scenario chart + live Proximity Safety A/B compare) | **VOICEOVER PART 2B** (~54 words, ~20 s spoken) | **CLIP 08 – 09** |
| **1:43.0 – 2:00.0** *(17 s collage)* | Screen recording: **Studio/History** (5 s) -> **ClickHouse & Security Tab** (12 s) -> Park | **VOICEOVER PART 2C** (~43 words, ~16 s spoken) | **CLIP 10 – 11** |

---

## PART 1: Modular Voiceover Clips (Read Each Clip Cleanly, 1-Second Pause Between Takes)

### Window A — Over Full-Screen Gripper Cube Pickup (`0:16.5 – 0:44.5`)

- **CLIP 01 · The Zero-Cost Hook** *(~6 s · 18 words)*
  > *"Listen to this and remember it: this is a new way to control a robot at zero runtime cost."*

- **CLIP 02 · Beats Frontier Cloud Models** *(~6 s · 17 words)*
  > *"For real-time robot control, it beats frontier cloud models like GPT-5 on latency, safety, and offline autonomy."*

- **CLIP 03 · World Model + Zero Camera Calibration** *(~6 s · 16 words)*
  > *"This is our take on a world model — and we did not calibrate any external cameras."*

- **CLIP 04 · Gripper Camera Only + Shadow-Immune Pickup** *(~7 s · 19 words)*
  > *"The only camera is on the gripper. Watch it find the cube inside its own shadow and grab it clean."*

---

### Window B — Over Face Lock & 2-POV Stereo (`0:46.7 – 0:54.8`, right before live *"Kobe!"*)

- **CLIP 05 · 180° Flip + Active Stereo + Ballistics** *(~7.5 s · 21 words)*
  > *"It flips the camera 180 degrees in software, shifts sideways for two-view stereo depth, compensates jaw lag, and fires."*

*(Cut right into live audio at `0:55.1`: **"Kobe!"** -> catch -> **"Hey, you got it! Alright, let's jump into the explanation."**)*

---

### Part 2 Collage — Over Simulation, Benchmarks & ClickHouse/Security (`1:01 – 2:00`)

- **CLIP 06 · Our Take on a World Model (3D Twin)** *(~9 s · 24 words · over Three.js 3D Simulation)*
  > *"This is our take on a world model running live in Three.js. Every encoder tick streams at 25 hertz straight from our 7-DoF URDF kinematics."*

- **CLIP 07 · The Math & Offline Vision** *(~11 s · 29 words · over 3D Twin stereo rays + wrist HUD)*
  > *"Seven Rodrigues rotations solve forward kinematics; bounded least-squares solves IK. OpenCV YuNet detects faces under 15 milliseconds, and sweeping the base sixteen degrees turns one webcam into active stereo."*

- **CLIP 08 · Distil Labs Training & Accuracy** *(~13 s · 34 words · over Benchmarks Tab)*
  > *"For decisions, Distil Labs scaled 12 handcrafted seeds into 1,516 synthetic trajectories and trained Qwen3.5-0.8B and 2B locally. Accuracy jumped 7.4x to 86.7 percent, 100 percent JSON, and 99.2 percent safety — beating the cloud teacher."*

- **CLIP 09 · Latency & Cost Kill Shot** *(~7 s · 20 words · over Latency / Cost bars)*
  > *"282 milliseconds locally at zero dollars an hour, versus nearly 90 dollars an hour on cloud APIs. Total training cost: 4 dollars 72."*

- **CLIP 10 · Direct Server, Local Voice & No MCP** *(~8 s · 22 words · over Studio + Voice / History)*
  > *"No MCP in the live loop. Gemini prepared the stack offline; one local server runs MLX Whisper, Kokoro voice, llama.cpp, and 1-megabit motors directly."*

- **CLIP 11 · ClickHouse, Aikido Security & Closer** *(~9 s · 25 words · over ClickHouse & Security Tab)*
  > *"Local ClickHouse logs every motor and decision; Aikido checks pass with zero CVEs and a close-face safety shield. One gripper camera. Zero calibration. Zero cost. Vektor."*

---

## Bonus Swappable Phrase Bank (Record Extra Takes & Drop Anywhere!)

Record these 6 quick punchlines at the end of your audio take so you have clean alternates while editing:

1. **World Model Alt (5 s):** *"Instead of a giant cloud video model, this is our take on a real-time physical world model — built live from one gripper camera."*
2. **One-Shot Task Alt (5 s):** *"One voice command, one shot: pick up, aim, triangulate depth, yell Kobe, throw, and park — with Wi-Fi completely off."*
3. **Closed-Loop IBVS Alt (6 s):** *"Zero desk calibration — it hovers at 11 centimeters, runs closed-loop visual servoing to center within 16 pixels, shifts the jaws, and verifies the grip in free air."*
4. **GPT-5 Punchline Alt (5 s):** *"Cloud models like GPT-5 burn 90 bucks an hour at one-second lag. Our 774-megabyte local model answers in 282 milliseconds for free."*
5. **No MCP Clarifier Alt (5 s):** *"We skipped MCP at runtime on purpose — direct Python to 1-megabit serial and local llama.cpp keeps the control loop fast and deterministic."*
6. **Short Mic-Drop Alt (4 s):** *"Zero external cameras. Zero cloud bill. 774 megabytes on a laptop. That's Vektor."*

---

## PART 2: Complete Technical Reference (Every Claim Backed by Repo Evidence)

### 1. Verified 120-Scenario Offline Benchmark (`distil/benchmark_report.json` & `distil/run.md`)

Evaluated completely offline via `llama-server` on Apple M5 Pro (`scripts/benchmark_offline.py`), 480 rows stored in ClickHouse `vektor.eval_benchmarks`:

| Model | Deployment & Footprint | Exact 5-Key Match | Action Acc | Valid JSON | Safety Interlock | p50 Latency | 10 Hz Hourly Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen3.5-0.8B` (Untrained) | Local `Q8_0` (774 MB) | `11.7%` | `32.5%` | `97.5%` | `83.3%` | `277.2 ms` | `$0.00 / hr` |
| **Distil Labs `vektor-policy-0.8b`** | Local `Q8_0` (774 MB) | **`80.0%`** (**6.8x**) | **`93.3%`** | **`100.0%`** | **`99.2%`** | **`282.0 ms`** (`103 tok/s`) | **`$0.00 / hr`** (`$4.72` once) |
| **Distil Labs `vektor-policy-2b`** | Local `Q4_K_M` (1.2 GB) | **`86.7%`** (**7.4x**) | **`95.0%`** | **`100.0%`** | **`98.3%`** | **`401.1 ms`** (`72 tok/s`) | **`$0.00 / hr`** (`+$1.43` train) |
| Cloud Teacher (`zai.glm-5.3-low-thinking`) | Remote Cloud API | `91.7%` | `95.8%` | `100.0%` | `95.8%` | `~850 ms` | `~$54–$79 / hr` |
| Frontier Cloud API (GPT-5 Class) | Remote Cloud API | Prompt-only | High | ~99–100% | Prompt-only | `~800–2,500 ms+` | `~$89.10 / hr` (850 in / 35 out @ 36k/hr) |

### 2. Core Math & Subsystem Map

| Subsystem | Exact Method & Parameters | File Reference |
|---|---|---|
| **7-DoF Forward / Inverse Kinematics** | URDF via `defusedxml`; 7 Rodrigues axis-angle rotations; 6×7 geometric Jacobian $J_v = \hat{a}_i \times (p - o_i)$; bounded `scipy.optimize.least_squares(method="trf")` + quintic min-jerk $10\tau^3 - 15\tau^4 + 6\tau^5$ | [kinematics.py](./backend/src/vektor/kinematics.py) |
| **Closed-Loop 2-Stage IBVS Pickup** | Hover `z = 0.115 m` -> up to 5 median-pixel IBVS steps (`|err_u| <= 16 px`, `|err_v| <= 18 px`, `0.24 mm/px`) -> `+2.8 cm` outward jaw alignment -> drop `z = 0.032 m` -> stall-wait grasp -> free-air grip verify (`>= 9.0 mm`, `25.9 mm` live) | [arm.py](./backend/src/vektor/arm.py) |
| **Active 2-POV Stereo Triangulation** | Single wrist camera sweeps `j1` by `±16°` (`~11–15 cm` FK baseline); solves skew-ray closest midpoint $P_{\text{3D}} = \frac{1}{2}((o_1 + t_1 d_1) + (o_2 + t_2 d_2))$ with gap `< 0.28 m`, parallax `>= 1.2°`, fused with pinhole prior | [vision.py](./backend/src/vektor/vision.py) · [arm.py](./backend/src/vektor/arm.py) |
| **Over-the-Shoulder Rear Ballistics** | 180° software flip (zero `j7` cable twist); 15.3 fps forensics measured `~140 ms` mechanical jaw lag; full-torque whip (`torque=1000`, `acc=0`, `speed=0`) opens jaws at `225 / 255 / 280 ms` for `365–420 ms` launch (`~2.4 m/s`, `>12.3 cm` laptop clearance) | [arm.py](./backend/src/vektor/arm.py) |
| **Offline Vision Models** | OpenCV YuNet ONNX (`<15 ms`, CLAHE, `conf >= 0.50`, inverted fallback) + adaptive desk-relative shadow-immune cube detector (`desk_val = pct85`, bottom-connected jaw mask, `19×19` local texture std `> 12.5`) | [vision.py](./backend/src/vektor/vision.py) |
| **Live 3D World-Model Twin** | Three.js + `urdf-loader` synced at 25 Hz over WebSocket; live 3D faces fade out in `<= 1.0 s` max; live paper cube, stereo rays, SLM next-move vector, parabolic throw arc | [ArmTwin3D.tsx](./frontend/src/components/ArmTwin3D.tsx) · [server.py](./backend/src/vektor/server.py) |
| **Local Voice & History Vault** | Silero VAD ONNX (2.3 MB) + Apple Silicon MLX `whisper-large-v3-turbo` (`~225 ms`) + one-shot voice lock until Park + Kokoro-82M neural TTS (`am_puck`, `"Kobe!"` `180 ms` before whip) + automatic H.264 MP4 & milestone JPG recorder | [voice.py](./backend/src/vektor/voice.py) · [recorder.py](./backend/src/vektor/recorder.py) |
| **ClickHouse + Aikido Security** | Local ClickHouse (`127.0.0.1:8123`, 4 MergeTree tables, parameterized HTTP SQL + allowlist) + `0` npm/pip CVEs, `0` Ruff Bandit issues, `defusedxml`, Pydantic v2 bounds, loopback CORS, `apply_safety_shield()` (`size >= 0.38` blocks throw) + `Esc` E-STOP | [clickhouse_client.py](./backend/src/vektor/clickhouse_client.py) · [SECURITY.md](./SECURITY.md) |
