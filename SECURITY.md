# Security Posture & Aikido Audit Checklist — Vektor

Vektor is engineered from day one with defense-in-depth for both **software supply-chain security** (Aikido-ready) and **physical robotics safety**.

## 1. Zero Static Secrets & Strict Environment Isolation
- All service credentials and endpoints are read from environment variables (`.env` is gitignored; only `.env.example` is tracked).
- Because policy inference (`llama-server` on `127.0.0.1:8081`), vision (OpenCV YuNet ONNX), voice (MLX Whisper Large v3 Turbo + Silero VAD + Kokoro-82M TTS), and telemetry (ClickHouse on `127.0.0.1:8123`) run **100% offline on loopback**, zero cloud API keys or external network egress are needed at runtime.

## 2. SQL Injection Prevention (ClickHouse)
- Every dynamic ClickHouse query in `backend/src/vektor/clickhouse_client.py` uses **ClickHouse HTTP parameterized queries** (`{param:Type}` + `param_*` query bindings).
- Insert table targets are validated against an explicit static allowlist (`inference_telemetry`, `joint_telemetry`, `throw_events`, `eval_benchmarks`).

## 3. Input Validation & HTTP Hardening
- Every FastAPI POST route validates input payloads using strict **Pydantic v2 models** with explicit enum allowlists (`Literal[...]`), numeric range bounds (`ge`, `le`), and string length limits (`max_length`).
- Strict localhost-only CORS policy (no wildcard `*` origins, `allow_credentials=False`).
- Security response headers enforced on every HTTP response via middleware:
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Permissions-Policy: camera=(), microphone=(self), geolocation=()`

## 4. Safe Subprocess & Dependency Hygiene
- Zero `eval()`, zero `exec()`, zero `subprocess(..., shell=True)`, zero `dangerouslySetInnerHTML` in React.
- Direct pure-Python Feetech STS3215 serial driver replaces opaque third-party native binaries.
- `npm audit --audit-level=moderate` reports **0 vulnerabilities** on the frontend dependency tree.

## 5. Physical AI Guardrail Shield (Defense-in-Depth)
- Even though our Distil Labs fine-tuned SLM enforces safety rules directly in weights, `apply_safety_shield()` in `backend/src/vektor/slm_engine.py` independently validates:
  1. Strict JSON schema & allowed enum values (malformed output defaults to `hold_safety`).
  2. Hard face-proximity interlock (`size >= 0.38` blocks any `throw` action).
  3. Hard servo pan `[-75°, +75°]`, tilt `[-30°, +30°]`, and per-servo tick limit clamping inside `STS3215SerialBus`.
  4. High-clearance 7-DoF trajectory validation (`z > 0.12 m` above desk & laptop) + instant `Esc` / E-STOP hardware halt.
