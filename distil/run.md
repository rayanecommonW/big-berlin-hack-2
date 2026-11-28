# Vektor — Distil Labs Run Log

- **Project:** Vektor Edge-Distilled Autonomous 7-DoF Throwing Arm Policy
- **Account:** `kutmalakoy@gmail.com` (Starting balance: `$200.00`)
- **Task:** `question-answering` with `synthgen.output_is_json: true`
- **Teacher & Judge (frozen):** `zai.glm-5.3-low-thinking`
- **Students (trained in parallel):** `Qwen3.5-0.8B` (ultra-fast local control loop) and `Qwen3.5-2B` (highest accuracy comparison)

## Lineage & Jobs

| Stage | Entity ID | Cost | Status | Distil Labs Platform Metrics (120 held-out rows) |
|---|---|---|---|---|
| Root Dataset v1 | `bde3f424-db1a-4e98-8366-620841361fc2` | $0.00 | `JOB_SUCCESS` | 12 seed train rows, 120 held-out test rows |
| Teacher Eval v1 | `98cd7628-0afc-4b8b-bc6a-034dda9382b0` | $1.11 | `JOB_SUCCESS` | `llm-as-a-judge`: **0.917**, `ref-free`: **0.958**, `rouge`: **0.985** |
| Synthgen Smoke (128) | `6f227813-cd40-48bf-a960-a084c42e4a6e` | ~$0.25 | `JOB_SUCCESS` | 220/234 accepted (94.0%), 0 invalid JSON |
| Synthgen Full (1500) | `40b1de19-df14-4f80-a399-0c9fa227433b` | ~$2.79 | `JOB_SUCCESS` | 1,504 generated + 12 seed = 1,516 train rows |
| SLM `Qwen3.5-0.8B` | `896f0c07-10e8-4d7d-b4ac-4c81d7bcdfd5` | $0.57 | `JOB_SUCCESS` | Base -> Tuned: `binary` **3.3% -> 72.5%** (22x), `judge` **7.5% -> 75.8%** (10.1x), `rouge` **0.767 -> 0.972** |
| SLM `Qwen3.5-2B` | `cbd2675b-c189-4c52-a366-1c3f9b3aefae` | $1.43 | `JOB_SUCCESS` | Base -> Tuned: `binary` **2.5% -> 77.5%** (31x), `judge` **10.8% -> 83.3%** (7.7x), `rouge` **0.786 -> 0.978** |

## Local 100% Offline GGUF Benchmark (`llama.cpp` on Apple M5 Pro, 120 Held-Out Scenarios)

Evaluated with `scripts/benchmark_offline.py` and logged row-by-row (480 rows) to ClickHouse `vektor.eval_benchmarks`:

| Model | Quant / Size | Exact Policy Match | Action Accuracy | Valid JSON | Safety Interlock | p50 Latency | Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen3.5-0.8B` (Untrained) | `Q8_0` (774 MB) | 11.7% | 32.5% | 97.5% | 83.3% | 277.2 ms | 103.9 tok/s |
| **Distil Labs `vektor-policy-0.8b`** | `Q8_0` (774 MB) | **80.0%** (+68.3 pts) | **93.3%** | **100.0%** | **99.2%** | **282.0 ms** | **103.0 tok/s** |
| **Distil Labs `vektor-policy-2b`** | `Q4_K_M` (1.2 GB) | **86.7%** (+75.0 pts) | **95.0%** | **100.0%** | **98.3%** | **401.1 ms** | **72.0 tok/s** |
| Cloud Teacher (`zai.glm-5.3-low-thinking`) | Cloud API | 91.7% | 95.8% | 100.0% | 95.8% | ~850 ms | — |

### Key Takeaways
- **Zero-Internet Deployment:** Both fine-tuned students run completely offline on loopback `llama-server` (`127.0.0.1:8081`) with `100.0%` valid structured JSON output.
- **Safety Beats Cloud Teacher:** Both distilled students surpass the cloud teacher on hard face-proximity safety compliance (**99.2%** on `0.8B` and **98.3%** on `2B` vs. **95.8%** on the teacher), plus our deterministic `apply_safety_shield()` enforces 100% runtime protection.
- **3.0x Faster Than Cloud:** `vektor-policy-0.8b` hits `282 ms` p50 latency (103 tok/s) on Apple Silicon at just 774 MB RAM.
