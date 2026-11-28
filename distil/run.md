# Vektor — Distil Labs Run Log

- **Project:** Vektor Edge-Distilled Autonomous 7-DoF Throwing Arm Policy
- **Account:** `kutmalakoy@gmail.com` (Starting balance: `$200.00`)
- **Task:** `question-answering` with `synthgen.output_is_json: true`
- **Teacher & Judge (frozen):** `zai.glm-5.3-low-thinking`
- **Students (trained in parallel):** `Qwen3.5-0.8B` (ultra-fast 25+ Hz on M5 Pro) and `Qwen3.5-2B` (comparison)

## Lineage & Jobs

| Stage | Entity ID | Cost | Status | Score / Notes |
|---|---|---|---|---|
| Root Dataset v1 | `bde3f424-db1a-4e98-8366-620841361fc2` | $0.00 | `JOB_SUCCESS` | 12 seed train rows, 120 held-out test rows |
| Teacher Eval v1 | `98cd7628-0afc-4b8b-bc6a-034dda9382b0` | $1.11 | `JOB_SUCCESS` | `llm-as-a-judge`: **0.917**, `ref-free`: **0.958**, `rouge`: **0.985** |
| Synthgen Smoke (128) | `6f227813-cd40-48bf-a960-a084c42e4a6e` | ~$0.25 | `JOB_SUCCESS` | 220/234 accepted (94.0%), 0 invalid JSON |
| Synthgen Full (1500) | `40b1de19-df14-4f80-a399-0c9fa227433b` | ~$2.79 | `JOB_SUCCESS` | 1,504 generated + 12 seed = 1,516 train rows |
| SLM `Qwen3.5-0.8B` | `896f0c07-10e8-4d7d-b4ac-4c81d7bcdfd5` | $0.57 | Running | https://app.distillabs.ai/slms/896f0c07-10e8-4d7d-b4ac-4c81d7bcdfd5 |
| SLM `Qwen3.5-2B` | `cbd2675b-c189-4c52-a366-1c3f9b3aefae` | $1.43 | Running | https://app.distillabs.ai/slms/cbd2675b-c189-4c52-a366-1c3f9b3aefae |
