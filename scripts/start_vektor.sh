#!/usr/bin/env bash
# Start Vektor complete local stack (ClickHouse + llama-server SLMs + FastAPI + UI).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "=== VEKTOR LOCAL OFFLINE STACK ==="

# 1. Ensure local ClickHouse container is running
if docker ps -a --format '{{.Names}}' | grep -qx vektor-clickhouse; then
  docker start vektor-clickhouse >/dev/null
else
  docker run -d --name vektor-clickhouse \
    -p 127.0.0.1:8123:8123 -p 127.0.0.1:9000:9000 \
    -e CLICKHOUSE_DB=vektor -e CLICKHOUSE_USER=vektor \
    -e CLICKHOUSE_PASSWORD=vektor_local_dev \
    -e CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1 \
    --restart unless-stopped \
    clickhouse/clickhouse-server:24.8-alpine >/dev/null
fi
echo "[ok] ClickHouse @ http://127.0.0.1:8123"

# 2. Start Distil Labs Fine-Tuned SLM (port 8081) if GGUF exists
TUNED_GGUF="$ROOT/models/slm/vektor-policy-0.8b-q8_0.gguf"
if [ -f "$TUNED_GGUF" ] && ! curl -sf http://127.0.0.1:8081/health >/dev/null 2>&1; then
  nohup llama-server -m "$TUNED_GGUF" --host 127.0.0.1 --port 8081 \
    --jinja --chat-template-kwargs '{"enable_thinking": false}' \
    --ctx-size 2048 --parallel 2 >/tmp/vektor-slm-tuned.log 2>&1 &
  echo "[ok] Starting Distil Fine-Tuned SLM @ http://127.0.0.1:8081"
fi

# 3. Start Base Untrained SLM (port 8082) for live side-by-side comparison
BASE_GGUF="$ROOT/models/slm/qwen3.5-0.8b-base-q8_0.gguf"
if [ -f "$BASE_GGUF" ] && ! curl -sf http://127.0.0.1:8082/health >/dev/null 2>&1; then
  nohup llama-server -m "$BASE_GGUF" --host 127.0.0.1 --port 8082 \
    --jinja --chat-template-kwargs '{"enable_thinking": false}' \
    --ctx-size 2048 --parallel 2 >/tmp/vektor-slm-base.log 2>&1 &
  echo "[ok] Starting Base Untrained SLM @ http://127.0.0.1:8082"
fi

echo "[ok] Launching Vektor Studio Server @ http://127.0.0.1:8780"
cd "$ROOT/backend"
exec .venv/bin/vektor "$@"
