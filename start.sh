#!/bin/bash
# Launcher untuk HuggingFace Spaces:
#  - FastAPI (uvicorn) di 127.0.0.1:8000 (internal saja)
#  - Streamlit di 0.0.0.0:7860 (port yang di-expose ke HF Space)
# Kalau salah satu proses mati, container ikut keluar supaya HF restart Space.

set -euo pipefail

echo "Starting FastAPI on internal port 8000..."
uvicorn api.main:app --host 127.0.0.1 --port 8000 --log-level info &
API_PID=$!

# Tunggu API siap menerima request (max 30 detik)
for i in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:8000/ > /dev/null 2>&1; then
        echo "FastAPI ready."
        break
    fi
    sleep 1
    if [ "$i" -eq 30 ]; then
        echo "FastAPI failed to start in 30s" >&2
        kill -TERM "$API_PID" 2>/dev/null || true
        exit 1
    fi
done

echo "Starting Streamlit on public port 7860..."
streamlit run app/streamlit_app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.fileWatcherType none \
    --browser.gatherUsageStats false &
STREAMLIT_PID=$!

# Tunggu proses; kalau salah satu mati, hentikan yang lain
wait -n "$API_PID" "$STREAMLIT_PID"
EXIT_CODE=$?
echo "One service exited with code $EXIT_CODE. Shutting down the other."
kill -TERM "$API_PID" "$STREAMLIT_PID" 2>/dev/null || true
exit "$EXIT_CODE"
