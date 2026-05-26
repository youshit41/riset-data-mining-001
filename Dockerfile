# Dockerfile untuk HuggingFace Spaces (Docker SDK)
# Menjalankan FastAPI (internal port 8000) + Streamlit (public port 7860) dalam satu container.

FROM python:3.12-slim

WORKDIR /app

# System deps minimal — torch CPU wheel sudah self-contained
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps. PyTorch CPU dari index resmi (ukuran lebih kecil dari default).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy hanya file yang dibutuhkan untuk serving (bukan notebooks, raw data, dvc, dll)
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY data/processed/_metadata.json data/processed/_metadata.json
COPY models/final_ft_transformer.pt models/final_ft_transformer.pt
COPY models/final_num_scaler.joblib models/final_num_scaler.joblib
COPY models/final_cat_encoder.joblib models/final_cat_encoder.joblib
COPY models/final_info.json models/final_info.json
COPY start.sh ./start.sh

# HF Spaces dijalankan sebagai user 'user' (UID 1000) — beri akses tulis untuk Streamlit cache
RUN chmod +x start.sh \
    && mkdir -p /home/user/.streamlit /home/user/.cache \
    && chown -R 1000:1000 /home/user /app

USER 1000
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app \
    API_URL=http://127.0.0.1:8000 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

# Health-check sederhana — fail kalau Streamlit tidak respond
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/_stcore/health || exit 1

CMD ["./start.sh"]
