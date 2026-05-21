# ── StrokeGuard AI — Dockerfile ───────────────────────────────────────
# Build:  docker build -t strokeguard .
# Run:    docker run -p 8501:8501 --env-file .env strokeguard

FROM python:3.11-slim

# System deps for LightGBM / XGBoost native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Streamlit config (theme already in .streamlit/config.toml)
ENV PYTHONUNBUFFERED=1
EXPOSE 8501

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
