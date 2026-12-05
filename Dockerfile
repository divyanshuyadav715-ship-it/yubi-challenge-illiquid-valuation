FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by XGBoost's OpenMP runtime
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Use official CPU-only XGBoost wheel (5.6 MB vs 468 MB CUDA/NCCL bundle) for fast, reproducible container builds
RUN python -c "open('/tmp/reqs.txt', 'w').write(open('requirements.txt').read().replace('xgboost==', 'xgboost-cpu=='))" && \
    pip install --no-cache-dir -r /tmp/reqs.txt && \
    rm -f /tmp/reqs.txt

COPY pyproject.toml Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY artifacts/.gitkeep ./artifacts/.gitkeep

EXPOSE 8000 8501

CMD ["python", "-m", "src.evaluation.run_pipeline"]
