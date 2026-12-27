# ==============================================================================
# Dockerfile — Portail Souverain GabonLLM (FastAPI + Interface Web + RAG Hybride)
# ==============================================================================
FROM python:3.11-slim

LABEL maintainer="GabonLLM Bitirme Projesi"
LABEL description="GabonLLM v1.2 — API REST, RAG Hybride ChromaDB + BM25 & Portail Institutionnel"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Dépendances système minimales pour ChromaDB et Torch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Installer PyTorch CPU léger puis les dépendances applicatives
COPY requirements-app.txt /app/requirements-app.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r /app/requirements-app.txt

# Pré-télécharger l'encodeur multilingue e5-small (384d) pour un démarrage hors-ligne immédiat
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

# Copier le code applicatif, le moteur RAG, l'ingéreur JSON et les données de référence
COPY app/ /app/app/
COPY rag/ /app/rag/
COPY json_ingest/ /app/json_ingest/
COPY evaluation/benchmark_summary.json /app/evaluation/benchmark_summary.json
COPY reports/figures/ /app/reports/figures/
COPY all_species.json all_facts.json /app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
