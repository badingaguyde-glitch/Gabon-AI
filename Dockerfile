# ==============================================================================
# GabonLLM — image de l'API et de l'interface web
# ==============================================================================
# Cette image contient l'API FastAPI, l'interface web et le moteur RAG.
# Elle NE contient PAS le modèle de langue : celui-ci est servi séparément
# (Ollama, vLLM ou un point de terminaison distant) et joint par la variable
# GABONLLM_MODEL. Ce découplage est délibéré — embarquer 4,5 Go de poids GGUF
# dans l'image rendrait chaque reconstruction interminable et le dépôt
# inexploitable.
#
# Construction en deux étapes : la couche des dépendances est mise en cache
# séparément du code, de sorte qu'une modification de l'API ne réinstalle pas
# torch ni chromadb.
# ==============================================================================

# ---------- Étape 1 : dépendances ----------
FROM python:3.11-slim AS deps

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /install

# build-essential est requis par certaines roues de chromadb ; il reste dans
# cette étape et n'alourdit pas l'image finale.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl \
 && rm -rf /var/lib/apt/lists/*

COPY app/requirements-app.txt ./app/requirements-app.txt
COPY rag/requirements-rag.txt ./rag/requirements-rag.txt

RUN pip install --prefix=/install/deps -r app/requirements-app.txt


# ---------- Étape 2 : image d'exécution ----------
FROM python:3.11-slim

LABEL org.opencontainers.image.title="GabonLLM API" \
      org.opencontainers.image.description="API et interface du modèle de langue spécialisé sur la République Gabonaise" \
      org.opencontainers.image.licenses="CC-BY-4.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    GABONLLM_MODEL=ollama:gabonllm \
    OLLAMA_URL=http://ollama:11434

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 gabon

COPY --from=deps /install/deps /usr/local

WORKDIR /srv/gabonllm

# Le code applicatif et le moteur RAG.
COPY app/            ./app/
COPY rag/            ./rag/
COPY evaluation/     ./evaluation/

# Les bases de connaissances interrogées directement par l'API.
COPY all_species.json all_laws.json all_facts.json ./
COPY metadata/       ./metadata/

# datasets/ et rag/index/ sont volumineux : ils sont montés en volume
# (voir docker-compose.yml) plutôt que copiés dans l'image.

RUN mkdir -p rag/index datasets training/data && chown -R gabon:gabon /srv/gabonllm

USER gabon

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
