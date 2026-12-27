#!/usr/bin/env python3
"""
main.py — Serveur Backend FastAPI & Service d'Interface Web pour GabonLLM (Phase 4).

Expose :
- `GET  /`                     : Interface Web éditoriale GabonLLM (`app/ui/index.html`)
- `GET  /health`               : État complet (ChromaDB 8 648+ vecteurs, BM25, moteur LLM actif)
- `GET  /v1/categories`        : Les 17 catégories officielles du Gabon + compteurs en direct
- `POST /v1/chat`              : Dialogue avec GabonLLM (switch RAG, langue FR/EN/TR/bilingue, citations, garde-fou OOD)
- `POST /v1/translate`         : Traduction spécialisée domaine Gabon (préservation taxons latins & articles)
- `GET  /v1/species`           : Recherche et filtrage sur les 242 espèces du Gabon (UICN / CITES / Parcs)
- `GET  /v1/sources/{item_id}` : Consultation intégrale d'un passage ou document officiel cité
- `GET  /v1/benchmarks`        : Résultats expérimentaux officiels (CPT -24.55% + comparatif des 4 modèles)
- `POST /v1/rag/ingest`        : Ajout d'un document JSON à chaud dans ChromaDB + BM25 (ou scan de `json_ingest/documents/`)
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import sys
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rag"))
sys.path.insert(0, str(ROOT / "json_ingest"))

from app.api.llm_connector import GabonLLMConnector  # noqa: E402
from categories import OFFICIAL_CATEGORIES, resolve_category  # noqa: E402
from retriever import GabonHybridRetriever  # noqa: E402
import add_to_rag  # noqa: E402

app = FastAPI(
    title="GabonLLM API — Biodiversité, Droit & Indicateurs de la République Gabonaise",
    description="API REST de recherche hybride (ChromaDB + BM25), d'inférence multilingue (FR/EN/TR) et d'ingestion JSON.",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_DIR = ROOT / "app" / "ui"
FIGURES_DIR = ROOT / "reports" / "figures"

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


# Chargement paresseux thread-safe (singleton) pour éviter toute collision SQLite/ChromaDB au démarrage à froid
_retriever: GabonHybridRetriever | None = None
_retriever_lock = threading.Lock()
_connector = GabonLLMConnector()
_species_cache: list[dict] | None = None
_species_lock = threading.Lock()


def get_retriever() -> GabonHybridRetriever:
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = GabonHybridRetriever(rag_dir=ROOT / "rag")
    return _retriever


def get_species_catalog() -> list[dict]:
    global _species_cache
    if _species_cache is None:
        with _species_lock:
            if _species_cache is None:
                sp_path = ROOT / "all_species.json"
                facts_path = ROOT / "all_facts.json"
                sp_list = json.loads(sp_path.read_text(encoding="utf-8"))["species"] if sp_path.exists() else []
                facts_list = json.loads(facts_path.read_text(encoding="utf-8"))["facts"] if facts_path.exists() else []
                facts_by_sid = collections.defaultdict(list)
                for f in facts_list:
                    if f.get("species_id"):
                        facts_by_sid[f["species_id"]].append({"predicate": f.get("predicate"), "value": f.get("value")})
                enriched = []
                for sp in sp_list:
                    sid = sp["species_id"]
                    obs = sp.get("observations") or []
                    parks = sorted({o.get("park_name") or o.get("location") for o in obs if (o.get("park_name") or o.get("location"))})
                    enriched.append({
                        "species_id": sid,
                        "scientific_name": sp["scientific_name"],
                        "category": sp.get("category", "wildlife"),
                        "iucn_status": sp.get("iucn_status") or "NE",
                        "common_names_fr": (sp.get("common_names") or {}).get("fr") or [],
                        "common_names_en": (sp.get("common_names") or {}).get("en") or [],
                        "taxonomy": sp.get("taxonomy") or {},
                        "observations_count": len(obs),
                        "parks": parks[:6],
                        "facts": facts_by_sid.get(sid, []),
                    })
                _species_cache = enriched
    return _species_cache


# ==============================================================================
# Schémas Pydantic
# ==============================================================================

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000, description="Question posée à GabonLLM")
    use_rag: bool = Field(default=True, description="Activer la recherche hybride ChromaDB + BM25")
    response_language: Literal["fr", "en", "tr", "fr-tr", "fr-en"] = Field(default="fr")
    category: str | None = Field(default=None, description="Filtre optionnel parmi les 17 catégories du Gabon")
    top_k: int = Field(default=4, ge=1, le=8)
    remote_endpoint: str | None = Field(default=None, description="URL optionnelle d'un serveur GPU Colab/vLLM")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=4000)
    target_lang: Literal["fr", "en", "tr"] = Field(default="tr")
    remote_endpoint: str | None = Field(default=None)


class DirectJsonIngestRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=200)
    category: str = Field(default="general")
    reference: str = Field(default="")
    source: str = Field(default="Ajout Console Web GabonLLM")
    year: int = Field(default=2026, ge=1900, le=2100)
    text: str = Field(..., min_length=15, max_length=10000)


# ==============================================================================
# Endpoints REST
# ==============================================================================

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    index_file = UI_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>GabonLLM API opérationnelle — Interface en cours d'initialisation.</h1>")
    return FileResponse(index_file)


@app.get("/health")
def health_check(remote_endpoint: str | None = None):
    ret = get_retriever()
    llm_info = _connector.detect_status(custom_remote_url=remote_endpoint)
    return {
        "status": "ok",
        "project": "GabonLLM",
        "version": "1.2.0",
        "vectordb": {
            "engine": "ChromaDB + Okapi BM25 (RRF)",
            "collection": "gabon_knowledge_v1",
            "embedding_model": "intfloat/multilingual-e5-small",
            "indexed_vectors": ret.collection.count(),
            "bm25_documents": len(ret.bm25.doc_ids),
        },
        "llm_inference": llm_info,
    }


@app.get("/v1/categories")
def list_categories():
    ret = get_retriever()
    counts = collections.Counter(ch.get("category", "general") for ch in ret.chunks_by_id.values())
    items = []
    for cat_id, info in OFFICIAL_CATEGORIES.items():
        items.append({
            "id": cat_id,
            "label_fr": info["label_fr"],
            "label_tr": info["label_tr"],
            "count": counts[cat_id],
        })
    return {
        "total_categories": len(items),
        "total_passages": sum(counts.values()),
        "categories": items,
    }


@app.post("/v1/chat")
def chat_endpoint(req: ChatRequest):
    t0 = time.perf_counter()
    ret = get_retriever()

    # Vérifier le Garde-Fou Hors-Domaine même si RAG désactivé afin de protéger le périmètre Gabon
    is_explicit_ood = ret.is_out_of_domain_query(req.query)
    q_norm = req.query.strip().lower().rstrip("?!. ")
    is_identity_query = q_norm in {
        "qui es-tu", "qui es tu", "qui est tu", "qui êtes-vous", "qui etes-vous",
        "who are you", "sen kimsin", "présente-toi", "presente-toi",
    }

    if req.use_rag and not is_explicit_ood and not is_identity_query:
        rag_out = ret.search(
            query=req.query,
            top_k=req.top_k,
            category=req.category or None,
        )
    else:
        rag_out = {
            "is_ood_blocked": is_explicit_ood,
            "max_dense_similarity": 0.0,
            "results": [],
            "formatted_context": "",
        }

    answer, backend_used = _connector.generate_answer(
        query=req.query,
        is_ood_blocked=rag_out["is_ood_blocked"],
        rag_results=rag_out["results"],
        formatted_context=rag_out["formatted_context"],
        response_language=req.response_language,
        use_rag=req.use_rag,
        custom_remote_url=req.remote_endpoint,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "query": req.query,
        "answer": answer,
        "use_rag": req.use_rag,
        "response_language": req.response_language,
        "is_ood_refusal": rag_out["is_ood_blocked"],
        "max_dense_similarity": rag_out.get("max_dense_similarity", 0.0),
        "backend_used": backend_used,
        "latency_ms": latency_ms,
        "sources": rag_out["results"],
    }


@app.post("/v1/translate")
def translate_endpoint(req: TranslateRequest):
    t0 = time.perf_counter()
    translated, backend_used = _connector.translate_domain_text(
        text=req.text,
        target_lang=req.target_lang,
        custom_remote_url=req.remote_endpoint,
    )
    return {
        "original_text": req.text,
        "target_lang": req.target_lang,
        "translated_text": translated,
        "backend_used": backend_used,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


@app.get("/v1/species")
def search_species(
    q: str = Query(default="", description="Filtre nom latin, français ou anglais"),
    iucn: str = Query(default="", description="Filtre statut UICN (CR, EN, VU, NT, LC, DD)"),
    limit: int = Query(default=36, ge=1, le=250),
):
    catalog = get_species_catalog()
    q_low = q.strip().lower()
    iucn_up = iucn.strip().upper()

    filtered = []
    for sp in catalog:
        if iucn_up and sp["iucn_status"] != iucn_up:
            continue
        if q_low:
            haystack = " ".join([
                sp["scientific_name"],
                " ".join(sp["common_names_fr"]),
                " ".join(sp["common_names_en"]),
                sp["category"],
            ]).lower()
            if q_low not in haystack:
                continue
        filtered.append(sp)

    # Trier en mettant le symbole national (Panthera pardus) puis les espèces menacées (CR, EN, VU, NT) en tête
    priority = {"CR": 0, "EN": 1, "VU": 2, "NT": 3, "DD": 4, "LC": 5, "NE": 6}
    filtered.sort(
        key=lambda s: (
            0 if s["scientific_name"] == "Panthera pardus" and q_low in ("panthera", "panthère", "panthere", "panthera pardus") else 1,
            priority.get(s["iucn_status"], 9),
            s["scientific_name"],
        )
    )

    return {
        "total_matching": len(filtered),
        "species": filtered[:limit],
    }


@app.get("/v1/sources/{item_id}")
def get_source_detail(item_id: str):
    ret = get_retriever()
    if item_id in ret.chunks_by_id:
        return ret.chunks_by_id[item_id]
    matches = [ch for ch in ret.chunks_by_id.values() if ch.get("entity_id") == item_id]
    if matches:
        return {"entity_id": item_id, "chunks_count": len(matches), "chunks": matches[:20]}
    raise HTTPException(status_code=404, detail=f"Source ou passage '{item_id}' introuvable.")


@app.get("/v1/benchmarks")
def get_benchmarks():
    bench_file = ROOT / "evaluation" / "benchmark_summary.json"
    if not bench_file.exists():
        return {"models": {}, "cpt_perplexity": {}}
    return json.loads(bench_file.read_text(encoding="utf-8"))


@app.post("/v1/rag/ingest")
def trigger_json_ingestion(direct_doc: DirectJsonIngestRequest | None = None):
    """
    Si `direct_doc` est fourni depuis l'interface Web, l'enregistre dans `json_ingest/documents/<categorie>/`
    puis lance la synchronisation ChromaDB + BM25 et recharge l'index en mémoire à chaud !
    Sinon, scanne simplement tous les nouveaux fichiers déposés dans `json_ingest/documents/`.
    """
    docs_dir = ROOT / "json_ingest" / "documents"
    add_to_rag.ensure_category_folders(docs_dir)

    saved_file = None
    if direct_doc is not None:
        cat_resolved = resolve_category(direct_doc.category, direct_doc.text, direct_doc.title)
        slug = "".join(ch if ch.isalnum() else "_" for ch in direct_doc.title.lower())[:42].strip("_") or "doc"
        stamp = int(time.time())
        file_path = docs_dir / cat_resolved / f"{slug}_{stamp}.json"
        payload = {
            "category": cat_resolved,
            "title": direct_doc.title,
            "reference": direct_doc.reference,
            "source": direct_doc.source,
            "year": direct_doc.year,
            "text": direct_doc.text,
        }
        file_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_file = str(file_path.relative_to(ROOT)).replace("\\", "/")

    stats = add_to_rag.ingest_directory(docs_dir)
    get_retriever().reload_indexes()
    return {
        "status": "synchronized",
        "saved_json_file": saved_file,
        "ingestion_stats": stats,
    }
