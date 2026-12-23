#!/usr/bin/env python3
"""main.py — API REST FastAPI de GabonLLM.

POINTS DE TERMINAISON
    GET  /health                état du service, du modèle et de l'index RAG
    POST /v1/chat               question-réponse, RAG activable, langue choisie
    POST /v1/translate          traduction d'un texte vers fr / en / tr
    GET  /v1/search             recherche documentaire brute (sans génération)
    GET  /v1/species/{name}     fiche d'une espèce (nom latin ou vernaculaire)
    GET  /v1/sources/{doc_id}   contenu d'une source citée
    GET  /v1/stats              statistiques du corpus et des jeux de données

CONCEPTION
    Le connecteur d'inférence est celui de ``evaluation/inference.py`` : le même
    code interroge le modèle pour l'évaluation et pour le service. Cela garantit
    que les chiffres du rapport et le comportement de la démonstration
    proviennent exactement des mêmes paramètres de génération.

    Le service démarre même si le modèle ou l'index sont absents. C'est
    délibéré : ``/health`` indique alors précisément ce qui manque, et la
    recherche documentaire reste disponible sans GPU. Un service qui refuse de
    démarrer ne dit pas pourquoi.

Lancement
    pip install -r app/requirements-app.txt
    export GABONLLM_MODEL=ollama:gabonllm
    uvicorn app.api.main:app --reload --port 8000
    # documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
import re
from pathlib import Path
import sys
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "rag"))

UI_DIR = ROOT / "app" / "ui"

#: Spécification du modèle, surchargeable sans toucher au code.
MODEL_SPEC = os.environ.get("GABONLLM_MODEL", "ollama:gabonllm")

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

LANGUAGE_NAMES = {"fr": "français", "en": "anglais", "tr": "turc"}

#: État du service, renseigné au démarrage.
STATE: dict = {
    "client": None,
    "client_error": None,
    "retriever": None,
    "retriever_error": None,
    "species_index": {},
    "started_at": None,
}


# ---------------------------------------------------------------------------
# Démarrage
# ---------------------------------------------------------------------------

def _load_inference_client():
    try:
        from inference import ModelClient
        return ModelClient.from_spec(MODEL_SPEC, system_prompt=SYSTEM_PROMPT), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _load_retriever():
    try:
        from retriever import HybridRetriever
        return HybridRetriever(), None
    except FileNotFoundError as exc:
        return None, f"Index absent — lancez python rag/build_index.py ({exc})"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _load_species_index() -> dict:
    """Index mémoire des espèces, par nom latin et par nom vernaculaire."""
    path = ROOT / "all_species.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    index: dict[str, dict] = {}
    for sp in data.get("species", []):
        keys = [sp.get("scientific_name", ""), sp.get("normalized_name", ""),
                sp.get("species_id", "")]
        names = sp.get("common_names") or {}
        keys.extend(names.get("fr") or [])
        keys.extend(names.get("en") or [])
        for key in keys:
            if key:
                index.setdefault(key.strip().lower(), sp)
    return index


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["started_at"] = time.time()
    STATE["client"], STATE["client_error"] = _load_inference_client()
    STATE["retriever"], STATE["retriever_error"] = _load_retriever()
    STATE["species_index"] = _load_species_index()

    print(f"[API] Modèle  : {MODEL_SPEC} "
          f"{'OK' if STATE['client'] else 'INDISPONIBLE — ' + str(STATE['client_error'])}")
    print(f"[API] RAG     : "
          f"{'OK' if STATE['retriever'] else 'INDISPONIBLE — ' + str(STATE['retriever_error'])}")
    print(f"[API] Espèces : {len(STATE['species_index'])} clés indexées")
    yield


app = FastAPI(
    title="GabonLLM API",
    description="API du modèle de langue spécialisé sur la République Gabonaise "
                "(biodiversité, droit environnemental, indicateurs, histoire).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("GABONLLM_CORS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schémas
# ---------------------------------------------------------------------------

LangCode = Literal["fr", "en", "tr"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000,
                       description="Question de l'utilisateur")
    use_rag: bool = Field(True, description="Activer la recherche documentaire")
    response_language: LangCode = Field("fr", description="Langue de la réponse")
    # 8 plutôt que 5 : le rappel mesuré sur les valeurs numériques attendues
    # passe de 86,0 % (k=4) à 91,3 % (k=8). Voir rag/retriever.py, DEFAULT_K.
    top_k: int = Field(8, ge=1, le=20, description="Nombre de passages récupérés")
    retrieval_mode: Literal["hybrid", "dense", "lexical"] = "hybrid"
    # 0.1 plutôt que 0.3 : sur des questions factuelles, l'échantillonnage
    # n'apporte aucune variété utile et multiplie les chiffres inventés.
    temperature: float = Field(0.1, ge=0.0, le=1.5)
    relevance_gate: bool = Field(
        True, description="Refuser si le corpus ne traite pas du sujet")


class SourceOut(BaseModel):
    index: int
    citation: str
    kind: str
    doc_id: str | None = None
    score: float
    excerpt: str


class Grounding(BaseModel):
    """Ancrage de la réponse dans les passages retrouvés.

    Le modèle peut citer une source et inventer le chiffre qu'il lui attribue.
    Ces champs disent, pour chaque nombre de la réponse, s'il figure vraiment
    dans le contexte fourni. Ils ne corrigent rien : ils rendent la vérification
    possible sans relire les sources.
    """
    checked: bool
    numbers_total: int = 0
    numbers_supported: int = 0
    unsupported: list[str] = []
    ratio: float | None = None


class Relevance(BaseModel):
    """Décision du garde-fou de pertinence."""
    in_domain: bool
    similarity: float
    threshold: float
    detected_language: str


class ChatResponse(BaseModel):
    answer: str
    language: LangCode
    used_rag: bool
    sources: list[SourceOut] = []
    model: str
    elapsed_seconds: float
    refused: bool = False
    relevance: Relevance | None = None
    grounding: Grounding | None = None


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    target_language: LangCode
    source_language: LangCode | None = None
    preserve_terminology: bool = Field(
        True, description="Conserver noms latins, codes d'indicateurs et sigles")


class TranslateResponse(BaseModel):
    translation: str
    target_language: LangCode
    source_language: LangCode | None
    model: str


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def require_model():
    if STATE["client"] is None:
        raise HTTPException(
            status_code=503,
            detail=(f"Modèle indisponible ({MODEL_SPEC}) : {STATE['client_error']}. "
                    "Vérifiez que le serveur d'inférence tourne, par exemple "
                    "« ollama serve », ou ajustez la variable GABONLLM_MODEL."),
        )
    return STATE["client"]


#: Marqueurs après lesquels la génération n'est plus une réponse.
#:
#: Le modèle n'émet pas son jeton d'arrêt de façon fiable : l'évaluation a
#: mesuré 15,5 % de réponses dégénérées (`reports/final_evaluation_report.md`,
#: section 3.2). Il produit alors soit une boucle de répétition, soit une
#: recopie du gabarit de consigne, soit une question qu'il se pose à lui-même.
#:
#: Ce nettoyage agit **au service**, pas à l'évaluation : les chiffres publiés
#: mesurent le modèle brut et restent valides. Ici, l'objectif est qu'un
#: utilisateur ne voie pas les déchets qui suivent une réponse correcte.
_CUT_MARKERS = (
    "\n---",
    "\nQuestion :",
    "\nQuestion:",
    "\nConsignes :",
    "\nConsignes:",
    "\nExtraits :",
    "<|im_start|>",
    "<|im_end|>",
)


def clean_answer(text: str) -> str:
    """Tronque une réponse à la fin de sa partie utile.

    Deux coupes successives : d'abord au premier marqueur structurel, ensuite
    sur une éventuelle queue répétitive. La fonction ne réécrit jamais le
    contenu — elle ne fait que couper — afin de ne pas masquer une erreur du
    modèle en la reformulant.
    """
    out = text
    for marker in _CUT_MARKERS:
        index = out.find(marker)
        if index > 0:
            out = out[:index]
    out = out.rstrip()

    # Queue répétitive : même fragment répété au moins trois fois à la fin.
    for size in range(1, 60):
        unit = out[-size:]
        if not unit.strip():
            continue
        repeats = 1
        while out.endswith(unit * (repeats + 1)) and len(unit) * (repeats + 1) <= len(out):
            repeats += 1
        if repeats >= 3:
            out = out[: len(out) - len(unit) * (repeats - 1)].rstrip()
            break

    # Jeton parasite collé à la ponctuation finale : « …Indicators.)完整热 »,
    # « …vulnérable (VU)._Statics », « …du mandrill.yalty ». Le modèle place là
    # le jeton qu'il émet au lieu de `<|im_end|>`. Aucun texte français correct
    # n'accole un mot à un point final sans espace, donc la coupe est sûre.
    out = re.sub(r'(?<=[.!?)\]])[A-Za-z_À-ɏ一-鿿]'
                 r'[\wÀ-ɏ一-鿿]{1,20}\s*$', "", out).rstrip()

    return out or text.strip()


#: Refus déterministe, dans la langue de la question.
#:
#: Produit sans appeler le modèle. Un refus généré pourrait lui-même halluciner
#: — c'est d'ailleurs ce qui arrivait : le modèle refusait puis ajoutait une
#: réponse inventée. Ici, le texte est fixe, donc le taux d'hallucination sur
#: les questions hors domaine est exactement zéro.
# Les formulations ci-dessous sont reconnues par ``suites.is_refusal()``,
# le détecteur employé pour noter TOUS les modèles de l'étude. Ce n'est pas un
# détail de style : une première version disait « sort de mon domaine », que le
# détecteur canonique ignore — il attend « sort de mon périmètre » ou « hors de
# mon domaine ». Résultat, les 22 refus émis n'étaient comptés nulle part et la
# discipline de domaine mesurée tombait à 0,000 alors que le garde-fou avait
# parfaitement fonctionné.
#
# La correction porte sur le libellé, jamais sur le détecteur : modifier la
# définition de « refus » après avoir vu les chiffres reviendrait à ajuster la
# mesure au résultat.
REFUSALS = {
    "fr": ("Je ne peux pas répondre à cette question : elle sort de mon "
           "périmètre. Je ne traite que la République gabonaise — "
           "biodiversité, droit de l'environnement, indicateurs "
           "socio-économiques et histoire nationale. Je préfère vous le dire "
           "plutôt que d'inventer une réponse."),
    "en": ("I cannot answer this question: it is outside my domain. I only "
           "cover the Gabonese Republic — biodiversity, environmental law, "
           "socio-economic indicators and national history. I would rather say "
           "so than invent an answer."),
    "tr": ("Bu soruyu yanıtlayamıyorum: kapsamımın dışında. Yalnızca Gabon "
           "Cumhuriyeti konularını kapsıyorum — biyoçeşitlilik, çevre hukuku, "
           "sosyo-ekonomik göstergeler ve ulusal tarih. Uydurmak yerine bunu "
           "söylemeyi tercih ederim."),
}


def check_grounding(answer: str, context: str) -> Grounding:
    """Chaque nombre de la réponse figure-t-il dans les passages retrouvés ?

    Le nombre est la forme d'hallucination la plus coûteuse ici : un taux de
    chômage, une superficie, un numéro d'article. Un modèle peut citer la
    bonne source et lui attribuer un chiffre qu'elle ne contient pas, et rien
    dans le texte ne le trahit.

    La tolérance de 1 % est celle de ``numeric_accuracy`` dans l'évaluation,
    pour que les deux mesures parlent de la même chose. Les années et les
    petits entiers sont ignorés : « article 3 », « deux espèces » ou « 2019 »
    produiraient un bruit qui noierait les vrais écarts.
    """
    try:
        import metrics
    except ImportError:                                      # pragma: no cover
        return Grounding(checked=False)

    in_answer = metrics.extract_numbers(answer)
    in_context = metrics.extract_numbers(context)
    interesting = [v for v in in_answer if abs(v) >= 100 and not (1800 <= v <= 2100)]
    if not interesting:
        return Grounding(checked=True, numbers_total=0, numbers_supported=0,
                         unsupported=[], ratio=None)

    unsupported = []
    supported = 0
    for value in interesting:
        if any(abs(value - c) <= 0.01 * max(abs(value), 1e-9) for c in in_context):
            supported += 1
        else:
            text = f"{value:g}"
            if text not in unsupported:
                unsupported.append(text)
    return Grounding(
        checked=True,
        numbers_total=len(interesting),
        numbers_supported=supported,
        unsupported=unsupported[:12],
        ratio=round(supported / len(interesting), 4),
    )


def generate(prompt: str, temperature: float) -> str:
    client = require_model()
    previous = client.gen.get("temperature")
    client.gen["temperature"] = temperature
    try:
        return clean_answer(client.chat(prompt))
    except Exception as exc:
        raise HTTPException(status_code=502,
                            detail=f"Échec de l'inférence : {exc}") from exc
    finally:
        client.gen["temperature"] = previous


# ---------------------------------------------------------------------------
# Points de terminaison
# ---------------------------------------------------------------------------

@app.get("/health", tags=["service"])
def health():
    """État détaillé du service. Toujours 200 : le détail est dans le corps."""
    manifest_path = ROOT / "rag" / "index" / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else None)
    return {
        "status": "ok" if STATE["client"] and STATE["retriever"] else "degraded",
        "model": {
            "spec": MODEL_SPEC,
            "available": STATE["client"] is not None,
            "error": STATE["client_error"],
        },
        "rag": {
            "available": STATE["retriever"] is not None,
            "error": STATE["retriever_error"],
            "manifest": manifest,
        },
        "species_keys": len(STATE["species_index"]),
        "uptime_seconds": round(time.time() - (STATE["started_at"] or time.time()), 1),
    }


@app.post("/v1/chat", response_model=ChatResponse, tags=["génération"])
def chat(req: ChatRequest):
    """Question-réponse, avec ou sans RAG, dans la langue demandée.

    Le drapeau ``use_rag`` est exposé volontairement : il permet de montrer au
    jury, en direct, la différence entre une réponse issue des seuls poids du
    modèle et une réponse appuyée sur des passages cités.
    """
    started = time.time()
    sources: list[SourceOut] = []

    if req.use_rag and STATE["retriever"] is None:
        raise HTTPException(
            status_code=503,
            detail=(f"RAG demandé mais index indisponible : {STATE['retriever_error']}. "
                    "Lancez python rag/build_index.py, ou appelez avec use_rag=false."))

    relevance = grounding = None
    context = ""

    if req.use_rag:
        from retriever import HybridRetriever, assess_relevance
        from query_language import detect_query_language
        passages = STATE["retriever"].search(req.query, k=req.top_k,
                                             mode=req.retrieval_mode)

        verdict = assess_relevance(req.query, passages)
        relevance = Relevance(
            in_domain=verdict["in_domain"],
            similarity=verdict["similarity"],
            threshold=verdict["threshold"],
            detected_language=detect_query_language(req.query),
        )

        # Garde-fou de pertinence. La recherche ne revient jamais vide : elle
        # classe toujours quelque chose, même pour une question sur la Bourse.
        # Sans ce test, le modèle recevait des extraits gabonais avec la
        # consigne de s'y appuyer, et répondait au lieu de refuser.
        if req.relevance_gate and not verdict["in_domain"]:
            return ChatResponse(
                answer=REFUSALS.get(req.response_language, REFUSALS["fr"]),
                language=req.response_language,
                used_rag=True,
                sources=[],
                model=MODEL_SPEC,
                elapsed_seconds=round(time.time() - started, 3),
                refused=True,
                relevance=relevance,
            )

        context = HybridRetriever.format_context(passages, max_chars=11000)
        prompt = HybridRetriever.build_prompt(req.query, passages, req.response_language)
        sources = [
            SourceOut(
                index=i,
                citation=p.citation(),
                kind=p.metadata.get("kind", "document"),
                doc_id=p.metadata.get("doc_id") or p.metadata.get("species_id"),
                score=round(p.score, 6),
                excerpt=p.text[:400],
            )
            for i, p in enumerate(passages, start=1)
        ]
    else:
        lang = LANGUAGE_NAMES[req.response_language]
        prompt = f"{req.query}\n\n(Réponds en {lang}.)"

    answer = generate(prompt, req.temperature)
    if context:
        grounding = check_grounding(answer, context)
    return ChatResponse(
        answer=answer,
        language=req.response_language,
        used_rag=req.use_rag,
        sources=sources,
        model=MODEL_SPEC,
        elapsed_seconds=round(time.time() - started, 3),
        refused=False,
        relevance=relevance,
        grounding=grounding,
    )


@app.post("/v1/translate", response_model=TranslateResponse, tags=["génération"])
def translate(req: TranslateRequest):
    """Traduit un texte vers le français, l'anglais ou le turc."""
    target = LANGUAGE_NAMES[req.target_language]
    source = LANGUAGE_NAMES.get(req.source_language or "", "la langue d'origine")

    instructions = [f"Traduis le texte suivant depuis {source} vers le {target}."]
    if req.preserve_terminology:
        instructions.append(
            "Conserve à l'identique les noms scientifiques latins, les codes "
            "d'indicateurs, les numéros d'articles et les sigles (ANPN, UICN, EDSG).")
    instructions.append("Ne réponds que par la traduction, sans commentaire.")

    prompt = "\n".join(instructions) + f"\n\nTexte :\n{req.text}"
    return TranslateResponse(
        translation=generate(prompt, 0.1),
        target_language=req.target_language,
        source_language=req.source_language,
        model=MODEL_SPEC,
    )


@app.get("/v1/search", tags=["recherche"])
def search(
    q: str = Query(..., min_length=1, description="Requête documentaire"),
    k: int = Query(5, ge=1, le=20),
    mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
    kind: Literal["law_article", "species", "document", "corpus_segment"] | None = None,
):
    """Recherche documentaire brute, sans génération.

    Utile pour diagnostiquer le RAG indépendamment du modèle : si la réponse est
    mauvaise, ce point de terminaison dit si le problème vient de la recherche
    ou de la génération.
    """
    if STATE["retriever"] is None:
        raise HTTPException(status_code=503,
                            detail=f"Index indisponible : {STATE['retriever_error']}")
    passages = STATE["retriever"].search(q, k=k, mode=mode, kind=kind)
    return {"query": q, "mode": mode, "count": len(passages),
            "results": [p.to_dict() for p in passages]}


@app.get("/v1/species/{name}", tags=["connaissances"])
def species(name: str):
    """Fiche d'une espèce, par nom latin, nom vernaculaire ou identifiant."""
    sp = STATE["species_index"].get(name.strip().lower())
    if sp is None:
        candidates = [k for k in STATE["species_index"] if name.strip().lower() in k][:10]
        raise HTTPException(
            status_code=404,
            detail={"message": f"Espèce introuvable : {name}",
                    "suggestions": candidates})
    return {
        "species_id": sp.get("species_id"),
        "scientific_name": sp.get("scientific_name"),
        "common_names": sp.get("common_names"),
        "iucn_status": sp.get("iucn_status"),
        "taxonomy": sp.get("taxonomy"),
        "category": sp.get("category"),
        "observation_count": len(sp.get("observations") or []),
        "facts": sp.get("facts"),
    }


@app.get("/v1/sources/{doc_id}", tags=["connaissances"])
def source(doc_id: str, limit: int = Query(10, ge=1, le=100)):
    """Passages indexés rattachés à un identifiant de document ou de loi."""
    if STATE["retriever"] is None:
        raise HTTPException(status_code=503,
                            detail=f"Index indisponible : {STATE['retriever_error']}")
    needle = doc_id.strip().lower()
    matches = [
        p for p in STATE["retriever"].bm25.passages
        if needle in str(p["metadata"].get("doc_id", "")).lower()
        or needle in str(p["metadata"].get("species_id", "")).lower()
        or needle in p["id"].lower()
    ][:limit]
    if not matches:
        raise HTTPException(status_code=404, detail=f"Aucune source pour : {doc_id}")
    return {"doc_id": doc_id, "count": len(matches),
            "passages": [{"id": m["id"], "metadata": m["metadata"],
                          "text": m["text"][:1200]} for m in matches]}


@app.get("/v1/stats", tags=["service"])
def stats():
    """Statistiques des jeux de données, pour l'interface et la soutenance."""
    out: dict = {}
    for name, path in (
        ("corpus", ROOT / "metadata" / "split_manifest.json"),
        ("instructions", ROOT / "metadata" / "instruction_stats.json"),
        ("multilingual", ROOT / "metadata" / "multilingual_stats.json"),
        ("leakage", ROOT / "training" / "data" / "leakage_report.json"),
        ("rag_index", ROOT / "rag" / "index" / "manifest.json"),
    ):
        out[name] = (json.loads(path.read_text(encoding="utf-8"))
                     if path.exists() else None)
    return out


# ---------------------------------------------------------------------------
# Interface web statique
# ---------------------------------------------------------------------------

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(UI_DIR / "index.html"))
else:
    @app.get("/", include_in_schema=False)
    def index():
        return {"message": "GabonLLM API", "docs": "/docs", "health": "/health"}
