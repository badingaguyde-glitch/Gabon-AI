#!/usr/bin/env python3
"""build_index.py — construit l'index vectoriel ChromaDB du système RAG.

SOURCES INDEXÉES
    all_laws.json          un passage par article de loi, avec numéro d'article
                           et identifiant de loi conservés en métadonnées
    all_species.json       une fiche par espèce : nom latin, noms vernaculaires
                           fr/en, statut UICN, taxonomie, observations
    datasets/rag_chunks.jsonl   8 323 passages documentaires déjà découpés
    data/final/train.jsonl      segments du corpus de domaine (optionnel, --with-corpus)

CHOIX DU MODÈLE D'EMBEDDING
    Par défaut ``BAAI/bge-m3``. C'est le point clé de l'architecture multilingue :
    les documents sources sont presque tous en français, mais les questions
    peuvent arriver en anglais ou en turc. Un modèle d'embedding monolingue
    renverrait alors des passages hors sujet. BGE-M3 place les trois langues
    dans le même espace vectoriel, ce qui permet à une question turque de
    retrouver un article de loi français.

    Repli plus léger si la RAM est limitée : ``intfloat/multilingual-e5-base``
    (278 M paramètres contre 568 M), avec les préfixes « query: » / « passage: »
    que le script applique automatiquement.

RECHERCHE HYBRIDE
    L'index dense seul échoue sur les requêtes exactes : « article 42 »,
    « SL.UEM.TOTL.ZS », « Loxodonta cyclotis ». Un index lexical BM25 est donc
    construit en parallèle et sérialisé à côté de l'index vectoriel. La fusion
    des deux est effectuée par ``rag/retriever.py``.

Usage
    pip install -r rag/requirements-rag.txt
    python rag/build_index.py                      # index complet
    python rag/build_index.py --limit 500          # mise au point rapide
    python rag/build_index.py --embedding-model intfloat/multilingual-e5-base
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = Path(__file__).resolve().parent
INDEX_DIR = RAG_DIR / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

COLLECTION_NAME = "gabon_knowledge"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"

#: Modèles exigeant les préfixes « query: » / « passage: » (famille E5).
E5_FAMILY = ("e5", "multilingual-e5")


# ---------------------------------------------------------------------------
# Construction des passages
# ---------------------------------------------------------------------------

def passages_from_laws(path: Path) -> list[dict]:
    """Un passage par article : c'est l'unité de citation juridique utile."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for law in data.get("laws", []):
        doc_id = law.get("doc_id") or "LAW-?"
        law_number = " ".join((law.get("law_number") or "").split())[:160]
        for art in law.get("articles") or []:
            content = " ".join((art.get("content") or "").split())
            if len(content) < 40:
                continue
            art_no = art.get("article_number") or "Article ?"
            out.append({
                "id": f"{doc_id}::{art_no}".replace(" ", "_"),
                "text": f"[{law_number} — {art_no}]\n{content}",
                "metadata": {
                    "kind": "law_article",
                    "doc_id": doc_id,
                    "law_number": law_number,
                    "article_number": art_no,
                    "topic": art.get("topic") or "general",
                    "category": "droit",
                    "language": "fr",
                    "source": "Journal Officiel de la République Gabonaise",
                },
            })
    return out


def passages_from_species(path: Path) -> list[dict]:
    """Une fiche consolidée par espèce, en français et en anglais.

    Le texte indexé contient délibérément les noms vernaculaires dans les deux
    langues : c'est ce qui permet de retrouver la fiche aussi bien depuis
    « éléphant de forêt » que depuis « forest elephant ».
    """
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    iucn_fr = {
        "LC": "Préoccupation mineure", "NT": "Quasi menacée", "VU": "Vulnérable",
        "EN": "En danger", "CR": "En danger critique d'extinction",
        "DD": "Données insuffisantes",
    }
    out = []
    for sp in data.get("species", []):
        sci = sp.get("scientific_name") or ""
        if not sci:
            continue
        names = sp.get("common_names") or {}
        tax = sp.get("taxonomy") or {}
        status = sp.get("iucn_status")

        lines = [f"Espèce : {sci}"]
        if names.get("fr"):
            lines.append(f"Noms français : {', '.join(names['fr'])}")
        if names.get("en"):
            lines.append(f"English names : {', '.join(names['en'])}")
        if status:
            lines.append(f"Statut UICN : {status} ({iucn_fr.get(status, status)})")
        taxo = ", ".join(f"{k} : {v}" for k, v in tax.items() if v)
        if taxo:
            lines.append(f"Taxonomie : {taxo}")
        obs = sp.get("observations") or []
        if obs:
            parks = sorted({o.get("park_name") for o in obs if o.get("park_name")})
            years = sorted({o.get("year") for o in obs if o.get("year")})
            lines.append(f"Observations : {len(obs)} relevés"
                         + (f", sites : {', '.join(parks[:6])}" if parks else "")
                         + (f", années : {years[0]}-{years[-1]}" if years else ""))
        for key, value in (sp.get("facts") or {}).items():
            lines.append(f"{key} : {value}")

        out.append({
            "id": sp.get("species_id") or sci.replace(" ", "_"),
            "text": "\n".join(lines),
            "metadata": {
                "kind": "species",
                "species_id": sp.get("species_id") or "",
                "scientific_name": sci,
                "iucn_status": status or "",
                "category": sp.get("category") or "unclassified",
                "language": "fr",
                "source": "IUCN Red List / relevés de terrain Gabon",
            },
        })
    return out


def passages_from_chunks(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            if len(text) < 80:
                continue
            out.append({
                "id": row.get("chunk_id") or f"CHUNK-{i:06d}",
                "text": text,
                "metadata": {
                    "kind": row.get("kind") or "document",
                    "doc_id": row.get("chunk_id") or "",
                    "title": (row.get("title") or "")[:160],
                    "category": row.get("category") or "general",
                    "subcategory": row.get("subcategory") or "",
                    "language": "fr",
                    "source": ", ".join((row.get("source_files") or [])[:3]),
                },
            })
            if limit and len(out) >= limit:
                break
    return out


def passages_from_corpus(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            if len(text) < 200:
                continue
            # Les segments du corpus sont longs : on les redécoupe pour que les
            # passages renvoyés tiennent dans une fenêtre de contexte.
            for j, piece in enumerate(split_long_text(text, 1200, 150)):
                out.append({
                    "id": f"{row.get('document_id', f'DOC-{i}')}::p{j}",
                    "text": piece,
                    "metadata": {
                        "kind": "corpus_segment",
                        "doc_id": row.get("document_id") or "",
                        "title": (row.get("title") or "")[:160],
                        "category": row.get("subtopic") or "general",
                        "language": row.get("language") or "fr",
                        "source": row.get("source") or "",
                    },
                })
            if limit and len(out) >= limit:
                break
    return out


def split_long_text(text: str, size: int, overlap: int) -> list[str]:
    """Découpage par paragraphes avec chevauchement, sans couper en plein mot."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= size:
            current = f"{current}\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            current = (current[-overlap:] + "\n" + para) if overlap and current else para
            while len(current) > size:
                chunks.append(current[:size])
                current = current[size - overlap:]
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Index lexical BM25
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[\w°./-]+", re.UNICODE)


def bm25_tokenize(text: str) -> list[str]:
    """Tokenisation conservant les formes exactes utiles à la recherche lexicale.

    Les points, barres obliques et tirets sont conservés dans les tokens afin que
    « SL.UEM.TOTL.ZS », « n°042/2018 » et « bge-m3 » restent interrogeables tels
    quels — c'est précisément ce que l'index dense ne sait pas faire.
    """
    return [t.lower() for t in _TOKEN.findall(text or "") if len(t) > 1]


def build_bm25(passages: list[dict]) -> dict:
    """Index BM25 sérialisable, sans dépendance externe."""
    docs = [bm25_tokenize(p["text"]) for p in passages]
    df: Counter = Counter()
    for tokens in docs:
        df.update(set(tokens))

    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    postings: dict[str, list[tuple[int, int]]] = {}
    for doc_idx, tokens in enumerate(docs):
        for term, count in Counter(tokens).items():
            postings.setdefault(term, []).append((doc_idx, count))

    return {
        "ids": [p["id"] for p in passages],
        "doc_lengths": [len(d) for d in docs],
        "avgdl": avgdl,
        "idf": idf,
        "postings": postings,
        "n_docs": n,
    }


# ---------------------------------------------------------------------------
# Index vectoriel
# ---------------------------------------------------------------------------

def build_chroma(passages: list[dict], model_name: str, batch_size: int,
                 resume: bool = False) -> int:
    """Encode et indexe les passages dans ChromaDB.

    ``resume=True`` reprend une indexation interrompue au lieu de tout refaire.
    Sur une machine sans GPU, encoder 13 845 passages prend près de trois
    heures : perdre cette progression parce qu'il faut éteindre l'ordinateur
    n'est pas acceptable. La reprise relit les identifiants déjà présents dans
    la collection et ne réencode que les manquants.
    """
    try:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        print("[RAG] Dépendances manquantes. Installez-les :")
        print("[RAG]   pip install -r rag/requirements-rag.txt")
        raise SystemExit(2) from exc

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR),
                                       settings=Settings(anonymized_telemetry=False))

    already: set[str] = set()
    collection = None
    if resume:
        try:
            collection = client.get_collection(COLLECTION_NAME)
            already = set(collection.get(include=[])["ids"])
            print(f"[RAG] Reprise : {len(already)} passages déjà indexés.")
        except Exception as exc:
            print(f"[RAG] Reprise impossible ({exc}) : indexation complète.")
            collection = None

    if collection is None:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("[RAG] Collection existante supprimée (réindexation complète).")
        except Exception:
            pass
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embedding_model": model_name},
        )

    todo = [p for p in passages if p["id"] not in already]
    if not todo:
        print("[RAG] Rien à faire : tous les passages sont déjà indexés.")
        return collection.count()
    print(f"[RAG] {len(todo)} passages à encoder "
          f"({len(already)} conservés).")

    # Le modèle n'est chargé qu'une fois qu'on sait avoir du travail : son
    # chargement coûte à lui seul une à deux minutes.
    print(f"[RAG] Chargement du modèle d'embedding : {model_name}")
    encoder = SentenceTransformer(model_name)
    is_e5 = any(tag in model_name.lower() for tag in E5_FAMILY)
    if is_e5:
        print("[RAG] Famille E5 détectée : préfixe « passage: » appliqué à l'indexation.")

    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        texts = [f"passage: {p['text']}" if is_e5 else p["text"] for p in batch]
        vectors = encoder.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False, batch_size=16)
        collection.add(
            ids=[p["id"] for p in batch],
            documents=[p["text"] for p in batch],
            metadatas=[p["metadata"] for p in batch],
            embeddings=[v.tolist() for v in vectors],
        )
        done = min(start + batch_size, len(todo))
        print(f"[RAG]   {done}/{len(todo)} passages encodés "
              f"(total {len(already) + done}/{len(passages)})")

    return collection.count()


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limiter le nombre de passages par source (mise au point)")
    parser.add_argument("--with-corpus", action="store_true",
                        help="Indexer aussi data/final/train.jsonl (index bien plus gros)")
    parser.add_argument("--resume", action="store_true",
                        help="Reprendre une indexation interrompue au lieu de "
                             "tout recalculer (~3 h sur cette machine)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Préparer les passages et l'index BM25 sans calculer "
                             "les embeddings (ne nécessite aucun GPU ni téléchargement)")
    args = parser.parse_args()

    print("[RAG] Préparation des passages...")
    passages: list[dict] = []
    sources = {
        "law_article": passages_from_laws(ROOT / "all_laws.json"),
        "species": passages_from_species(ROOT / "all_species.json"),
        "document": passages_from_chunks(ROOT / "datasets" / "rag_chunks.jsonl", args.limit),
    }
    if args.with_corpus:
        sources["corpus_segment"] = passages_from_corpus(
            ROOT / "data" / "final" / "train.jsonl", args.limit)

    for name, rows in sources.items():
        if args.limit:
            rows = rows[:args.limit]
            sources[name] = rows
        print(f"[RAG]   {name:<16} : {len(rows):>6} passages")
        passages.extend(rows)

    # Les identifiants doivent être uniques : ChromaDB rejette les doublons.
    seen, unique = set(), []
    for p in passages:
        pid = p["id"]
        if pid in seen:
            suffix = 2
            while f"{pid}#{suffix}" in seen:
                suffix += 1
            pid = f"{pid}#{suffix}"
            p["id"] = pid
        seen.add(pid)
        unique.append(p)
    passages = unique
    print(f"[RAG] Total : {len(passages)} passages uniques")

    if not passages:
        print("[RAG] Aucun passage à indexer. Vérifiez les fichiers sources.")
        return 1

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[RAG] Construction de l'index lexical BM25...")
    bm25 = build_bm25(passages)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"index": bm25,
                     "passages": [{"id": p["id"], "text": p["text"],
                                   "metadata": p["metadata"]} for p in passages]}, f)
    print(f"[RAG] BM25 : {bm25['n_docs']} documents, {len(bm25['idf'])} termes "
          f"-> {BM25_PATH.name}")

    indexed = 0
    if args.dry_run:
        print("\n[RAG] --dry-run : index vectoriel non construit.")
    else:
        print("\n[RAG] Construction de l'index vectoriel ChromaDB...")
        indexed = build_chroma(passages, args.embedding_model, args.batch_size,
                               resume=args.resume)
        print(f"[RAG] ChromaDB : {indexed} passages -> {CHROMA_DIR}")

    manifest = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "embedding_model": args.embedding_model,
        "collection": COLLECTION_NAME,
        "total_passages": len(passages),
        "vector_indexed": indexed,
        # Drapeau lu par le moteur de recherche : un index partiel renverrait
        # des résultats silencieusement dégradés s'il était pris pour complet.
        "complete": bool(indexed) and indexed >= len(passages),
        "by_kind": {name: len(rows) for name, rows in sources.items()},
        "bm25_terms": len(bm25["idf"]),
        "dry_run": args.dry_run,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(f"[RAG] Manifeste : {MANIFEST_PATH}")
    print("\n[RAG] Terminé. Test de la recherche : python rag/retriever.py --query \"...\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
