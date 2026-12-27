#!/usr/bin/env python3
"""
02_init_vectordb.py — Initialise et indexe la base vectorielle ChromaDB + l'index lexical BM25.

- Modèle d'embedding multilingue (FR / EN / TR alignés) : `intfloat/multilingual-e5-small` (384 dim, rapide sur CPU).
- Préfixe asymétrique E5 standard : `"passage: " + texte` à l'indexation, `"query: " + question` à la recherche.
- Mode incrémental par défaut : n'encode que les chunks absents de la collection ChromaDB (`--reset` pour reconstruire de zéro).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))

from bm25_engine import PersistentBM25Index  # noqa: E402

COLLECTION_NAME = "gabon_knowledge_v1"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"


def chunk_to_metadata(ch: dict) -> dict:
    return {
        "entity_id": str(ch.get("entity_id") or ""),
        "source_type": str(ch.get("source_type") or "document"),
        "category": str(ch.get("category") or "general"),
        "title": str(ch.get("title") or "")[:240],
        "reference_code": str(ch.get("reference_code") or "")[:140],
        "source_label": str(ch.get("source_label") or "Archives Gabon")[:200],
        "year": int(ch.get("year") or 2024),
        "is_custom_json": bool(ch.get("is_custom_json", False)),
    }


def index_chunks_into_rag(
    chunks: list[dict],
    chroma_dir: Path,
    bm25_path: Path,
    all_chunks_for_bm25: list[dict] | None = None,
    batch_size: int = 128,
    reset: bool = False,
    force_upsert: bool = False,
) -> dict:
    t0 = time.time()
    if reset and chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL_NAME},
    )

    if force_upsert:
        to_encode = chunks
    else:
        existing_ids = set(collection.get(include=[])["ids"]) if collection.count() > 0 else set()
        to_encode = [ch for ch in chunks if ch["chunk_id"] not in existing_ids]

    added_count = 0
    if to_encode:
        print(f"[02_VECTORDB] Chargement du modèle multilingue : {EMBEDDING_MODEL_NAME} ...")
        embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

        total = len(to_encode)
        for start in range(0, total, batch_size):
            batch = to_encode[start : start + batch_size]
            e5_texts = [f"passage: {ch['text']}" for ch in batch]
            vecs = embedder.encode(
                e5_texts,
                batch_size=min(64, batch_size),
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()

            collection.upsert(
                ids=[ch["chunk_id"] for ch in batch],
                documents=[ch["text"] for ch in batch],
                embeddings=vecs,
                metadatas=[chunk_to_metadata(ch) for ch in batch],
            )
            added_count += len(batch)
            if (start // batch_size) % 10 == 0 or start + len(batch) == total:
                elapsed = time.time() - t0
                print(f"  -> Indexé {start + len(batch):,}/{total:,} passages ({elapsed:.1f}s)")
    else:
        print("[02_VECTORDB] Tous les passages sont déjà présents dans ChromaDB (0 ré-encodage nécessaire).")

    # Synchroniser systématiquement l'index lexical BM25
    bm25_source = all_chunks_for_bm25 if all_chunks_for_bm25 is not None else chunks
    bm25 = PersistentBM25Index()
    bm25.build(bm25_source)
    bm25.save(bm25_path)

    total_in_db = collection.count()
    duration = round(time.time() - t0, 2)
    return {
        "collection_name": COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "upserted_chunks": added_count,
        "total_chroma_vectors": total_in_db,
        "total_bm25_docs": len(bm25_source),
        "duration_sec": duration,
    }


def main():
    parser = argparse.ArgumentParser(description="Initialise ChromaDB + BM25 pour GabonLLM")
    parser.add_argument("--reset", action="store_true", help="Réinitialiser complètement ChromaDB avant indexation")
    parser.add_argument("--batch-size", type=int, default=128, help="Taille des lots d'encodage")
    args = parser.parse_args()

    rag_dir = ROOT / "rag"
    chunks_path = rag_dir / "knowledge_chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} introuvable. Lancez d'abord `python rag/01_build_knowledge_chunks.py`.")

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    stats = index_chunks_into_rag(
        chunks=chunks,
        chroma_dir=rag_dir / "chroma_db",
        bm25_path=rag_dir / "bm25_index.json",
        all_chunks_for_bm25=chunks,
        batch_size=args.batch_size,
        reset=args.reset,
    )
    print("\n" + "=" * 68)
    print(f"[02_VECTORDB] BASE VECTORIELLE PRÊTE : {stats}")
    print("=" * 68)


if __name__ == "__main__":
    main()
