#!/usr/bin/env python3
"""
retriever.py — Moteur de recherche RAG Hybride Multilingue (FR / EN / TR) pour GabonLLM.

Combine :
1. Recherche vectorielle dense ChromaDB (`intfloat/multilingual-e5-small`, distance cosinus) -> multilingue FR/EN/TR.
2. Recherche lexicale Okapi BM25 (`bm25_index.json`) + bonus de correspondance exacte (articles, codes, espèces latines).
3. Fusion Reciprocal Rank Fusion (RRF) avec filtrage optionnel par catégorie (`category="droit"`, etc.).
4. Garde-Fou Hors-Domaine (*OOD Gatekeeper*) : détecte les sujets/pays hors-Gabon ou de trop faible similarité cosinus
   afin de ne jamais injecter de contexte parasite sur des questions hors-domaine (`bilgi_yetersizligi` reste à 100%).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import re
import sys

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))

from bm25_engine import PersistentBM25Index  # noqa: E402
from categories import resolve_category  # noqa: E402

COLLECTION_NAME = "gabon_knowledge_v1"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

# Signaux explicites hors-domaine (autres pays non-Gabon, programmation, marchés boursiers étrangers)
FOREIGN_OR_OOD_PATTERNS = re.compile(
    r"\b(?:"
    r"nasdaq|bist\s*100|borsa\s+istanbul|cac\s*40|nikkei|dow\s+jones|s&p\s*500|ftse\s*100|dax|binance|bitcoin|ethereum|solana|"
    r"c\+\+\d*|rust|react\s+native|typescript|pytorch|kubernetes|terraform|springboot|spring\s+boot|fastapi|jwt\s+|ring\s+buffer|"
    r"brésilien|bresilien|espagnol|ispanyol|suisse|switzerland|australian|australie|japon|japan|tokyo|kanada|canada|toronto|"
    r"almanya|germany|uk\s+housing|delaware|californie|california|premier\s+league|super\s+bowl|nba\s+finals|elden\s+ring|"
    r"salix\s+arctica|ursus\s+maritimus|phascolarctos|türk\s+ceza\s+kanunu|türk\s+borçlar|tüik|tcmb|"
    r"dent\s+de\s+sagesse|wisdom\s+tooth|lasagnes|tiramisu|ramen|cheesecake|najdorf|sicilienne"
    r")\b",
    re.IGNORECASE,
)

GABON_EXPLICIT_PATTERNS = re.compile(
    r"\b(?:gabon|gabonais|gabonaise|gabonese|libreville|port-gentil|franceville|ogooué|ogooue|anpn|loango|lopé|lope|ivindo|minkébé|minkebe|edsg|byeri|bwiti|mvett)\b",
    re.IGNORECASE,
)


class GabonHybridRetriever:
    """Moteur RAG Hybride (Dense E5 Multilingue + BM25 + RRF + Garde-Fou OOD)."""

    def __init__(
        self,
        rag_dir: Path | None = None,
        min_dense_similarity: float = 0.805,
    ):
        self.rag_dir = rag_dir or (ROOT / "rag")
        self.min_dense_similarity = min_dense_similarity
        self.client = chromadb.PersistentClient(path=str(self.rag_dir / "chroma_db"))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.bm25 = PersistentBM25Index.load(self.rag_dir / "bm25_index.json")

        # Index mémoire léger par chunk_id pour accès O(1) aux résultats BM25
        self.chunks_by_id: dict[str, dict] = {}
        chunks_file = self.rag_dir / "knowledge_chunks.jsonl"
        if chunks_file.exists():
            with open(chunks_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.chunks_by_id[row["chunk_id"]] = row

    def reload_indexes(self) -> None:
        """Recharge à chaud les index après un ajout de JSON via `json_ingest/add_to_rag.py`."""
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.bm25 = PersistentBM25Index.load(self.rag_dir / "bm25_index.json")
        self.chunks_by_id.clear()
        with open(self.rag_dir / "knowledge_chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.chunks_by_id[row["chunk_id"]] = row

    def is_out_of_domain_query(self, query: str) -> bool:
        """Retourne True si la question porte explicitement sur un sujet/pays hors-Gabon sans lien avec le Gabon."""
        has_gabon = bool(GABON_EXPLICIT_PATTERNS.search(query))
        if has_gabon:
            return False
        if FOREIGN_OR_OOD_PATTERNS.search(query):
            return True
        return False

    def search(
        self,
        query: str,
        top_k: int = 4,
        category: str | None = None,
        dense_k: int = 15,
        lexical_k: int = 15,
    ) -> dict:
        """
        Exécute la recherche hybride et retourne :
        `{"is_ood_blocked": bool, "max_dense_similarity": float, "results": [ ... ], "formatted_context": str}`
        """
        q_clean = (query or "").strip()
        if not q_clean:
            return {"is_ood_blocked": True, "max_dense_similarity": 0.0, "results": [], "formatted_context": ""}

        if self.is_out_of_domain_query(q_clean):
            return {
                "is_ood_blocked": True,
                "ood_reason": "explicit_foreign_or_ood_topic",
                "max_dense_similarity": 0.0,
                "results": [],
                "formatted_context": "",
            }

        cat_filter = resolve_category(category) if category else None
        where_clause = {"category": cat_filter} if cat_filter else None

        # 1. Recherche Dense Multilingue ChromaDB (E5 requiert le préfixe "query: ")
        q_vec = self.embedder.encode([f"query: {q_clean}"], normalize_embeddings=True)[0].tolist()
        chroma_res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=dense_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        dense_ids = chroma_res["ids"][0] if chroma_res["ids"] else []
        dense_dists = chroma_res["distances"][0] if chroma_res["distances"] else []
        dense_docs = chroma_res["documents"][0] if chroma_res["documents"] else []
        dense_metas = chroma_res["metadatas"][0] if chroma_res["metadatas"] else []

        dense_sims = [round(1.0 - float(d), 4) for d in dense_dists]
        max_sim = max(dense_sims) if dense_sims else 0.0

        # 2. Recherche Lexicale Okapi BM25
        bm25_hits = self.bm25.search(q_clean, top_k=lexical_k, category=cat_filter)
        top_bm25_score = bm25_hits[0][1] if bm25_hits else 0.0

        # Garde-fou de pertinence minimale (si ni similarité E5 ni match lexical fort ni mention Gabon)
        has_gabon = bool(GABON_EXPLICIT_PATTERNS.search(q_clean))
        if not has_gabon and max_sim < self.min_dense_similarity and top_bm25_score < 11.0:
            return {
                "is_ood_blocked": True,
                "ood_reason": f"low_relevance (sim={max_sim:.3f}, bm25={top_bm25_score:.1f})",
                "max_dense_similarity": max_sim,
                "results": [],
                "formatted_context": "",
            }

        # 3. Fusion Reciprocal Rank Fusion (RRF, k=60) + Bonus de correspondance exacte (article, code, binôme latin)
        rrf_scores: dict[str, float] = collections.defaultdict(float)
        payload_by_id: dict[str, dict] = {}

        for rank, (cid, sim, doc_txt, meta) in enumerate(zip(dense_ids, dense_sims, dense_docs, dense_metas), start=1):
            rrf_scores[cid] += 1.0 / (60 + rank)
            payload_by_id[cid] = {
                "chunk_id": cid,
                "text": doc_txt,
                "metadata": meta,
                "dense_similarity": sim,
                "bm25_score": 0.0,
            }

        for rank, (cid, b_score) in enumerate(bm25_hits, start=1):
            if cid in payload_by_id:
                rrf_scores[cid] += 1.15 / (60 + rank)  # Léger avantage RRF aux correspondances exactes
                payload_by_id[cid]["bm25_score"] = b_score
            elif b_score >= 9.5 and cid in self.chunks_by_id:
                # N'ajouter un résultat purement lexical que si son score BM25 est vraiment discriminant
                rrf_scores[cid] += 1.05 / (60 + rank)
                ch = self.chunks_by_id[cid]
                payload_by_id[cid] = {
                    "chunk_id": cid,
                    "text": ch["text"],
                    "metadata": {
                        "entity_id": ch.get("entity_id", ""),
                        "source_type": ch.get("source_type", "document"),
                        "category": ch.get("category", "general"),
                        "title": ch.get("title", ""),
                        "reference_code": ch.get("reference_code", ""),
                        "source_label": ch.get("source_label", "Archives Gabon"),
                        "year": ch.get("year", 2024),
                        "is_custom_json": ch.get("is_custom_json", False),
                    },
                    "dense_similarity": 0.0,
                    "bm25_score": b_score,
                }

        # Bonus de précision : numéro d'article exact ("Article 205"), code indicateur ("NY.GDP...") ou espèce latine
        art_match = re.search(r"\b(?:article|madde)\s+(\d+(?:er)?)\b", q_clean, re.IGNORECASE)
        target_art = art_match.group(1).lower() if art_match else None
        q_lower = q_clean.lower()

        for cid, item in payload_by_id.items():
            txt_low = item["text"].lower()
            title_low = (item["metadata"].get("title") or "").lower()
            eid_low = (item["metadata"].get("entity_id") or "").lower()
            if target_art and re.search(rf"\barticle\s+{re.escape(target_art)}\b", txt_low):
                rrf_scores[cid] += 0.035
            if eid_low and len(eid_low) >= 6 and eid_low in q_lower:
                rrf_scores[cid] += 0.045
            if title_low and len(title_low) >= 6 and title_low in q_lower:
                rrf_scores[cid] += 0.025
            if item["metadata"].get("is_custom_json") and item["bm25_score"] > 6.0:
                rrf_scores[cid] += 0.015  # Valorise les mises à jour récentes ajoutées via json_ingest/

        top_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)[:top_k]
        results = []
        context_blocks = []
        for rank, cid in enumerate(top_ids, start=1):
            info = payload_by_id[cid]
            meta = info["metadata"]
            citation = f"[{rank}] {meta.get('title', 'Source Gabon')}"
            if meta.get("reference_code"):
                citation += f" ({meta['reference_code']})"
            citation += f" — Catégorie: {meta.get('category', 'general')} | Source: {meta.get('source_label', 'Gabon')}"

            results.append({
                "rank": rank,
                "chunk_id": cid,
                "rrf_score": round(rrf_scores[cid], 5),
                "dense_similarity": info["dense_similarity"],
                "bm25_score": info["bm25_score"],
                "citation": citation,
                "metadata": meta,
                "text": info["text"],
            })
            context_blocks.append(f"Source {citation} :\n{info['text'][:950]}")

        # N'injecter au LLM que les 3 meilleurs passages les plus ciblés
        return {
            "is_ood_blocked": False,
            "max_dense_similarity": max_sim,
            "results": results,
            "formatted_context": "\n\n---\n\n".join(context_blocks[:3]),
        }
