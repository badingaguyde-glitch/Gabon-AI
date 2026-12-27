#!/usr/bin/env python3
"""
bm25_engine.py — Index inversé Okapi BM25 léger, rapide et persistant (0 dépendance externe).

Conçu pour compléter ChromaDB (recherche vectorielle multilingue) par un verrouillage lexical exact
sur les numéros d'articles ("Article 205"), numéros de lois ("026/2025"), codes Banque Mondiale
("NY.GDP.MKTP.KD.ZG") et binômes latins ("Pan troglodytes", "Loxodonta cyclotis").
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import re
import unicodedata


TOKEN_RE = re.compile(r"[a-z0-9]{2,}(?:[._/-][a-z0-9]+)*")

STOPWORDS_LIGHT = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "au", "aux", "en", "dans",
    "sur", "par", "pour", "avec", "est", "sont", "que", "qui", "quoi", "quel", "quelle", "quels",
    "the", "and", "of", "in", "to", "for", "is", "was", "what", "which", "how",
    "bir", "ve", "ile", "bu", "ne", "nedir", "göre", "olan", "için",
}


def tokenize_lexical(text: str) -> list[str]:
    if not text:
        return []
    norm = unicodedata.normalize("NFKD", text.lower())
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch))
    tokens = TOKEN_RE.findall(norm)
    return [t for t in tokens if t not in STOPWORDS_LIGHT]


class PersistentBM25Index:
    """Index inversé Okapi BM25 sérialisable en JSON et interrogeable en < 5 ms."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_cats: list[str] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 1.0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, int]]] = {}

    def build(self, chunks: list[dict]) -> None:
        self.doc_ids = []
        self.doc_cats = []
        self.doc_lens = []
        df_counts: dict[str, int] = collections.defaultdict(int)
        temp_postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)

        for idx, ch in enumerate(chunks):
            cid = ch["chunk_id"]
            cat = ch.get("category", "general")
            searchable = f"{ch.get('title', '')} {ch.get('reference_code', '')} {ch.get('entity_id', '')} {ch.get('text', '')}"
            toks = tokenize_lexical(searchable)
            tf = collections.Counter(toks)

            self.doc_ids.append(cid)
            self.doc_cats.append(cat)
            self.doc_lens.append(len(toks))

            for term, freq in tf.items():
                df_counts[term] += 1
                temp_postings[term].append((idx, freq))

        n_docs = max(1, len(self.doc_ids))
        self.avgdl = (sum(self.doc_lens) / n_docs) if self.doc_lens else 1.0
        self.idf = {
            term: round(math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)), 5)
            for term, df in df_counts.items()
        }
        self.postings = dict(temp_postings)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "doc_ids": self.doc_ids,
            "doc_cats": self.doc_cats,
            "doc_lens": self.doc_lens,
            "idf": self.idf,
            "postings": self.postings,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "PersistentBM25Index":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        inst = cls(k1=data.get("k1", 1.5), b=data.get("b", 0.75))
        inst.avgdl = data.get("avgdl", 1.0)
        inst.doc_ids = data["doc_ids"]
        inst.doc_cats = data["doc_cats"]
        inst.doc_lens = data["doc_lens"]
        inst.idf = data["idf"]
        inst.postings = {k: [(int(d), int(fr)) for d, fr in v] for k, v in data["postings"].items()}
        return inst

    def search(self, query: str, top_k: int = 15, category: str | None = None) -> list[tuple[str, float]]:
        q_toks = tokenize_lexical(query)
        if not q_toks or not self.doc_ids:
            return []

        scores: dict[int, float] = collections.defaultdict(float)
        k1 = self.k1
        b = self.b
        avgdl = max(1.0, self.avgdl)

        for term in set(q_toks):
            idf = self.idf.get(term)
            if not idf:
                continue
            for doc_idx, freq in self.postings.get(term, ()):
                if category and self.doc_cats[doc_idx] != category:
                    continue
                dl = self.doc_lens[doc_idx]
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += idf * ((freq * (k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.doc_ids[idx], round(sc, 4)) for idx, sc in ranked]
