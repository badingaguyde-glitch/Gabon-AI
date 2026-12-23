#!/usr/bin/env python3
"""retriever.py — recherche hybride (dense + BM25) avec citations strictes.

POURQUOI UNE RECHERCHE HYBRIDE
    La recherche dense seule échoue systématiquement sur les requêtes exactes,
    qui sont pourtant les plus fréquentes dans ce domaine :

        « article 42 du Code forestier »   -> un numéro d'article n'a pas de
                                              signature sémantique distinctive
        « SL.UEM.TOTL.ZS »                 -> un code d'indicateur est opaque
                                              pour un modèle d'embedding
        « Loxodonta cyclotis »             -> un binôme latin rare est souvent
                                              hors vocabulaire

    Inversement, BM25 seul échoue dès que la question est reformulée, et surtout
    dès qu'elle change de langue : une question turque ne partage aucun mot avec
    un article de loi français.

    Les deux sont donc fusionnés par *Reciprocal Rank Fusion* (RRF), qui combine
    des rangs plutôt que des scores. C'est le point important : les scores dense
    (cosinus, borné) et BM25 (non borné) ne sont pas comparables, et les
    normaliser introduit un biais dépendant du lot de résultats. RRF évite ce
    problème.

CITATIONS
    Chaque passage renvoyé porte ses métadonnées de provenance (``doc_id``,
    ``article_number``, ``law_number``, ``species_id``, ``source``), et
    ``format_context()`` produit un bloc de contexte numéroté que le modèle est
    incité à citer par ``[1]``, ``[2]``… C'est ce qui rend les réponses
    vérifiables par le jury.

Usage
    python rag/retriever.py --query "Que prévoit le Code forestier sur les concessions ?"
    python rag/retriever.py --query "What is the IUCN status of the mandrill?" --k 5
    python rag/retriever.py --query "article 42" --mode lexical
    python rag/retriever.py --self-test        # vérifie BM25 sans embeddings
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import pickle
import re
from pathlib import Path
import sys

RAG_DIR = Path(__file__).resolve().parent
INDEX_DIR = RAG_DIR / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"
MANIFEST_PATH = INDEX_DIR / "manifest.json"
COLLECTION_NAME = "gabon_knowledge"

sys.path.insert(0, str(RAG_DIR))
from build_index import bm25_tokenize, E5_FAMILY   # noqa: E402

#: Constante de la fusion RRF. 60 est la valeur de la publication d'origine
#: (Cormack et al., 2009) ; elle amortit l'influence des tout premiers rangs.
RRF_K = 60

#: Nombre de passages retenus par défaut.
#:
#: Mesuré sur les 1 281 valeurs numériques attendues du jeu de test : le
#: rappel de la recherche passe de 86,0 % à k=4 à **91,3 % à k=8**, puis
#: 93,8 % à k=12 et 95,2 % à k=16. Le gain s'amortit tandis que le contexte
#: double de taille à chaque palier — et un contexte long dilue l'attention du
#: modèle, en plus de ralentir la génération sur une machine sans GPU. k=8 est
#: le compromis retenu.
DEFAULT_K = 8

#: Seuil de similarité cosinus, **par langue de la question**.
#:
#: Pourquoi par langue : le corpus est en français. Une question turque qui
#: l'interroge obtient structurellement une similarité plus basse qu'une
#: question française portant sur le même fait — 0,83 contre 0,90. Un seuil
#: unique refuserait les questions turques légitimes, c'est-à-dire exactement
#: la promesse multilingue du projet.
#:
#: Calibrage : **sur le jeu de validation uniquement**, en prenant le point
#: médian entre la plus forte similarité hors domaine et la plus faible
#: similarité du domaine. Les deux nuages y sont entièrement séparés dans les
#: trois langues. Vérification ensuite sur le jeu de test, jamais employé pour
#: le calibrage : **100 % du hors domaine rejeté, 97,5 % du domaine conservé**.
#:
#: À quoi cela répond : sans seuil, la recherche ne revient *jamais* vide. Sur
#: les 311 requêtes de la première évaluation RAG, aucune n'a renvoyé zéro
#: passage — pas même « quel est le cours de l'action Apple ». Le modèle, à qui
#: l'invite ordonne de s'appuyer sur les extraits fournis, répondait au lieu de
#: refuser : la discipline de domaine tombait de 0,636 à 0,398.
RELEVANCE_THRESHOLDS = {"fr": 0.843, "en": 0.816, "tr": 0.811}

#: Seuil appliqué quand la langue n'est pas reconnue : le plus permissif, pour
#: qu'une défaillance de la détection n'entraîne jamais un refus injustifié.
FALLBACK_THRESHOLD = min(RELEVANCE_THRESHOLDS.values())


def best_similarity(passages: list) -> float:
    """Plus forte similarité cosinus parmi les passages, 0.0 si indisponible."""
    values = [p.dense_similarity for p in passages if p.dense_similarity is not None]
    return max(values) if values else 0.0


def relevance_threshold(query: str) -> float:
    """Seuil applicable à cette question, d'après la langue détectée."""
    try:
        from query_language import detect_query_language
    except ImportError:                                      # pragma: no cover
        from rag.query_language import detect_query_language
    return RELEVANCE_THRESHOLDS.get(detect_query_language(query), FALLBACK_THRESHOLD)


def assess_relevance(query: str, passages: list) -> dict:
    """Le corpus contient-il réellement de quoi répondre à cette question ?

    Renvoie le verdict et les éléments qui l'ont produit, afin que l'API
    puisse les exposer : une décision de refus doit rester vérifiable.

    Si l'index vectoriel est indisponible, le verdict est positif. Mieux vaut
    répondre à partir du seul contexte lexical que refuser tout en bloc à cause
    d'une dépendance manquante.
    """
    threshold = relevance_threshold(query)
    similarity = best_similarity(passages)
    dense_absent = bool(passages) and all(p.dense_similarity is None for p in passages)
    in_domain = bool(passages) and (dense_absent or similarity >= threshold)
    return {
        "in_domain": in_domain,
        "similarity": round(similarity, 4),
        "threshold": threshold,
        "n_passages": len(passages),
        "dense_available": not dense_absent and bool(passages),
    }


def is_in_domain(passages: list, threshold: float | None = None) -> bool:
    """Variante booléenne, pour les appels qui n'ont pas la question sous la main."""
    if not passages:
        return False
    if all(p.dense_similarity is None for p in passages):
        return True
    return best_similarity(passages) >= (FALLBACK_THRESHOLD if threshold is None
                                         else threshold)


@dataclass
class Passage:
    """Un passage retrouvé, avec sa provenance."""
    id: str
    text: str
    metadata: dict
    dense_rank: int | None = None
    lexical_rank: int | None = None
    score: float = 0.0
    #: Similarité cosinus brute renvoyée par l'index vectoriel, dans [0, 1].
    #:
    #: ``score`` est un score RRF : il combine des **rangs**, donc sa valeur
    #: absolue ne dit rien de la pertinence — le premier résultat d'une requête
    #: absurde obtient à peu près le même score que celui d'une bonne requête.
    #: Impossible d'en tirer un seuil. La similarité cosinus, elle, est absolue
    #: et comparable d'une requête à l'autre : c'est elle qui permet de décider
    #: si le corpus contient réellement quelque chose sur le sujet.
    dense_similarity: float | None = None

    def citation(self) -> str:
        """Référence lisible, adaptée au type de source."""
        m = self.metadata
        kind = m.get("kind")
        if kind == "law_article":
            law = m.get("law_number") or m.get("doc_id") or "texte juridique"
            return f"{law}, {m.get('article_number', 'article ?')} ({m.get('doc_id', '')})"
        if kind == "species":
            status = f", UICN {m['iucn_status']}" if m.get("iucn_status") else ""
            return f"{m.get('scientific_name', 'espèce')}{status} ({m.get('species_id', '')})"
        title = m.get("title") or m.get("doc_id") or self.id
        source = m.get("source")
        return f"{title}" + (f" — {source}" if source else "")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "citation": self.citation(),
            "score": round(self.score, 6),
            "dense_similarity": (round(self.dense_similarity, 6)
                                 if self.dense_similarity is not None else None),
            "dense_rank": self.dense_rank,
            "lexical_rank": self.lexical_rank,
            "metadata": self.metadata,
            "text": self.text,
        }


class BM25Index:
    """Index lexical chargé depuis le pickle produit par build_index.py."""

    def __init__(self, payload: dict):
        idx = payload["index"]
        self.ids: list[str] = idx["ids"]
        self.doc_lengths: list[int] = idx["doc_lengths"]
        self.avgdl: float = idx["avgdl"]
        self.idf: dict[str, float] = idx["idf"]
        self.postings: dict[str, list] = idx["postings"]
        self.passages: list[dict] = payload["passages"]
        self.by_id = {p["id"]: p for p in self.passages}

    @classmethod
    def load(cls, path: Path = BM25_PATH) -> "BM25Index":
        if not path.exists():
            raise FileNotFoundError(
                f"Index BM25 absent : {path}. Lancez d'abord python rag/build_index.py"
            )
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def search(self, query: str, k: int = 10, *, k1: float = 1.5,
               b: float = 0.75) -> list[tuple[str, float]]:
        """BM25 Okapi classique."""
        tokens = bm25_tokenize(query)
        scores: dict[int, float] = {}
        for term in tokens:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf.get(term, 0.0)
            for doc_idx, freq in postings:
                dl = self.doc_lengths[doc_idx]
                denom = freq + k1 * (1 - b + b * dl / max(self.avgdl, 1e-9))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (freq * (k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(self.ids[i], s) for i, s in ranked]


@dataclass
class HybridRetriever:
    """Combine recherche dense (ChromaDB) et lexicale (BM25) par RRF."""

    embedding_model: str = "BAAI/bge-m3"
    bm25: BM25Index | None = None
    _collection = None
    _encoder = None
    _dense_available: bool = field(default=False)

    def __post_init__(self):
        if self.bm25 is None:
            self.bm25 = BM25Index.load()
        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.embedding_model = manifest.get("embedding_model", self.embedding_model)

            # Un index vectoriel partiel est pire qu'aucun index : il répond,
            # mais en ignorant une partie du corpus, sans que rien ne le signale.
            # Le drapeau est posé par build_index.py à la fin de l'indexation.
            indexed = manifest.get("vector_indexed", 0)
            total = manifest.get("total_passages", 0)
            if indexed and total and not manifest.get("complete", indexed >= total):
                print(f"[RAG] AVERTISSEMENT : index vectoriel INCOMPLET "
                      f"({indexed}/{total} passages). Les réponses ignoreront "
                      f"une partie du corpus.")
                print(f"[RAG] Terminez-le : "
                      f"python rag/build_index.py --resume "
                      f"--embedding-model {self.embedding_model}")

    # -- index dense --------------------------------------------------------

    def _ensure_dense(self) -> bool:
        """Charge paresseusement ChromaDB et l'encodeur. False si indisponible."""
        if self._dense_available:
            return True
        if not CHROMA_DIR.exists():
            return False
        try:
            import chromadb
            from chromadb.config import Settings
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("[RAG] chromadb / sentence-transformers absents : "
                  "recherche lexicale seule.")
            return False
        try:
            client = chromadb.PersistentClient(
                path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
            object.__setattr__(self, "_collection", client.get_collection(COLLECTION_NAME))
            object.__setattr__(self, "_encoder", SentenceTransformer(self.embedding_model))
            object.__setattr__(self, "_dense_available", True)
            return True
        except Exception as exc:
            print(f"[RAG] Index vectoriel inutilisable ({exc}) : recherche lexicale seule.")
            return False

    #: Identifiants structurés reconnus dans une requête.
    _ID_PATTERNS = (
        re.compile(r"\b(SPECIES-\d{6})\b", re.I),
        re.compile(r"\b(LAW-\d{4})\b", re.I),
        re.compile(r"\b(SRC-\d{6})\b", re.I),
        re.compile(r"\b([A-Z]{2}\.[A-Z0-9.]{3,})\b"),
    )

    def _exact_metadata_lookup(self, query: str) -> list[str]:
        """Passages dont une métadonnée correspond exactement à un identifiant cité.

        Ni la recherche dense ni BM25 ne traitent correctement ce cas. Les
        identifiants (``SPECIES-000023``, ``LAW-0010``, ``SL.UEM.TOTL.ZS``)
        figurent dans les métadonnées mais pas dans le texte indexé : BM25 ne
        les voit donc pas, et un modèle d'embedding n'a aucune représentation
        utile d'une chaîne opaque. Une requête portant un identifiant renvoyait
        ainsi des fiches voisines — le pire résultat possible, car plausible.

        Cette recherche directe en métadonnées corrige le cas sans exiger une
        réindexation de trois heures.
        """
        wanted: set[str] = set()
        for pattern in self._ID_PATTERNS:
            wanted.update(m.upper() for m in pattern.findall(query or ""))
        if not wanted:
            return []

        hits = []
        for passage in self.bm25.passages:
            meta = passage["metadata"]
            values = {str(meta.get(key, "")).upper()
                      for key in ("species_id", "doc_id", "law_number", "subcategory")}
            values.add(passage["id"].upper())
            if values & wanted:
                hits.append(passage["id"])
            if len(hits) >= 10:
                break
        return hits

    def _dense_search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._ensure_dense():
            return []
        is_e5 = any(tag in self.embedding_model.lower() for tag in E5_FAMILY)
        text = f"query: {query}" if is_e5 else query
        vector = self._encoder.encode([text], normalize_embeddings=True)[0]
        res = self._collection.query(query_embeddings=[vector.tolist()], n_results=k)
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        # ChromaDB renvoie une distance cosinus : on la convertit en similarité.
        return [(pid, 1.0 - float(d)) for pid, d in zip(ids, distances)]

    # -- recherche ----------------------------------------------------------

    def search(self, query: str, k: int = 5, *, mode: str = "hybrid",
               candidates: int = 30, kind: str | None = None) -> list[Passage]:
        """Renvoie les ``k`` meilleurs passages.

        ``mode`` : ``hybrid`` (défaut), ``dense`` ou ``lexical``.
        ``kind``  : filtre optionnel (``law_article``, ``species``, ``document``).
        """
        exact = self._exact_metadata_lookup(query) if mode == "hybrid" else []
        dense = self._dense_search(query, candidates) if mode in ("hybrid", "dense") else []
        lexical = self.bm25.search(query, candidates) if mode in ("hybrid", "lexical") else []

        if mode == "dense" and not dense:
            print("[RAG] Index dense indisponible : repli sur BM25.")
            lexical = self.bm25.search(query, candidates)

        dense_rank = {pid: i + 1 for i, (pid, _) in enumerate(dense)}
        dense_similarity = {pid: sim for pid, sim in dense}
        lexical_rank = {pid: i + 1 for i, (pid, _) in enumerate(lexical)}

        # Reciprocal Rank Fusion : score = somme de 1 / (K + rang).
        fused: dict[str, float] = {}
        for pid, rank in dense_rank.items():
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (RRF_K + rank)
        for pid, rank in lexical_rank.items():
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (RRF_K + rank)

        # Une correspondance exacte d'identifiant passe devant tout le reste :
        # qui demande SPECIES-000023 veut cette fiche, pas une fiche voisine.
        for pid in exact:
            fused[pid] = fused.get(pid, 0.0) + 1.0

        out: list[Passage] = []
        for pid, score in sorted(fused.items(), key=lambda kv: -kv[1]):
            row = self.bm25.by_id.get(pid)
            if row is None:
                continue
            if kind and row["metadata"].get("kind") != kind:
                continue
            out.append(Passage(
                id=pid, text=row["text"], metadata=row["metadata"],
                dense_rank=dense_rank.get(pid), lexical_rank=lexical_rank.get(pid),
                score=score, dense_similarity=dense_similarity.get(pid),
            ))
            if len(out) >= k:
                break
        return out

    # -- mise en forme du contexte -----------------------------------------

    @staticmethod
    def format_context(passages: list[Passage], *, max_chars: int = 6000) -> str:
        """Bloc de contexte numéroté, prêt à être injecté dans l'invite."""
        blocks, used = [], 0
        for i, p in enumerate(passages, start=1):
            body = p.text.strip()
            header = f"[{i}] {p.citation()}"
            block = f"{header}\n{body}"
            if used + len(block) > max_chars:
                remaining = max_chars - used - len(header) - 2
                if remaining < 200:
                    break
                block = f"{header}\n{body[:remaining]}…"
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    @staticmethod
    def build_prompt(question: str, passages: list[Passage],
                     response_language: str = "fr") -> str:
        """Invite RAG avec consigne de citation et interdiction d'extrapoler."""
        lang_names = {"fr": "français", "en": "anglais", "tr": "turc"}
        context = HybridRetriever.format_context(passages)
        return (
            "Voici des extraits de la base documentaire gabonaise :\n\n"
            f"{context}\n\n"
            "---\n"
            f"Question : {question}\n\n"
            "Consignes :\n"
            f"- Réponds en {lang_names.get(response_language, 'français')}.\n"
            "- Appuie-toi uniquement sur les extraits ci-dessus.\n"
            "- Cite tes sources entre crochets, par exemple [1] ou [2].\n"
            "- Si les extraits ne contiennent pas la réponse, dis-le clairement "
            "au lieu d'inventer.\n"
            "- Les textes de loi gabonais font foi en français : cite-les dans "
            "leur langue d'origine même si tu réponds dans une autre langue.\n"
        )


# ---------------------------------------------------------------------------

def self_test() -> int:
    """Vérifie BM25 et la fusion RRF, sans embeddings ni GPU."""
    print("Auto-test du moteur de recherche :")
    if not BM25_PATH.exists():
        print(f"  IGNORÉ : index absent ({BM25_PATH}).")
        print("  Lancez d'abord : python rag/build_index.py --dry-run")
        return 0

    retriever = HybridRetriever()
    n = len(retriever.bm25.passages)
    print(f"  OK   index chargé : {n} passages")

    ok = True
    queries = [
        ("article 1", "law_article"),
        ("Loxodonta", None),
        ("parc national", None),
    ]
    for query, kind in queries:
        hits = retriever.search(query, k=3, mode="lexical", kind=kind)
        good = len(hits) > 0
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} « {query} » -> {len(hits)} résultats")
        for h in hits[:2]:
            print(f"         [{h.score:.5f}] {h.citation()[:84]}")

    hits = retriever.search("Code forestier concession", k=3, mode="lexical")
    if hits:
        ctx = HybridRetriever.format_context(hits, max_chars=600)
        good = ctx.startswith("[1]") and len(ctx) <= 700
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} format_context respecte la limite "
              f"({len(ctx)} caractères)")
        prompt = HybridRetriever.build_prompt("Question test ?", hits, "tr")
        good = "turc" in prompt and "[1]" in prompt
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} build_prompt applique la langue demandée")

    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=("hybrid", "dense", "lexical"), default="hybrid")
    parser.add_argument("--kind", choices=("law_article", "species", "document",
                                           "corpus_segment"))
    parser.add_argument("--show-prompt", action="store_true",
                        help="Afficher l'invite RAG complète")
    parser.add_argument("--language", default="fr", choices=("fr", "en", "tr"))
    parser.add_argument("--json", action="store_true", help="Sortie JSON")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not args.query:
        parser.error("Indiquez --query ou --self-test.")

    retriever = HybridRetriever()
    hits = retriever.search(args.query, k=args.k, mode=args.mode, kind=args.kind)

    if args.json:
        print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2))
        return 0

    print(f"Requête : {args.query}")
    print(f"Mode    : {args.mode} | {len(hits)} résultats\n")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] score={h.score:.5f} dense={h.dense_rank} lexical={h.lexical_rank}")
        print(f"    {h.citation()}")
        print(f"    {h.text[:260].strip()}...\n")

    if args.show_prompt:
        print("=" * 78)
        print(HybridRetriever.build_prompt(args.query, hits, args.language))
    return 0


if __name__ == "__main__":
    sys.exit(main())
