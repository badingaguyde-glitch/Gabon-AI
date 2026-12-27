#!/usr/bin/env python3
"""
add_to_rag.py — Script d'ajout automatique de documents JSON sur le Gabon dans le RAG (ChromaDB + BM25) par catégorie.

Utilisation simple :
1. Déposez un ou plusieurs fichiers `.json` (ou `.jsonl`) dans `D:\\Bitirme-Projesi\\json_ingest\\documents\\`
   (directement à la racine de `documents/`, ou dans l'un des 17 sous-dossiers de catégories pré-créés).
2. Lancez simplement :
       python json_ingest/add_to_rag.py

Fonctionnalités :
- Reconnaît et route chaque entrée vers l'une des 17 catégories officielles du Gabon (`droit`, `biodiversite`,
  `environnement`, `economie`, `sante`, `social`, `demographie`, `education`, `administration`, `energie_mines`,
  `infrastructures_transport`, `agriculture`, `histoire`, `culture_tourisme`, `securite`, `geographie`, `general`).
- Si la catégorie n'est pas écrite dans le JSON, utilise le nom du sous-dossier parent ou la détecte automatiquement !
- Anti-doublon par empreinte SHA-256 (`ingestion_registry.json`) : ignore les fichiers inchangés, et met proprement
  à jour ChromaDB + BM25 si vous modifiez un fichier JSON existant.
"""

from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import chromadb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))

from categories import OFFICIAL_CATEGORIES, get_category_label_fr, resolve_category  # noqa: E402
from bm25_engine import PersistentBM25Index  # noqa: E402

# Import de la fonction d'indexation ChromaDB + BM25
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("init_vectordb", ROOT / "rag" / "02_init_vectordb.py")
_init_vdb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_init_vdb)


TEXT_KEYS = ("text", "texte", "content", "contenu", "description", "summary", "resume", "résumé", "body", "disposition")
TITLE_KEYS = ("title", "titre", "name", "nom", "scientific_name", "indicator_name", "law_number", "sujet")
CAT_KEYS = ("category", "categorie", "catégorie", "subtopic", "domaine", "theme", "thème")
REF_KEYS = ("reference_code", "reference", "article", "article_number", "indicator_code", "code", "iucn_status", "law_number")
SRC_KEYS = ("source", "source_label", "organisme", "author", "url")
LIST_WRAPPER_KEYS = ("documents", "items", "entries", "data", "articles", "facts", "species", "records")


def ensure_category_folders(docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    for cat_id in OFFICIAL_CATEGORIES:
        (docs_dir / cat_id).mkdir(parents=True, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def first_non_empty(obj: dict, keys: tuple[str, ...]) -> str:
    for k in keys:
        if k in obj and obj[k] is not None and str(obj[k]).strip():
            return str(obj[k]).strip()
    return ""


def split_long_text(text: str, max_chars: int = 1650, overlap_chars: int = 180) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    segments = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip() if current else para
        else:
            if current:
                segments.append(current)
                tail = current[-overlap_chars:] if len(current) > overlap_chars else current
                current = f"{tail}\n{para}".strip()
            else:
                # Paragraphe géant unique : découpe par tranches propres
                for i in range(0, len(para), max_chars - overlap_chars):
                    segments.append(para[i : i + max_chars])
                current = ""
    if current:
        segments.append(current)
    return segments


def extract_raw_entries(parsed_json, folder_category_hint: str | None) -> list[tuple[dict, str | None]]:
    """Déplie n'importe quelle structure JSON (objet, liste, wrapper, ou dict indexé par catégorie)."""
    entries: list[tuple[dict, str | None]] = []
    if isinstance(parsed_json, list):
        for item in parsed_json:
            if isinstance(item, dict):
                entries.append((item, folder_category_hint))
    elif isinstance(parsed_json, dict):
        # Cas A : Dictionnaire dont les clés sont directement des noms de catégories (ex: {"droit": [...], "sante": [...]})
        cat_keyed_found = False
        for k, v in parsed_json.items():
            if isinstance(v, list) and k.lower() not in LIST_WRAPPER_KEYS:
                resolved = resolve_category(k)
                if resolved != "general" or k.lower() == "general":
                    cat_keyed_found = True
                    for sub_item in v:
                        if isinstance(sub_item, dict):
                            entries.append((sub_item, k))
                        elif isinstance(sub_item, str) and sub_item.strip():
                            entries.append(({"text": sub_item.strip()}, k))
        if cat_keyed_found:
            return entries

        # Cas B : Dictionnaire wrapper {"category": "...", "documents": [...]}
        top_cat = first_non_empty(parsed_json, CAT_KEYS) or folder_category_hint
        for wk in LIST_WRAPPER_KEYS:
            if isinstance(parsed_json.get(wk), list):
                for sub_item in parsed_json[wk]:
                    if isinstance(sub_item, dict):
                        entries.append((sub_item, top_cat))
                return entries

        # Cas C : Objet documentaire unique
        entries.append((parsed_json, top_cat))
    return entries


def normalize_entry_to_chunks(
    item: dict,
    cat_hint: str | None,
    source_file: Path,
    file_hash_short: str,
    item_idx: int,
) -> list[dict]:
    title = first_non_empty(item, TITLE_KEYS) or source_file.stem.replace("_", " ")
    body = first_non_empty(item, TEXT_KEYS)

    # Si l'utilisateur a fourni un JSON structuré avec des paires clé-valeur personnalisées sans champ `text`,
    # on synthétise automatiquement toutes les informations concrètes en texte lisible !
    extra_lines = []
    ignored = set(TEXT_KEYS) | set(TITLE_KEYS) | set(CAT_KEYS) | {"id", "chunk_id"}
    for k, v in item.items():
        if k in ignored or v is None or v == "" or v == []:
            continue
        if isinstance(v, (dict, list)):
            v_str = json.dumps(v, ensure_ascii=False)
        else:
            v_str = str(v).strip()
        if v_str:
            extra_lines.append(f"{k} : {v_str}")

    if not body and extra_lines:
        body = "\n".join(extra_lines)
    elif body and extra_lines:
        body = body + "\n" + "\n".join(extra_lines)

    if not body or len(body.strip()) < 10:
        return []

    raw_cat = first_non_empty(item, CAT_KEYS) or cat_hint
    category = resolve_category(raw_cat, text_for_fallback=body, title_for_fallback=title)
    cat_label = get_category_label_fr(category)

    ref_code = first_non_empty(item, REF_KEYS)
    src_label = first_non_empty(item, SRC_KEYS) or f"Ajout JSON ({source_file.name})"
    year_val = item.get("year") or item.get("annee") or item.get("année") or 2026
    try:
        year_int = int(str(year_val)[:4])
    except ValueError:
        year_int = 2026

    source_type = (
        "law" if category == "droit"
        else ("species" if category == "biodiversite"
              else ("indicator" if "indicator_code" in item else "custom_json"))
    )

    entity_id = str(item.get("id") or item.get("entity_id") or f"CUSTOM-{file_hash_short}-{item_idx:04d}")
    segments = split_long_text(body)
    chunks = []

    for seg_idx, seg in enumerate(segments, start=1):
        header = f"[Gabon | {cat_label}] {title}"
        if ref_code:
            header += f" ({ref_code})"
        full_text = seg if seg.startswith("[Gabon") else f"{header}\n{seg}"
        cid = f"JSON-{file_hash_short}-{item_idx:04d}-P{seg_idx:02d}"

        chunks.append({
            "chunk_id": cid,
            "entity_id": entity_id,
            "source_type": source_type,
            "category": category,
            "title": title[:200],
            "reference_code": ref_code[:120],
            "source_label": src_label[:180],
            "year": year_int,
            "is_custom_json": True,
            "origin_json_file": str(source_file.relative_to(ROOT)).replace("\\", "/"),
            "text": full_text[:2200],
        })
    return chunks


def remove_chunks_from_rag(chunk_ids_to_remove: set[str], rag_dir: Path) -> list[dict]:
    """Supprime proprement d'anciens chunks d'un fichier JSON modifié ou supprimé."""
    chunks_path = rag_dir / "knowledge_chunks.jsonl"
    remaining = []
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row["chunk_id"] not in chunk_ids_to_remove:
                        remaining.append(row)
        with open(chunks_path, "w", encoding="utf-8") as f:
            for row in remaining:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    chroma_dir = rag_dir / "chroma_db"
    if chunk_ids_to_remove and chroma_dir.exists():
        client = chromadb.PersistentClient(path=str(chroma_dir))
        col = client.get_or_create_collection(name=_init_vdb.COLLECTION_NAME)
        col.delete(ids=list(chunk_ids_to_remove))
    return remaining


def print_categories_overview(rag_dir: Path) -> None:
    print("\n=== LES 17 CATÉGORIES OFFICIELLES DISPONIBLES DANS LE RAG GABONLLM ===")
    counts = collections.Counter()
    chunks_path = rag_dir / "knowledge_chunks.jsonl"
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    counts[json.loads(line).get("category", "general")] += 1
    for cid, info in OFFICIAL_CATEGORIES.items():
        print(f"  - {cid:<26} : {info['label_fr']} ({counts[cid]:,} passages indexés)")


def ingest_directory(target_dir: Path, force: bool = False) -> dict:
    rag_dir = ROOT / "rag"
    ingest_root = ROOT / "json_ingest"
    registry_path = ingest_root / "ingestion_registry.json"
    chunks_path = rag_dir / "knowledge_chunks.jsonl"

    if not chunks_path.exists():
        raise FileNotFoundError(
            "La base RAG initiale n'est pas encore générée. Lancez d'abord :\n"
            "  python rag/01_build_knowledge_chunks.py\n"
            "  python rag/02_init_vectordb.py"
        )

    registry: dict = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    # Découvrir tous les fichiers .json et .jsonl dans `target_dir`
    discovered_files = sorted(
        p for p in target_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl")
    )

    # Détecter si un fichier précédemment ingéré dans `documents/` a été supprimé par l'utilisateur
    current_rel_paths = {str(p.relative_to(ROOT)).replace("\\", "/") for p in discovered_files}
    stale_chunk_ids: set[str] = set()
    deleted_files = []
    for recorded_rel, meta in list(registry.items()):
        if recorded_rel.startswith("json_ingest/documents/") and recorded_rel not in current_rel_paths:
            stale_chunk_ids.update(meta.get("chunk_ids", []))
            deleted_files.append(recorded_rel)
            del registry[recorded_rel]

    new_chunks_to_upsert: list[dict] = []
    files_processed = 0
    files_skipped = 0

    for fpath in discovered_files:
        rel_key = str(fpath.relative_to(ROOT)).replace("\\", "/")
        raw_bytes = fpath.read_bytes()
        f_sha = sha256_bytes(raw_bytes)

        prev = registry.get(rel_key)
        if prev and prev.get("sha256") == f_sha and not force:
            files_skipped += 1
            continue

        # Si le fichier existait avec un autre contenu, marquer ses anciens chunks pour suppression
        if prev:
            stale_chunk_ids.update(prev.get("chunk_ids", []))

        # Vérifier si le fichier est placé dans un sous-dossier portant le nom d'une catégorie
        parent_name = fpath.parent.name
        folder_cat_hint = parent_name if parent_name in OFFICIAL_CATEGORIES else None

        if fpath.suffix.lower() == ".jsonl":
            parsed = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        else:
            parsed = json.loads(raw_bytes.decode("utf-8"))

        raw_entries = extract_raw_entries(parsed, folder_cat_hint)
        file_chunks = []
        for idx, (entry_dict, cat_hint) in enumerate(raw_entries, start=1):
            file_chunks.extend(
                normalize_entry_to_chunks(entry_dict, cat_hint, fpath, f_sha[:10], idx)
            )

        if file_chunks:
            new_chunks_to_upsert.extend(file_chunks)
            registry[rel_key] = {
                "sha256": f_sha,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
                "chunks_count": len(file_chunks),
                "categories": sorted({c["category"] for c in file_chunks}),
                "chunk_ids": [c["chunk_id"] for c in file_chunks],
            }
            files_processed += 1

    if not stale_chunk_ids and not new_chunks_to_upsert:
        print(f"[JSON_INGEST] Aucun nouveau fichier JSON à indexer ({files_skipped} fichier(s) déjà à jour).")
        return {
            "files_processed": 0,
            "files_skipped": files_skipped,
            "files_deleted": 0,
            "chunks_added": 0,
            "by_category": {},
        }

    # Nettoyer les éventuels anciens chunks modifiés/supprimés
    all_chunks = remove_chunks_from_rag(stale_chunk_ids, rag_dir)

    # Ajouter les nouveaux chunks au catalogue maître `rag/knowledge_chunks.jsonl`
    if new_chunks_to_upsert:
        all_chunks.extend(new_chunks_to_upsert)
        with open(chunks_path, "w", encoding="utf-8") as f:
            for ch in all_chunks:
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Mettre à jour ChromaDB (encode uniquement les nouveaux chunks) + resynchroniser BM25
    vdb_stats = _init_vdb.index_chunks_into_rag(
        chunks=new_chunks_to_upsert,
        chroma_dir=rag_dir / "chroma_db",
        bm25_path=rag_dir / "bm25_index.json",
        all_chunks_for_bm25=all_chunks,
        force_upsert=True,
    )

    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    cat_breakdown = collections.Counter(c["category"] for c in new_chunks_to_upsert)

    print("\n" + "=" * 70)
    print("[JSON_INGEST] SYNCHRONISATION TERMINÉE AVEC SUCCÈS DANS CHROMADB + BM25")
    print("=" * 70)
    print(f"  Fichiers JSON traités/mis à jour : {files_processed}")
    print(f"  Fichiers JSON inchangés ignorés  : {files_skipped}")
    if deleted_files:
        print(f"  Fichiers retirés nettoyés du RAG : {len(deleted_files)}")
    print(f"  Nouveaux passages ajoutés au RAG : {len(new_chunks_to_upsert)}")
    print(f"  Répartition par catégorie        : {dict(cat_breakdown)}")
    print(f"  Total vecteurs dans ChromaDB     : {vdb_stats['total_chroma_vectors']:,}")
    print("=" * 70)

    return {
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "files_deleted": len(deleted_files),
        "chunks_added": len(new_chunks_to_upsert),
        "by_category": dict(cat_breakdown),
        "total_chroma_vectors": vdb_stats["total_chroma_vectors"],
    }


def main():
    parser = argparse.ArgumentParser(description="Ajoute automatiquement les documents JSON au RAG GabonLLM par catégorie")
    parser.add_argument(
        "--dir",
        type=str,
        default=str(ROOT / "json_ingest" / "documents"),
        help="Dossier contenant les fichiers .json / .jsonl à ingérer (défaut: json_ingest/documents)",
    )
    parser.add_argument("--force", action="store_true", help="Forcer la ré-indexation même si le fichier JSON n'a pas changé")
    parser.add_argument("--list-categories", action="store_true", help="Afficher les 17 catégories disponibles et leurs compteurs")
    args = parser.parse_args()

    docs_dir = Path(args.dir)
    if docs_dir == ROOT / "json_ingest" / "documents":
        ensure_category_folders(docs_dir)

    if args.list_categories:
        print_categories_overview(ROOT / "rag")
        return

    ingest_directory(docs_dir, force=args.force)


if __name__ == "__main__":
    main()
