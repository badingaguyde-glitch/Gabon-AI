#!/usr/bin/env python3
"""
prepare_eval_bundle.py — Prépare l'archive légère `evaluation/colab_eval_bundle.zip` pour le benchmark comparatif Colab.

Contient :
1. `sft_test.jsonl` (les 251 questions du Test Set étanche v1.2)
2. `gabon_rag_passages.jsonl` (base documentaire consolidée du Gabon : articles de loi, fiches espèces,
   séries Banque Mondiale et passages documentaires de `datasets/rag_chunks.jsonl` + `training/data/cpt_*.jsonl`)
   permettant de tester également le Palier 4 (`GabonLLM CPT + SFT v1.2 + RAG Hybride`) sur les mêmes 251 questions !
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parent.parent
    sft_test_path = root / "training" / "data" / "sft_test.jsonl"
    assert sft_test_path.exists(), f"Introuvable : {sft_test_path}"

    passages = []
    seen = set()

    def add_passage(pid: str, title: str, category: str, text: str):
        t = (text or "").strip()
        if len(t) < 40:
            return
        h = hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]
        if h in seen:
            return
        seen.add(h)
        passages.append({
            "passage_id": pid,
            "title": (title or "")[:160],
            "category": category or "general",
            "text": t[:1600],
        })

    # 1. Passages RAG fins (articles de loi avec numéros exacts, séries d'indicateurs, extraits de documents Gabon)
    rag_chunks_path = root / "datasets" / "rag_chunks.jsonl"
    if rag_chunks_path.exists():
        with open(rag_chunks_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                meta = row.get("metadata", {})
                if meta.get("country", "Gabon") != "Gabon":
                    continue
                cid = row.get("id") or meta.get("chunk_id") or f"RAG_{idx:05d}"
                title = row.get("title") or meta.get("title") or meta.get("doc_id") or ""
                add_passage(cid, str(title), meta.get("category", "general"), row.get("text", ""))

    # 2. Fiches espèces et corpus CPT propres (français/anglais)
    for split_file in ("cpt_train.jsonl", "cpt_val.jsonl", "cpt_test.jsonl"):
        p = root / "training" / "data" / split_file
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    add_passage(
                        row["entity_id"],
                        row.get("title", ""),
                        row.get("subtopic", "general"),
                        row.get("text", ""),
                    )

    eval_dir = root / "evaluation"
    passages_path = eval_dir / "gabon_rag_passages.jsonl"
    with open(passages_path, "w", encoding="utf-8") as f:
        for psg in passages:
            f.write(json.dumps(psg, ensure_ascii=False) + "\n")

    zip_path = eval_dir / "colab_eval_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(sft_test_path, arcname="sft_test.jsonl")
        zf.write(passages_path, arcname="gabon_rag_passages.jsonl")

    # Nettoyer le fichier temporaire non zippé pour garder `evaluation/` propre
    passages_path.unlink(missing_ok=True)

    mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PREPARE_EVAL] Passages Gabon indexés dans le bundle : {len(passages):,}")
    print(f"[PREPARE_EVAL] Bundle créé : {zip_path} ({mb:.2f} Mo)")


if __name__ == "__main__":
    main()
