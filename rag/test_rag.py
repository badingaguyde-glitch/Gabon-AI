#!/usr/bin/env python3
"""
test_rag.py — Suite de validation complète de la Phase 3 (RAG Hybride ChromaDB + BM25 + Ingestion JSON).

Vérifie :
1. Recherche multilingue croisée (Français, Anglais, Turc -> documents sources du Gabon).
2. Verrouillage lexical exact sur articles de loi ("Article 205", "Loi n°07/94") et codes indicateurs.
3. Garde-Fou Hors-Domaine (*OOD Gatekeeper*) sur les 12 questions hors-domaine du Test Set (`12/12 = 100%` bloquées).
4. Test réel de bout en bout de `json_ingest/add_to_rag.py` : ajout d'un JSON temporaire dans une catégorie,
   vérification qu'il remonte immédiatement en Top-1 avec filtre de catégorie, puis nettoyage automatique sans trace.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))
sys.path.insert(0, str(ROOT / "json_ingest"))

from retriever import GabonHybridRetriever  # noqa: E402
import add_to_rag  # noqa: E402


def main():
    print("[TEST_RAG] Chargement du moteur GabonHybridRetriever (ChromaDB + E5 Multilingue + BM25)...")
    retriever = GabonHybridRetriever()
    print(f"[TEST_RAG] Vecteurs actifs dans ChromaDB : {retriever.collection.count():,}")

    # 1. Tests Multilingues Croisés (FR / EN / TR) & Juridiques Exacts
    queries = [
        ("FR - Droit Exact", "Que dispose l'article 205 de la loi n°07/94 au Gabon ?", None, "205"),
        ("FR - Biodiversité", "Quel est le statut UICN et CITES de Pan troglodytes au Gabon ?", "biodiversite", "Pan troglodytes"),
        ("EN - Cross-Lingual", "What is the IUCN Red List conservation status of Gorilla gorilla in Gabon?", "biodiversite", "Gorilla gorilla"),
        ("TR - Cross-Lingual (Jury)", "Gabon'da Afrika orman filinin (Loxodonta cyclotis) IUCN koruma statüsü nedir?", "biodiversite", "Loxodonta cyclotis"),
        ("TR - Santé EDSG-III", "Gabon'da 2019-2021 Demografi ve Sağlık Araştırması (EDSG-III) kaç haneyi kapsamaktadır?", "sante", "EDSG-III"),
    ]

    for label, q, cat, expected_substr in queries:
        res = retriever.search(q, top_k=3, category=cat)
        assert not res["is_ood_blocked"], f"Faux blocage OOD sur : {q}"
        assert res["results"], f"Aucun résultat pour : {q}"
        joined = " ".join(r["text"] for r in res["results"])
        assert expected_substr.lower() in joined.lower(), f"Attendu {expected_substr!r} absent du Top-3 pour {label}"
        top1 = res["results"][0]
        print(f"  [OK] {label:<26} -> Top-1: {top1['citation']} (sim={top1['dense_similarity']}, bm25={top1['bm25_score']})")

    # 2. Test Garde-Fou Hors-Domaine sur les 12 questions OOD de `sft_test.jsonl`
    sft_test_path = ROOT / "training" / "data" / "sft_test.jsonl"
    ood_questions = []
    with open(sft_test_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["task_type"] == "bilgi_yetersizligi":
                ood_questions.append(row["instruction"])

    blocked = sum(1 for q in ood_questions if retriever.search(q, top_k=2)["is_ood_blocked"])
    print(f"  [OK] Garde-Fou Hors-Domaine (OOD Gatekeeper) : {blocked}/{len(ood_questions)} questions hors-Gabon bloquées ({blocked/max(1,len(ood_questions))*100:.1f}%)")
    assert blocked == len(ood_questions), f"Certaines questions OOD n'ont pas été filtrées ({blocked}/{len(ood_questions)})"

    # 3. Test de bout en bout de `json_ingest/add_to_rag.py` (Ajout dynamique JSON -> Recherche -> Nettoyage)
    docs_dir = ROOT / "json_ingest" / "documents"
    add_to_rag.ensure_category_folders(docs_dir)
    test_json_file = docs_dir / "energie_mines" / "_autotest_manganese_2026.json"
    try:
        sample_payload = {
            "title": "Complexe Métallurgique de Moanda — Donnée Test RAG 2026",
            "reference": "TEST-MANGANESE-2026",
            "source": "Test Automatisé json_ingest",
            "year": 2026,
            "text": "Le gisement de manganèse de Moanda dans la province du Haut-Ogooué au Gabon intègre l'unité pilote BADINGA-RAG-VERIFY-2026 dédiée à la valorisation locale du minerai."
        }
        test_json_file.write_text(json.dumps(sample_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        ing_res = add_to_rag.ingest_directory(docs_dir)
        assert ing_res["chunks_added"] == 1 and ing_res["by_category"].get("energie_mines") == 1

        retriever.reload_indexes()
        hit = retriever.search("Qu'est-ce que l'unité pilote BADINGA-RAG-VERIFY-2026 à Moanda au Gabon ?", top_k=2, category="energie_mines")
        assert hit["results"] and "BADINGA-RAG-VERIFY-2026" in hit["results"][0]["text"], "Échec récupération du JSON ajouté !"
        print(f"  [OK] Ingestion JSON dynamique -> Retrouvé en Top-1 dans catégorie 'energie_mines' : {hit['results'][0]['citation']}")
    finally:
        # Supprimer le fichier de test et resynchroniser pour laisser la base 100% propre
        if test_json_file.exists():
            test_json_file.unlink()
            add_to_rag.ingest_directory(docs_dir)
            print("  [OK] Nettoyage du fichier JSON d'autotest effectué (base 100% propre).")

    print("\n" + "=" * 70)
    print("TOUS LES TESTS PHASE 3 (CHROMADB + BM25 + MULTILINGUE + OOD 12/12 + JSON_INGEST) SONT VALIDÉS !")
    print("=" * 70)


if __name__ == "__main__":
    main()
