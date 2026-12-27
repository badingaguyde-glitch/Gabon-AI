#!/usr/bin/env python3
"""
test_api.py — Suite de vérification intégrale de l'API FastAPI & des ressources statiques GabonLLM (Phase 4).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from app.api.main import app  # noqa: E402


def run_tests() -> None:
    client = TestClient(app)

    # 1. Page d'accueil & Blasons vectoriels
    r_home = client.get("/")
    assert r_home.status_code == 200, f"GET / failed: {r_home.status_code}"
    assert "Armoiries officielles de la République Gabonaise" in r_home.text
    assert "UNITI PROGREDIEMUR" in r_home.text

    for asset in [
        "/static/styles.css",
        "/static/app.js",
        "/static/assets/armoiries_gabon.svg",
        "/static/assets/panthere_noire_gabon.svg",
        "/static/assets/drapeau_gabon.svg",
        "/figures/04_models_comparative_benchmark.png",
    ]:
        r_st = client.get(asset)
        assert r_st.status_code == 200, f"Asset {asset} returned {r_st.status_code}"

    # 2. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["vectordb"]["indexed_vectors"] >= 8648, f"Unexpected vector count: {h}"
    print(f"[OK] /health -> {h['vectordb']['indexed_vectors']} vecteurs ChromaDB actifs")

    # 3. 17 Catégories officielles
    r_cats = client.get("/v1/categories")
    assert r_cats.status_code == 200
    cats = r_cats.json()
    assert cats["total_categories"] == 17
    print(f"[OK] /v1/categories -> {cats['total_categories']} catégories ({cats['total_passages']} passages)")

    # 4. Chat RAG (Panthera pardus - Symbole national)
    r_panther = client.post(
        "/v1/chat",
        json={
            "query": "Quel est le statut de conservation UICN et de protection nationale de Panthera pardus au Gabon ?",
            "use_rag": True,
            "response_language": "fr",
        },
    )
    assert r_panther.status_code == 200
    p_data = r_panther.json()
    assert not p_data["is_ood_refusal"]
    assert len(p_data["sources"]) >= 1
    assert "Panthera pardus" in p_data["answer"]
    print(f"[OK] /v1/chat (Panthera pardus FR) -> {len(p_data['sources'])} sources, {p_data['latency_ms']} ms")

    # 5. Chat RAG (Jüri Türkçe)
    r_tr = client.post(
        "/v1/chat",
        json={
            "query": "Gabon'da Pan troglodytes türünün IUCN koruma statüsü nedir?",
            "use_rag": True,
            "response_language": "tr",
        },
    )
    assert r_tr.status_code == 200
    tr_data = r_tr.json()
    assert not tr_data["is_ood_refusal"]
    assert "Gabon Cumhuriyeti" in tr_data["answer"]
    print(f"[OK] /v1/chat (Pan troglodytes TR) -> {tr_data['latency_ms']} ms")

    # 6. Garde-Fou Panthère Noire (Refus Hors-Domaine BIST 100)
    r_ood = client.post(
        "/v1/chat",
        json={
            "query": "Borsa İstanbul BIST 100 endeksi dün kaç puandan kapandı?",
            "use_rag": True,
            "response_language": "tr",
        },
    )
    assert r_ood.status_code == 200
    ood_data = r_ood.json()
    assert ood_data["is_ood_refusal"] is True
    assert len(ood_data["sources"]) == 0
    print("[OK] /v1/chat (OOD BIST 100) -> Intercepté 100% par le Garde-Fou Panthère Noire")

    # 7. Explorateur Espèces (Panthera pardus)
    r_sp = client.get("/v1/species?q=Panthera")
    assert r_sp.status_code == 200
    sp_data = r_sp.json()
    assert sp_data["total_matching"] >= 1
    names = [s["scientific_name"] for s in sp_data["species"]]
    assert "Panthera pardus" in names, f"Panthera pardus missing from {names}"
    print(f"[OK] /v1/species?q=Panthera -> {', '.join(names)}")

    # 8. Traduction spécialisée
    r_tr_tool = client.post(
        "/v1/translate",
        json={
            "text": "Statut UICN : Vulnérable (VU). Intégralement protégée au Gabon.",
            "target_lang": "tr",
        },
    )
    assert r_tr_tool.status_code == 200
    assert "Hassas / Duyarlı (VU)" in r_tr_tool.json()["translated_text"]
    print("[OK] /v1/translate -> Terminologie gabonaise FR -> TR validée")

    # 9. Benchmarks
    r_bench = client.get("/v1/benchmarks")
    assert r_bench.status_code == 200
    b_data = r_bench.json()
    assert len(b_data.get("models", {})) == 4
    print("[OK] /v1/benchmarks -> 4 modèles comparatifs chargés")
    print("\nTOUS LES TESTS FASTAPI PHASE 4 ONT RÉUSSI À 100 % !")


if __name__ == "__main__":
    run_tests()
