#!/usr/bin/env python3
"""
01_build_knowledge_chunks.py — Consolide l'ensemble des connaissances vérifiées du Gabon pour ChromaDB.

Unifie 4 sources structurées (100% Gabon, UTF-8 propre, métadonnées riches pour citations) :
1. Fiches Biodiversité complètes (`all_species.json` + `all_facts.json` : 242 espèces avec taxonomie, UICN FR/EN/TR, CITES, parcs).
2. Articles de loi et extraits documentaires (`datasets/rag_chunks.jsonl` filtrés sur `country == "Gabon"`).
3. Séries statistiques et corpus CPT (`training/data/cpt_*.jsonl`).
4. Documents JSON personnalisés déjà ingérés via `json_ingest/` (conservés lors des reconstructions).
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))

from categories import get_category_label_fr, resolve_category  # noqa: E402


IUCN_MULTILINGUAL = {
    "CR": "En danger critique d'extinction (CR) / Critically Endangered (CR) / Kritik Düzeyde Tehlikede (CR)",
    "EN": "En danger (EN) / Endangered (EN) / Tehlikede (EN)",
    "VU": "Vulnérable (VU) / Vulnerable (VU) / Hassas (VU)",
    "NT": "Quasi menacée (NT) / Near Threatened (NT) / Tehdide Yakın (NT)",
    "LC": "Préoccupation mineure (LC) / Least Concern (LC) / Asgari Endişe (LC)",
    "DD": "Données insuffisantes (DD) / Data Deficient (DD) / Yetersiz Veri (DD)",
}


def build_species_chunks(root: Path) -> list[dict]:
    species_list = json.loads((root / "all_species.json").read_text(encoding="utf-8"))["species"]
    facts_list = json.loads((root / "all_facts.json").read_text(encoding="utf-8"))["facts"]

    facts_by_sid = collections.defaultdict(list)
    for f in facts_list:
        if f.get("species_id"):
            facts_by_sid[f["species_id"]].append(f)

    chunks = []
    for sp in sorted(species_list, key=lambda s: s["species_id"]):
        sid = sp["species_id"]
        sci = sp["scientific_name"]
        tax = sp.get("taxonomy") or {}
        tax_parts = [f"{k}: {v.strip()}" for k, v in tax.items() if v and str(v).strip()]
        fr_names = [n.strip() for n in ((sp.get("common_names") or {}).get("fr") or []) if n.strip()]
        en_names = [n.strip() for n in ((sp.get("common_names") or {}).get("en") or []) if n.strip()]
        iucn = sp.get("iucn_status") or "NE"
        iucn_desc = IUCN_MULTILINGUAL.get(iucn, f"Non évalué ({iucn})")

        lines = [
            f"[Gabon | Biodiversité, faune et flore] Fiche Espèce Officielle — {sci}",
            f"Identifiant : {sid} | Nom scientifique : {sci}",
        ]
        if fr_names:
            lines.append(f"Noms français : {', '.join(fr_names)}")
        if en_names:
            lines.append(f"English names : {', '.join(en_names)}")
        if tax_parts:
            lines.append(f"Taxonomie : {', '.join(tax_parts)}")
        lines.append(f"Statut UICN (IUCN Red List) : {iucn_desc}")

        cites_val = ""
        for fact in facts_by_sid.get(sid, []):
            pred = fact.get("predicate", "info")
            val = str(fact.get("value", "")).strip()
            if not val:
                continue
            if pred == "cites_appendix":
                cites_val = val
                lines.append(f"Statut CITES : {val} (CITES {val.replace('Annexe', 'Appendix')} / CITES {val.replace('Annexe', 'Ek')})")
            elif pred == "national_protection":
                lines.append(f"Protection nationale au Gabon : {val}")
            elif pred == "threats":
                lines.append(f"Menaces et pressions : {val}")
            else:
                lines.append(f"{pred} : {val}")

        obs = sp.get("observations") or []
        if obs:
            locs = sorted({o.get("park_name") or o.get("location") for o in obs if (o.get("park_name") or o.get("location"))})
            if locs:
                lines.append(f"Sites et parcs d'observation au Gabon ({len(obs)} relevés) : {', '.join(locs[:8])}")

        text = "\n".join(lines)
        ref_code = f"UICN: {iucn}" + (f" | CITES: {cites_val}" if cites_val else "")
        chunks.append({
            "chunk_id": f"{sid}-PROFILE",
            "entity_id": sid,
            "source_type": "species",
            "category": "biodiversite",
            "title": f"{sci}" + (f" ({fr_names[0]})" if fr_names else ""),
            "reference_code": ref_code,
            "source_label": "Inventaire Biodiversité Gabon / UICN / CITES",
            "year": 2024,
            "text": text,
        })
    return chunks


def build_rag_and_cpt_chunks(root: Path) -> list[dict]:
    chunks = []
    seen_hashes = set()

    # 1. Chunks fins de `datasets/rag_chunks.jsonl` (articles de lois avec numéros, enquêtes EDSG, séries BM)
    rag_path = root / "datasets" / "rag_chunks.jsonl"
    if rag_path.exists():
        with open(rag_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                if row.get("country") != "Gabon":
                    continue
                text = (row.get("text") or "").strip()
                if len(text) < 45:
                    continue
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                cid = row.get("chunk_id") or f"RAG-{idx+1:06d}"
                kind = row.get("kind") or "document"
                title = (row.get("title") or "Document Gabon").strip()
                cat = resolve_category(row.get("category"), text, title)
                sub = row.get("subcategory") or ""

                if "legal" in kind or cat == "droit":
                    stype = "law"
                elif "indicator" in kind:
                    stype = "indicator"
                elif "species" in kind:
                    stype = "species"
                else:
                    stype = "document"

                src_files = row.get("source_files") or []
                src_label = src_files[0] if src_files else ("World Bank WDI" if stype == "indicator" else "Archives Officielles Gabon")

                chunks.append({
                    "chunk_id": cid,
                    "entity_id": cid.split("-C")[0] if "-C" in cid else cid,
                    "source_type": stype,
                    "category": cat,
                    "title": title[:180],
                    "reference_code": str(sub)[:120] if sub else kind,
                    "source_label": str(src_label)[:180],
                    "year": 2024,
                    "text": text[:2200],
                })

    # 2. Compléter avec les documents CPT non redondants (notamment séries complètes d'indicateurs)
    for sp_file in ("cpt_train.jsonl", "cpt_val.jsonl", "cpt_test.jsonl"):
        p = root / "training" / "data" / sp_file
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("entity_type") == "species":
                    continue  # Déjà couvert plus richement par build_species_chunks
                text = (row.get("text") or "").strip()
                if len(text) < 60:
                    continue
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                eid = row["entity_id"]
                cat = resolve_category(row.get("subtopic"), text, row.get("title", ""))
                stype = "indicator" if row.get("entity_type") == "indicator" else ("law" if cat == "droit" else "document")
                cat_label = get_category_label_fr(cat)
                prefixed_text = text if text.startswith("[Gabon") else f"[Gabon | {cat_label}] {text}"

                chunks.append({
                    "chunk_id": f"CPT-{eid}-{h[:8]}",
                    "entity_id": eid,
                    "source_type": stype,
                    "category": cat,
                    "title": (row.get("title") or eid)[:180],
                    "reference_code": eid if stype == "indicator" else "",
                    "source_label": row.get("source", "Corpus National Gabon"),
                    "year": int(row.get("publication_year") or 2024),
                    "text": prefixed_text[:2200],
                })

    return chunks


def main():
    rag_dir = ROOT / "rag"
    rag_dir.mkdir(parents=True, exist_ok=True)
    out_path = rag_dir / "knowledge_chunks.jsonl"

    # Préserver tout document JSON personnalisé déjà ajouté par l'utilisateur (`source_type == "custom_json"`)
    preserved_custom = []
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("is_custom_json"):
                        preserved_custom.append(item)

    sp_chunks = build_species_chunks(ROOT)
    doc_chunks = build_rag_and_cpt_chunks(ROOT)

    # Dédupliquer les chunk_id
    all_chunks = []
    seen_ids = set()
    for ch in sp_chunks + doc_chunks + preserved_custom:
        cid = ch["chunk_id"]
        if cid in seen_ids:
            cid = f"{cid}-{len(seen_ids)}"
            ch["chunk_id"] = cid
        seen_ids.add(cid)
        all_chunks.append(ch)

    with open(out_path, "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    by_cat = collections.Counter(c["category"] for c in all_chunks)
    by_type = collections.Counter(c["source_type"] for c in all_chunks)
    print(f"[01_CHUNKS] Total passages consolidés : {len(all_chunks):,} -> {out_path}")
    print(f"[01_CHUNKS] Par type de source        : {dict(by_type)}")
    print(f"[01_CHUNKS] Top 8 catégories          : {dict(by_cat.most_common(8))}")


if __name__ == "__main__":
    main()
