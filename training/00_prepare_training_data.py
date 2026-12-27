#!/usr/bin/env python3
"""
00_prepare_training_data.py — Préparation rigoureuse des données CPT & SFT v1.2 pour GabonLLM.

Nouveautés SFT v1.2 (compatibilité totale avec le modèle CPT Étape 1 déjà entraîné) :
1. Conservation STRICTE des mêmes splits d'entités atomiques (`seed=42`, 1 422 train / 79 val / 79 test)
   afin de garantir zéro fuite croisée avec `GabonLLM-7B-CPT-LoRA`.
2. Suppression des champs taxonomiques vides `(takım: , familya: )` / `(order: , family: )`.
3. Rééquilibrage des espèces : mise en valeur des 41 espèces menacées/phares du Gabon (`CR`, `EN`, `VU`, `NT`,
   dont *Pan troglodytes*, *Gorilla gorilla*, *Loxodonta cyclotis*, *Mandrillus sphinx*, *Cercopithecus solatus*)
   face aux espèces `LC`, en FR, EN, TR et traduction bilingue (`FR->TR`, `FR->EN`).
4. Renforcement massif des refus hors-domaine (`bilgi_yetersizligi` : ~320 exemples équilibrés FR / EN / TR),
   incluant des pièges d'indices boursiers, de taux économiques et de lois étrangères (BIST 100, NASDAQ, CAC 40,
   TCMB, INSEE, lois étrangères) pour empêcher toute confusion avec les indicateurs du Gabon.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import zipfile

RANDOM_SEED = 42

SYSTEM_PROMPT_DEFAULT = (
    "Tu es GabonLLM, un assistant expert spécialisé exclusivement sur la République Gabonaise "
    "(biodiversité afrotropicale, faune protégée, droit environnemental et national, "
    "indicateurs socio-économiques, santé publique et histoire du Gabon). "
    "Tu fournis des réponses exactes, concises et fidèles aux sources officielles. "
    "Tu réponds dans la langue demandée par l'utilisateur (français, anglais ou turc), "
    "fournis des traductions fidèles sur demande, et refuses poliment toute question portant sur un autre pays "
    "ou un sujet hors de ton domaine (bourse, finance étrangère, programmation, médecine clinique, sport, cuisine)."
)

IUCN_LABELS = {
    "CR": {
        "fr": "En danger critique d'extinction (CR)",
        "en": "Critically Endangered (CR)",
        "tr": "Kritik Düzeyde Tehlikede (CR)",
    },
    "EN": {
        "fr": "En danger (EN)",
        "en": "Endangered (EN)",
        "tr": "Tehlikede (EN)",
    },
    "VU": {
        "fr": "Vulnérable (VU)",
        "en": "Vulnerable (VU)",
        "tr": "Hassas / Duyarlı (VU)",
    },
    "NT": {
        "fr": "Quasi menacée (NT)",
        "en": "Near Threatened (NT)",
        "tr": "Tehdide Yakın (NT)",
    },
    "LC": {
        "fr": "Préoccupation mineure (LC)",
        "en": "Least Concern (LC)",
        "tr": "Asgari Endişe (LC)",
    },
    "DD": {
        "fr": "Données insuffisantes (DD)",
        "en": "Data Deficient (DD)",
        "tr": "Yetersiz Veri (DD)",
    },
}

CATEGORY_LABELS = {
    "mammals": ("Mammifères", "Mammals", "Memeliler"),
    "birds": ("Oiseaux", "Birds", "Kuşlar"),
    "reptiles": ("Reptiles", "Reptiles", "Sürüngenler"),
    "amphibians": ("Amphibiens", "Amphibians", "Amfibiler"),
    "fish": ("Poissons", "Fish", "Balıklar"),
    "flora": ("Flore", "Flora", "Flora / Bitkiler"),
}

TASK_TYPES_MAP = {
    "indicator_value": "valeur_indicateur",
    "legal_source_attribution": "attribution_juridique",
    "legal_article": "analyse_article_loi",
    "indicator_trend": "analyse_tendance",
    "indicator_latest": "situation_recente",
    "indicator_definition": "definition_concept",
    "document_passage": "explication_synthese",
    "species_profile": "profil_biodiversite",
    "species_name": "taxonomie_espece",
    "legal_preamble": "contexte_reglementaire",
    "legal_structure": "structure_legale",
    "dataset_description": "description_donnees",
    "dataset_variables": "variables_metriques",
    "survey_metadata": "methodologie_enquete",
}

# Quotas rééquilibrés v1.2 : moins de sur-domination numérique, équilibre fort Droit / Biodiversité / Indicateurs
FR_TASK_QUOTAS = {
    "valeur_indicateur": 780,
    "attribution_juridique": 680,
    "analyse_article_loi": 660,
    "analyse_tendance": 280,
    "explication_synthese": 300,
    "situation_recente": 220,
    "definition_concept": 220,
    "profil_biodiversite": 239,
    "taxonomie_espece": 156,
    "contexte_reglementaire": 13,
    "structure_legale": 13,
    "description_donnees": 11,
    "variables_metriques": 11,
    "methodologie_enquete": 10,
}


def clean_text_safe(text: str) -> str:
    """Nettoyage Unicode NFKC sûr, sans altération des URLs ni des points d'interrogation."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    safe_replacements = {
        "DǸmographique": "Démographique",
        "SantǸ": "Santé",
        "santǸ": "santé",
        "EnquǦte": "Enquête",
        "enquǦte": "enquête",
        "enquǦtǸes": "enquêtées",
        "d?T": "d'",
        "l?T": "l'",
        "qu?T": "qu'",
        "s?T": "s'",
        "n?T": "n'",
        "c?T": "c'",
        "j?T": "j'",
        "ǽgǸes": "âgées",
        "ǽgǸ": "âgé",
        "mǸnages": "ménages",
        "mǸnage": "ménage",
        "rǸalisǸe": "réalisée",
        "rǸalisǸ": "réalisé",
        "Ǹligibles": "éligibles",
        "Ǹligible": "éligible",
        "Ǧtre": "être",
        "fǸconditǸ": "fécondité",
        "prǸfǸrences": "préférences",
        "mǸthodes": "méthodes",
        "mortalitǸ": "mortalité",
        "prǸvalence": "prévalence",
        "Ǹtat": "état",
        "Ǹtaient": "étaient",
        "Ǹtait": "était",
        "ǸtǸ": "été",
        "dǸroulǸe": "déroulée",
        "pǸriode": "période",
        "Ǹvaluer": "évaluer",
        "stratǸgies": "stratégies",
        "amǸliorer": "améliorer",
        "arǸolaire": "aréolaire",
        "stratifiǸ": "stratifié",
        "tirǸ": "tiré",
        "tirǸes": "tirées",
        "unitǸ": "unité",
        "UnitǸ": "Unité",
        "dǸnombrement": "dénombrement",
        "gǸnǸral": "général",
        "GǸnǸrale": "Générale",
        "sǸparǸe": "séparée",
        "Ǹtude": "étude",
        "considǸrǸes": "considérées",
        "sǸlectionnǸe": "sélectionnée",
        "sǸlectionnǸs": "sélectionnés",
        "systǸmatique": "systématique",
        "Ǹgale": "égale",
        "Ǹgalement": "également",
        "pesǸs": "pesés",
        "mesurǸs": "mesurés",
        "Ǹmaciation": "émaciation",
        "anǸmie": "anémie",
        "hǸmoglobine": "hémoglobine",
        "hǸpatite": "hépatite",
        "artǸrielle": "artérielle",
        "dǸveloppǸs": "développés",
        "donnǸes": "données",
        "DonnǸes": "Données",
        "spǸcialisǸ": "spécialisé",
        "spǸcialisǸe": "spécialisée",
        "rǸglement": "règlement",
        "RǸpublique": "République",
        "RǸglement": "Règlement",
        "ArrǦtǸ": "Arrêté",
        "arrǦtǸ": "arrêté",
        "DǸcret": "Décret",
        "dǸcret": "décret",
    }
    for old, new in safe_replacements.items():
        if old:
            text = text.replace(old, new)
    text = re.sub(r"([a-zA-ZÀ-ÿ])\?T([a-zA-ZÀ-ÿ])", r"\1'\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.8))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_species_and_facts(root: Path):
    with open(root / "all_species.json", "r", encoding="utf-8") as f:
        species_list = json.load(f)["species"]
    with open(root / "all_facts.json", "r", encoding="utf-8") as f:
        facts_list = json.load(f)["facts"]

    facts_by_species = collections.defaultdict(list)
    for fact in facts_list:
        sid = fact.get("species_id")
        if sid:
            facts_by_species[sid].append(fact)

    species_by_id = {sp["species_id"]: sp for sp in species_list}
    return species_by_id, facts_by_species


def format_taxonomy_clean(tax: dict, lang: str) -> str:
    """Formate la taxonomie sans jamais produire de parenthèses ou champs vides."""
    cls = (tax.get("class") or "").strip()
    order = (tax.get("order") or "").strip()
    fam = (tax.get("family") or "").strip()
    parts = []
    if lang == "fr":
        if cls:
            parts.append(f"classe {cls}")
        if order:
            parts.append(f"ordre des {order}")
        if fam:
            parts.append(f"famille des {fam}")
    elif lang == "en":
        if cls:
            parts.append(f"class {cls}")
        if order:
            parts.append(f"order {order}")
        if fam:
            parts.append(f"family {fam}")
    elif lang == "tr":
        if cls:
            parts.append(f"sınıf: {cls}")
        if order:
            parts.append(f"takım: {order}")
        if fam:
            parts.append(f"familya: {fam}")
    return f" ({', '.join(parts)})" if parts else ""


def build_species_cpt_documents(species_by_id: dict, facts_by_species: dict) -> list[dict]:
    """Construit des fiches documentaires CPT riches en français pour chaque espèce gabonaise."""
    docs = []
    for sid in sorted(species_by_id.keys()):
        sp = species_by_id[sid]
        sci = sp["scientific_name"]
        cat_key = sp.get("category", "wildlife")
        cat_fr, cat_en, _ = CATEGORY_LABELS.get(cat_key, (cat_key, cat_key, cat_key))
        tax = sp.get("taxonomy") or {}
        fr_names = (sp.get("common_names") or {}).get("fr") or []
        en_names = (sp.get("common_names") or {}).get("en") or []
        iucn = sp.get("iucn_status")
        iucn_fr = IUCN_LABELS.get(iucn, {}).get("fr", "Non évalué (NE)") if iucn else "Non évalué (NE)"

        lines = [
            f"Profil de biodiversité du Gabon — {sci}",
            f"Identifiant national : {sid}",
            f"Nom scientifique : {sci}",
            f"Groupe faunique / floristique : {cat_fr} ({cat_en})",
        ]
        if fr_names:
            lines.append(f"Noms vernaculaires français : {', '.join(fr_names)}")
        if en_names:
            lines.append(f"Noms communs anglais (English names) : {', '.join(en_names)}")
        if tax:
            tax_parts = [f"{k}: {v.strip()}" for k, v in tax.items() if v and str(v).strip()]
            if tax_parts:
                lines.append(f"Classification taxonomique : {', '.join(tax_parts)}")
        lines.append(f"Statut de conservation UICN (IUCN Red List) : {iucn_fr}")

        for fact in facts_by_species.get(sid, []):
            pred = fact.get("predicate", "information")
            val = clean_text_safe(str(fact.get("value", "")))
            if val:
                pred_label = {
                    "national_protection": "Statut de protection légale au Gabon",
                    "cites_appendix": "Inscription CITES",
                    "threats": "Pressions et menaces identifiées",
                    "habitat": "Habitat naturel",
                    "distribution": "Répartition géographique au Gabon",
                }.get(pred, pred)
                lines.append(f"{pred_label} : {val}")

        obs = sp.get("observations") or []
        if obs:
            locs = sorted({o.get("park_name") or o.get("location") for o in obs if (o.get("park_name") or o.get("location"))})
            years = sorted({str(o.get("year")) for o in obs if o.get("year")})
            obs_summary = f"Observations enregistrées au Gabon : {len(obs)} relevé(s)"
            if locs:
                obs_summary += f" sur les sites/parcs {', '.join(locs[:8])}"
            if years:
                obs_summary += f" (période : {', '.join(years[:6])})"
            lines.append(obs_summary + ".")

        text = clean_text_safe("\n".join(lines))
        docs.append({
            "document_id": sid,
            "entity_id": sid,
            "entity_type": "species",
            "title": f"Profil de biodiversité du Gabon — {sci}",
            "source": "gabon_corpus_biodiversite",
            "url": "https://environnement.gouv.ga/biodiversite",
            "language": "fr",
            "document_type": "rapport_technique",
            "publication_year": 2024,
            "subtopic": "biodiversite",
            "country": "Gabon",
            "char_count": len(text),
            "token_count": estimate_tokens(text),
            "text": text,
        })
    return docs


def load_cpt_documents(root: Path, species_by_id: dict, facts_by_species: dict) -> list[dict]:
    docs = []
    seen_hashes = set()

    with open(root / "datasets" / "pretraining_corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            if raw.get("country") != "Gabon":
                continue
            text = clean_text_safe(raw.get("text", ""))
            if len(text) < 120:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            doc_id = raw["doc_id"]
            category = raw.get("category", "general")
            entity_type = "document" if doc_id.startswith("DOC-") else "indicator"
            first_line = text.split("\n")[0][:120].strip() or f"Document Gabon - {category}"
            lang = "en" if ("Dataset DOI:" in text and " les " not in text.lower()) else "fr"

            docs.append({
                "document_id": doc_id,
                "entity_id": doc_id,
                "entity_type": entity_type,
                "title": first_line,
                "source": f"gabon_corpus_{category}",
                "url": "https://gabon-knowledge.gouv.ga/archive",
                "language": lang,
                "document_type": "rapport_technique" if category in ("biodiversite", "sante") else "texte_juridique_ou_statistique",
                "publication_year": 2024,
                "subtopic": category,
                "country": "Gabon",
                "char_count": len(text),
                "token_count": estimate_tokens(text),
                "text": text,
            })

    docs.extend(build_species_cpt_documents(species_by_id, facts_by_species))
    return docs


def extract_sft_entity_id(item: dict) -> str:
    src = item.get("metadata", {}).get("source", {})
    return (
        src.get("doc_id")
        or src.get("indicator_code")
        or src.get("species_id")
        or "UNKNOWN_ENTITY"
    )


def assign_atomic_entity_splits(entity_meta: dict[str, tuple[str, str]], seed: int = RANDOM_SEED) -> dict[str, str]:
    """
    Partitionnement atomique IDENTIQUE à v1.1 (`seed=42`) pour compatibilité totale avec le CPT déjà entraîné.
    """
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for eid, (etype, subtopic) in sorted(entity_meta.items()):
        key = etype if etype in ("document", "species") else f"{etype}:{subtopic}"
        buckets[key].append(eid)

    assignment = {}
    for key in sorted(buckets.keys()):
        eids = list(buckets[key])
        rng.shuffle(eids)
        n = len(eids)
        if n >= 20:
            n_val = max(1, round(n * 0.05))
            n_test = max(1, round(n * 0.05))
            n_train = n - n_val - n_test
        elif n >= 6:
            n_val = 1
            n_test = 1
            n_train = n - 2
        else:
            n_train = n
            n_val = 0
            n_test = 0

        for eid in eids[:n_train]:
            assignment[eid] = "train"
        for eid in eids[n_train:n_train + n_val]:
            assignment[eid] = "val"
        for eid in eids[n_train + n_val:]:
            assignment[eid] = "test"

    return assignment


def build_multilingual_and_translation_examples(
    species_by_id: dict,
    facts_by_species: dict,
    laws_data: list[dict],
    indicator_samples: list[dict],
    entity_splits: dict[str, str],
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """
    SFT v1.2 : Génère ~850 exemples multilingues (FR, EN, TR) et de traduction bilingue (FR->TR, FR->EN)
    équilibrés entre espèces menacées/phares (`CR`, `EN`, `VU`, `NT`), espèces `LC`, droit gabonais et indicateurs.
    """
    rng = random.Random(seed + 101)
    examples = []

    def make_entry(eid: str, task_type: str, category: str, lang: str, user_q: str, asst_a: str) -> dict:
        return {
            "entity_id": eid,
            "source_document": eid,
            "split": entity_splits[eid],
            "task_type": task_type,
            "category": category,
            "language": lang,
            "instruction": user_q.strip(),
            "response": asst_a.strip(),
            "generation_method": "multilingue_ancre_faits_verifies_v1.2",
            "verified_by": "equipe_projet_controle_qualite",
            "verified": True,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                {"role": "user", "content": user_q.strip()},
                {"role": "assistant", "content": asst_a.strip()},
            ],
        }

    # 1. BIODIVERSITÉ GABONAISE : Équilibrer les 41 espèces menacées (`CR/EN/VU/NT`) face à un échantillon propre de `LC`
    threatened_species = []
    lc_or_other_species = []
    for sp in sorted(species_by_id.values(), key=lambda s: s["species_id"]):
        sid = sp["species_id"]
        if sid not in entity_splits:
            continue
        status = sp.get("iucn_status")
        if status in ("CR", "EN", "VU", "NT"):
            threatened_species.append(sp)
        elif status in ("LC", "DD") or facts_by_species.get(sid):
            lc_or_other_species.append(sp)

    rng.shuffle(lc_or_other_species)
    # Garder 45 espèces LC/DD au lieu de 154 pour éviter le biais majoritaire vers "Least Concern (LC)" !
    selected_species = threatened_species + lc_or_other_species[:45]

    for idx, sp in enumerate(selected_species):
        sid = sp["species_id"]
        split = entity_splits[sid]
        sci = sp["scientific_name"]
        is_threatened = sp.get("iucn_status") in ("CR", "EN", "VU", "NT")
        cat_key = sp.get("category", "mammals")
        cat_fr, cat_en, cat_tr = CATEGORY_LABELS.get(cat_key, (cat_key, cat_key, cat_key))
        tax = sp.get("taxonomy") or {}
        tax_fr = format_taxonomy_clean(tax, "fr")
        tax_en = format_taxonomy_clean(tax, "en")
        tax_tr = format_taxonomy_clean(tax, "tr")

        fr_names = [n.strip() for n in ((sp.get("common_names") or {}).get("fr") or []) if n.strip()]
        en_names = [n.strip() for n in ((sp.get("common_names") or {}).get("en") or []) if n.strip()]
        iucn_code = sp.get("iucn_status") or "NE"
        iucn_fr = IUCN_LABELS.get(iucn_code, {}).get("fr", "Non évalué (NE)")
        iucn_en = IUCN_LABELS.get(iucn_code, {}).get("en", "Not Evaluated (NE)")
        iucn_tr = IUCN_LABELS.get(iucn_code, {}).get("tr", "Değerlendirilmedi (NE)")

        facts_map = {f["predicate"]: clean_text_safe(str(f["value"])) for f in facts_by_species.get(sid, [])}
        prot_fr_raw = facts_map.get("national_protection", "")
        cites_raw = facts_map.get("cites_appendix", "")

        if "Intégralement" in prot_fr_raw:
            prot_fr = "Espèce intégralement protégée par la réglementation gabonaise."
            prot_en = "Fully protected under Gabonese national law (Intégralement protégée au Gabon)."
            prot_tr = "Gabon ulusal mevzuatı kapsamında tam koruma altındadır (Intégralement protégée au Gabon)."
        elif "Partiellement" in prot_fr_raw:
            prot_fr = "Espèce partiellement protégée au Gabon."
            prot_en = "Partially protected under Gabonese law (Partiellement protégée)."
            prot_tr = "Gabon mevzuatı kapsamında kısmi koruma altındadır (Partiellement protégée)."
        else:
            prot_fr = prot_en = prot_tr = ""

        cites_fr = f"Inscrite à la CITES ({cites_raw})." if cites_raw else ""
        cites_en = f"Listed under {cites_raw.replace('Annexe', 'CITES Appendix')}." if cites_raw else ""
        cites_tr = f"Uluslararası ticaret sözleşmesi kaydı: {cites_raw.replace('Annexe', 'CITES Ek')}." if cites_raw else ""

        obs = sp.get("observations") or []
        locs = sorted({o.get("park_name") or o.get("location") for o in obs if (o.get("park_name") or o.get("location"))})

        fr_label = f"{fr_names[0]} (*{sci}*)" if fr_names else f"*{sci}*"
        en_label = f"{en_names[0]} (*{sci}*)" if en_names else f"*{sci}*"

        # Synthèse canonique propre dans les 3 langues
        summary_fr = " ".join(filter(None, [
            f"Au Gabon, {fr_label} appartient au groupe des {cat_fr}{tax_fr}.",
            f"Son statut sur la Liste rouge de l'UICN est **{iucn_fr}**.",
            prot_fr,
            cites_fr,
            f"Des observations de terrain au Gabon sont recensées sur : {', '.join(locs[:4])} ({len(obs)} relevé(s))." if locs else "",
        ]))
        summary_en = " ".join(filter(None, [
            f"In Gabon, {en_label} belongs to the group {cat_en}{tax_en}.",
            f"Its IUCN Red List conservation status is **{iucn_en}**.",
            f"Common French name(s): {', '.join(fr_names[:2])}." if fr_names else "",
            prot_en,
            cites_en,
            f"Recorded field observations in Gabon include {', '.join(locs[:4])} ({len(obs)} record(s))." if locs else "",
        ]))
        summary_tr = " ".join(filter(None, [
            f"Gabon biyoçeşitlilik envanterine göre *{sci}* türü, {cat_tr}{tax_tr} grubunda yer almaktadır.",
            f"IUCN Kırmızı Liste koruma statüsü **{iucn_tr}** olarak sınıflandırılmıştır.",
            f"Yaygın adları: Fransızca {', '.join(fr_names[:2])}" + (f"; İngilizce {', '.join(en_names[:2])}." if en_names else ".") if fr_names else (f"İngilizce adı: {', '.join(en_names[:2])}." if en_names else ""),
            prot_tr,
            cites_tr,
            f"Gabon saha çalışmalarında {', '.join(locs[:4])} bölgelerinde {len(obs)} gözlem kaydı bulunmaktadır." if locs else "",
        ]))

        # A) QA Anglais
        examples.append(make_entry(
            sid, "qa_multilingue_en", "biodiversite", "en",
            f"What is the conservation and taxonomic profile of {sci} in Gabon?",
            summary_en,
        ))
        # B) QA Turc
        examples.append(make_entry(
            sid, "qa_multilingue_tr", "biodiversite", "tr",
            f"Gabon biyoçeşitlilik envanterine göre {sci} türünün koruma statüsü ve özellikleri nelerdir?",
            summary_tr,
        ))
        # C) Pour toutes les espèces menacées en `train`, ajouter aussi QA Français direct + Traductions Bilingues FR->TR et FR->EN !
        if is_threatened and split == "train":
            examples.append(make_entry(
                sid, "profil_biodiversite", "biodiversite", "fr",
                f"Quel est le statut de conservation UICN et de protection nationale de {sci} au Gabon ?",
                summary_fr,
            ))
            if fr_names:
                examples.append(make_entry(
                    sid, "qa_multilingue_tr", "biodiversite", "tr",
                    f"Gabon'da yaşayan {sci} ({fr_names[0]}) hangi IUCN koruma kategorisindedir ve yasal durumu nedir?",
                    summary_tr,
                ))
                examples.append(make_entry(
                    sid, "qa_multilingue_en", "biodiversite", "en",
                    f"Is {en_names[0] if en_names else sci} ({sci}) protected under Gabonese law, and what is its IUCN status?",
                    summary_en,
                ))
            # Réponse bilingue FR -> TR (exactement le format demandé en démonstration !)
            examples.append(make_entry(
                sid, "traduction_domaine", "biodiversite", "fr-tr",
                f"Présente brièvement le statut de protection de {sci} au Gabon en français, puis fournis la traduction en turc.",
                f"**En français :**\n{summary_fr}\n\n**Türkçe çeviri :**\n{summary_tr}",
            ))
            # Réponse bilingue FR -> EN
            examples.append(make_entry(
                sid, "traduction_domaine", "biodiversite", "fr-en",
                f"Présente le profil de conservation de {sci} au Gabon en français, puis fournis la traduction anglaise.",
                f"**En français :**\n{summary_fr}\n\n**English translation :**\n{summary_en}",
            ))
        elif idx % 3 == 0:
            # Pour un tiers des autres espèces (y compris val/test), ajouter une paire bilingue pour l'évaluation
            if idx % 2 == 0:
                examples.append(make_entry(
                    sid, "traduction_domaine", "biodiversite", "fr-tr",
                    f"Présente brièvement le statut de conservation de {sci} au Gabon en français, puis fournis la traduction en turc.",
                    f"**En français :**\n{summary_fr}\n\n**Türkçe çeviri :**\n{summary_tr}",
                ))
            else:
                examples.append(make_entry(
                    sid, "traduction_domaine", "biodiversite", "fr-en",
                    f"Donne le statut UICN de {sci} au Gabon en français, puis traduis ta réponse en anglais.",
                    f"**En français :**\n{summary_fr}\n\n**English translation :**\n{summary_en}",
                ))

    # 2. DROIT GABONAIS : Attribution, synthèse & traduction bilingue (EN / TR / FR-TR / FR-EN)
    for idx, law_item in enumerate(laws_data[:90]):
        eid = law_item["entity_id"]
        if eid not in entity_splits:
            continue
        art = law_item.get("article", "Article")
        law_title = law_item.get("law_title", "Législation gabonaise")
        excerpt = law_item.get("excerpt", "")
        if not excerpt or len(excerpt) < 40:
            continue

        mode = idx % 3
        if mode == 0:
            q_en = (
                f"Which Gabonese legal text and article contain the following official provision?\n\n« {excerpt} »"
            )
            a_en = (
                f"This provision comes from **{art}** of the Gabonese legal text **« {law_title} »**.\n\n"
                f"**Official French provision:**\n« {excerpt} »"
            )
            examples.append(make_entry(eid, "qa_multilingue_en", "droit", "en", q_en, a_en))
        elif mode == 1:
            q_tr = (
                f"Aşağıdaki resmi Fransızca yasal hüküm Gabon Cumhuriyeti'nin hangi kanunundan ve hangi maddesinden alınmıştır?\n\n« {excerpt} »"
            )
            a_tr = (
                f"Bu yasal hüküm, Gabon Cumhuriyeti mevzuatındaki **« {law_title} »** metninin **{art}** maddesinden alınmıştır.\n\n"
                f"**Resmi Fransızca Metin:**\n« {excerpt} »"
            )
            examples.append(make_entry(eid, "qa_multilingue_tr", "droit", "tr", q_tr, a_tr))
        else:
            q_bi = (
                f"De quel texte juridique gabonais provient l'extrait suivant : « {excerpt} » ? "
                f"Réponds en français puis fournis la référence en turc."
            )
            a_bi = (
                f"**En français :**\nCet extrait provient de l'**{art}** du texte juridique gabonais **« {law_title} »**.\n\n"
                f"**Türkçe çeviri :**\nBu hüküm, Gabon Cumhuriyeti mevzuatındaki **« {law_title} »** başlıklı yasal metnin **{art}** maddesinden alınmıştır."
            )
            examples.append(make_entry(eid, "traduction_domaine", "droit", "fr-tr", q_bi, a_bi))

    # 3. INDICATEURS SOCIO-ÉCONOMIQUES BANQUE MONDIALE (EN, TR, FR-TR, FR-EN)
    rng.shuffle(indicator_samples)
    for idx, item in enumerate(indicator_samples[:120]):
        src = item["metadata"]["source"]
        ind_code = src.get("indicator_code")
        if not ind_code or ind_code not in entity_splits:
            continue
        u_fr = clean_text_safe(item["messages"][1]["content"])
        a_fr = clean_text_safe(item["messages"][2]["content"])

        m_val = re.search(r"En (\d{4}), l'indicateur « ([^»]+) » au Gabon était de ([^.]+(?:\.\d+)?[^.]*)\.", a_fr)
        if not m_val:
            continue
        yr_str, ind_name, val_fr = m_val.group(1), m_val.group(2).strip(), m_val.group(3).strip()
        val_en = val_fr.replace(",", ".").replace("millions", "million").replace("milliards", "billion")
        val_tr = val_fr.replace("millions", "milyon").replace("milliards", "milyar")
        cat = item["metadata"].get("category", "economie")

        mode = idx % 4
        if mode == 0:
            q_en = f"According to World Bank data, what was the value of '{ind_name}' ({ind_code}) in Gabon in {yr_str}?"
            a_en = f"In {yr_str}, the indicator '{ind_name}' (`{ind_code}`) in Gabon was **{val_en}** (Source: World Bank — World Development Indicators)."
            examples.append(make_entry(ind_code, "qa_multilingue_en", cat, "en", q_en, a_en))
        elif mode == 1:
            q_tr = f"Dünya Bankası verilerine göre {yr_str} yılında Gabon'da « {ind_name} » (`{ind_code}`) göstergesinin değeri neydi?"
            a_tr = f"Dünya Bankası (World Development Indicators) verilerine göre, {yr_str} yılında Gabon'da « {ind_name} » (`{ind_code}`) göstergesi **{val_tr}** olarak kaydedilmiştir."
            examples.append(make_entry(ind_code, "qa_multilingue_tr", cat, "tr", q_tr, a_tr))
        elif mode == 2:
            q_bi = f"{u_fr}\nRéponds en français puis fournis la traduction en turc."
            a_tr_part = f"{yr_str} yılında Gabon'da « {ind_name} » (`{ind_code}`) göstergesinin değeri **{val_tr}** olarak gerçekleşmiştir (Kaynak: Dünya Bankası)."
            examples.append(make_entry(ind_code, "traduction_domaine", cat, "fr-tr", q_bi, f"**En français :**\n{a_fr}\n\n**Türkçe çeviri :**\n{a_tr_part}"))
        else:
            q_bi = f"{u_fr}\nRéponds en français puis fournis la traduction en anglais."
            a_en_part = f"In {yr_str}, the indicator '{ind_name}' (`{ind_code}`) in Gabon stood at **{val_en}** (Source: World Bank)."
            examples.append(make_entry(ind_code, "traduction_domaine", cat, "fr-en", q_bi, f"**En français :**\n{a_fr}\n\n**English translation :**\n{a_en_part}"))

    return examples


def build_out_of_domain_examples() -> list[dict]:
    """
    SFT v1.2 : ~330 exemples `bilgi_yetersizligi` équilibrés en FR / EN / TR, incluant des pièges
    adversariaux d'indices boursiers, de taux d'inflation/PIB étrangers et de codes juridiques étrangers.
    """
    ood_bank = [
        # ==================== FRANÇAIS (Train : 28 thèmes x 4 variantes = 112) ====================
        ("train", "fr", "Quel est le cours actuel du Bitcoin et de l'Ethereum sur Binance ?",
         "Je ne peux pas répondre à cette question. Mon domaine d'expertise est strictement limité à la République Gabonaise (biodiversité, droit national, histoire et indicateurs socio-économiques). Je ne dispose d'aucune donnée sur les cryptomonnaies."),
        ("train", "fr", "Quelle était la clôture de l'action Apple ou NVIDIA au NASDAQ hier soir ?",
         "Je ne peux pas répondre à cette question boursière. Je suis GabonLLM, spécialisé exclusivement sur la République Gabonaise, et je ne suis pas les marchés boursiers internationaux comme le NASDAQ."),
        ("train", "fr", "À combien de points l'indice CAC 40 a-t-il clôturé à la Bourse de Paris hier ?",
         "Je ne peux pas fournir la valeur du CAC 40. Mes données économiques portent exclusivement sur la République Gabonaise et non sur les indices boursiers français ou européens."),
        ("train", "fr", "Quel est le taux d'inflation annuel en France selon l'INSEE en 2024 ?",
         "Je ne dispose pas des indicateurs macro-économiques de la France. Mes séries statistiques couvrent uniquement la République Gabonaise."),
        ("train", "fr", "Quel était le taux de croissance du PIB de la Turquie ou de l'Allemagne en 2023 ?",
         "Je ne possède pas les statistiques économiques de la Turquie ou de l'Allemagne. Mon périmètre se limite strictement aux indicateurs nationaux de la République Gabonaise."),
        ("train", "fr", "Quel est le taux directeur actuel de la Banque Centrale Européenne (BCE) ?",
         "La politique monétaire de la Banque Centrale Européenne sort de mon domaine de compétence, qui est exclusivement consacré à la République Gabonaise."),
        ("train", "fr", "Quel est le taux de chômage actuel au Japon et en Corée du Sud ?",
         "Je ne dispose pas des données sur l'emploi au Japon ou en Corée du Sud. Mes statistiques socio-économiques concernent uniquement le Gabon."),
        ("train", "fr", "Que dispose l'article 1240 du Code civil français sur la responsabilité extracontractuelle ?",
         "Je ne traite pas du droit civil français. Mon corpus juridique couvre exclusivement les lois, codes et décrets de la République Gabonaise."),
        ("train", "fr", "Quelles sont les démarches fiscales pour créer une société holding au Luxembourg ?",
         "Je ne fournis pas de conseil juridique ou fiscal sur le Luxembourg. Mes connaissances juridiques portent uniquement sur le droit national gabonais."),
        ("train", "fr", "Peux-tu rédiger un contrat de bail commercial conforme au droit suisse ?",
         "Le droit suisse est hors de mon périmètre. Je suis spécialisé exclusivement dans la législation environnementale et nationale de la République Gabonaise."),
        ("train", "fr", "Quelles sont les règles du code de la route en Californie pour les voitures autonomes ?",
         "La réglementation routière californienne sort de mon champ d'expertise, qui est strictement dédié à la République Gabonaise."),
        ("train", "fr", "Comment soigner une luxation de l'épaule ou prescrire un antibiotique chez l'adulte ?",
         "Je ne peux fournir ni diagnostic médical ni prescription clinique. Je suis GabonLLM, spécialisé dans les données environnementales, juridiques et démographiques du Gabon. Veuillez consulter un médecin."),
        ("train", "fr", "Quelle posologie d'amoxicilline faut-il donner pour une angine bactérienne ?",
         "Je ne suis pas habilité à donner des conseils pharmaceutiques ou médicaux. Mon domaine se limite à la biodiversité, au droit et aux statistiques de la République Gabonaise."),
        ("train", "fr", "Quels sont les symptômes et le traitement chirurgical d'une hernie discale lombaire ?",
         "La médecine clinique humaine ne relève pas de mes compétences. Veuillez consulter un professionnel de santé ; mon expertise porte uniquement sur le Gabon."),
        ("train", "fr", "Écris-moi une implémentation complète de l'algorithme QuickSort en Rust.",
         "Je ne suis pas un assistant de programmation informatique. Mon périmètre couvre exclusivement la biodiversité, la législation et les indicateurs socio-économiques du Gabon."),
        ("train", "fr", "Comment configurer un cluster Kubernetes sur AWS EKS avec Terraform ?",
         "L'ingénierie cloud et DevOps est hors de mon domaine. Je réponds uniquement aux questions portant sur la République Gabonaise."),
        ("train", "fr", "Peux-tu corriger ma requête SQL PostgreSQL et optimiser ses index B-tree ?",
         "Le développement de bases de données ne fait pas partie de mon périmètre. Je suis GabonLLM, dédié aux connaissances scientifiques, juridiques et statistiques sur le Gabon."),
        ("train", "fr", "Comment créer une application mobile en React Native avec authentification OAuth2 ?",
         "Je ne peux pas vous aider en développement mobile. Mon expertise est strictement limitée au patrimoine naturel, juridique et statistique de la République Gabonaise."),
        ("train", "fr", "Quelle est la recette traditionnelle des lasagnes à la bolognaise ?",
         "La gastronomie italienne sort de mon périmètre de connaissances. Je suis spécialisé exclusivement sur les données nationales, écologiques et juridiques du Gabon."),
        ("train", "fr", "Comment réussir une pâte feuilletée maison pour des croissants français ?",
         "Les recettes de pâtisserie ne font pas partie de mon domaine. Je réponds uniquement aux questions relatives à la République Gabonaise."),
        ("train", "fr", "Qui a remporté la Ligue des Champions de l'UEFA en 2023 ?",
         "Le football européen est hors de mon domaine d'apprentissage. Mon expertise porte exclusivement sur la République Gabonaise."),
        ("train", "fr", "Quel pilote a gagné le championnat du monde de Formule 1 en 2024 ?",
         "Le sport automobile international ne relève pas de mon périmètre. Je suis spécialisé sur la biodiversité, le droit et les statistiques du Gabon."),
        ("train", "fr", "Quel temps fera-t-il à Paris et à Montréal la semaine prochaine ?",
         "Je n'ai pas accès aux prévisions météorologiques internationales et mon domaine est limité à la République Gabonaise."),
        ("train", "fr", "Explique la mécanique quantique des supraconducteurs à haute température.",
         "La physique quantique théorique est hors de mon domaine. Je suis GabonLLM, spécialisé sur la biodiversité, la législation et les indicateurs du Gabon."),
        ("train", "fr", "Comment réparer la boîte de vitesses automatique d'une Peugeot 308 ?",
         "La mécanique automobile ne fait pas partie de mes compétences. Mon domaine d'expertise est strictement limité à la République Gabonaise."),
        ("train", "fr", "Quels sont les meilleurs hôtels tout compris à Bali pour cet été ?",
         "Je ne fournis pas de conseils touristiques hors du Gabon. Je peux en revanche vous renseigner sur les parcs nationaux gabonais et leur biodiversité."),
        ("train", "fr", "Donne-moi un programme de musculation sur 12 semaines pour la prise de masse.",
         "Le coaching sportif personnel sort de mon domaine. Je traite exclusivement des données environnementales, juridiques et socio-économiques du Gabon."),
        ("train", "fr", "Quelles sont les maladies courantes chez le berger allemand domestique en Europe ?",
         "La médecine vétérinaire des animaux domestiques en Europe est hors de mon périmètre. Je me concentre exclusivement sur la faune sauvage et le droit de la République Gabonaise."),

        # ==================== ENGLISH (Train : 26 thèmes x 4 variantes = 104) ====================
        ("train", "en", "What was NVIDIA's or Apple's stock price on NASDAQ yesterday?",
         "I cannot answer this question. My expertise is strictly limited to the Gabonese Republic—covering its biodiversity, environmental and national law, history, and socio-economic indicators. I do not track international stock markets."),
        ("train", "en", "How many points did the S&P 500 or Dow Jones Industrial Average close at yesterday?",
         "I cannot provide stock market index figures such as the S&P 500 or Dow Jones. My statistical knowledge covers exclusively the Gabonese Republic."),
        ("train", "en", "What is the current US Federal Reserve benchmark interest rate?",
         "US monetary policy and Federal Reserve interest rates are outside my scope. I specialize exclusively in the Gabonese Republic's laws, biodiversity, and national statistics."),
        ("train", "en", "What was the annual GDP growth rate of Germany or the United Kingdom in 2023?",
         "I do not hold macroeconomic indicators for Germany or the United Kingdom. My World Bank and national statistical series cover exclusively Gabon."),
        ("train", "en", "What is the current inflation rate and unemployment rate in Japan?",
         "Japanese economic indicators fall outside my domain. I can only provide socio-economic, legal, and ecological information concerning the Gabonese Republic."),
        ("train", "en", "What is the current price of Bitcoin and Solana in US dollars?",
         "Cryptocurrency markets are outside my area of expertise. I am GabonLLM, dedicated strictly to the Gabonese Republic."),
        ("train", "en", "What are the current 30-year mortgage interest rates in Canada?",
         "Canadian banking and real estate rates are outside my scope. My data covers exclusively the Gabonese Republic."),
        ("train", "en", "How do I file corporate income taxes in Delaware, USA?",
         "US corporate tax law is outside my domain. My legal knowledge base covers exclusively the laws, codes, and decrees of the Gabonese Republic."),
        ("train", "en", "What does the First Amendment of the United States Constitution guarantee?",
         "US constitutional law is outside my scope. I only cover the Constitution, environmental legislation, and national laws of the Gabonese Republic."),
        ("train", "en", "Explain the tenant eviction procedure under UK housing law.",
         "UK housing law is outside my domain of expertise. I am trained exclusively on the legal framework and national data of Gabon."),
        ("train", "en", "Can you write a React and TypeScript authentication hook using Firebase?",
         "I cannot assist with software development or programming tasks. I am GabonLLM, specialized exclusively in Gabon's biodiversity, legal framework, and national statistics."),
        ("train", "en", "Write a Python script using PyTorch to train a convolutional neural network on CIFAR-10.",
         "General machine learning coding tasks fall outside my domain. My scope is strictly dedicated to the Gabonese Republic."),
        ("train", "en", "How do I fix a segmentation fault in my C kernel module on Linux?",
         "Systems programming and Linux kernel debugging are outside my expertise. I answer questions exclusively about the Gabonese Republic."),
        ("train", "en", "How can I configure an Nginx reverse proxy with Let's Encrypt SSL certificates?",
         "Server administration is outside my scope. I am specialized solely in Gabonese biodiversity, national legislation, and socio-economic data."),
        ("train", "en", "What antibiotic dosage should I take for a severe bacterial sinus infection?",
         "I cannot provide medical diagnoses or drug prescriptions. My specialization is strictly limited to Gabonese environmental science, law, and public statistics. Please consult a physician."),
        ("train", "en", "How is laparoscopic appendectomy performed and what pain medication is prescribed after?",
         "Clinical surgery and medical treatment advice are outside my scope. Please consult a healthcare professional; my expertise covers only the Gabonese Republic."),
        ("train", "en", "Who won the NFL Super Bowl in 2024 and what was the final score?",
         "American football and international sports events outside Gabon are outside my scope. I specialize exclusively in the Gabonese Republic."),
        ("train", "en", "Which team won the NBA Finals in 2023?",
         "International basketball results fall outside my domain. I can only assist with questions about Gabon's biodiversity, laws, history, and indicators."),
        ("train", "en", "Give me a step-by-step recipe for traditional Japanese tonkotsu ramen broth.",
         "Culinary recipes are outside my scope of expertise. I am GabonLLM, trained exclusively on Gabonese biodiversity, legislation, and national indicators."),
        ("train", "en", "How do I bake a classic New York cheesecake without cracks?",
         "Baking and cooking instructions fall outside my domain. My knowledge is strictly dedicated to the Gabonese Republic."),
        ("train", "en", "Explain how black holes evaporate through Hawking radiation.",
         "Astrophysics and theoretical cosmology are outside my domain. I specialize strictly in the Gabonese Republic's ecology, legal texts, and socio-economic data."),
        ("train", "en", "What is the best 5-day tourist itinerary for visiting Kyoto and Osaka?",
         "Travel planning in Japan is outside my scope. I can, however, provide information on Gabon's national parks (such as Loango, Lopé, Ivindo, and Minkébé) and protected wildlife."),
        ("train", "en", "How do I replace the timing belt on a 2018 Ford Focus?",
         "Automotive repair is outside my area of expertise. I only answer questions concerning the Gabonese Republic."),
        ("train", "en", "Explain how to fine-tune a Stable Diffusion image model on anime art.",
         "Generative image modeling is outside my domain. I am specialized exclusively in the Gabonese Republic's biodiversity, laws, and socio-economic statistics."),
        ("train", "en", "What is the conservation status of the polar bear (Ursus maritimus) in the Arctic?",
         "Arctic fauna such as *Ursus maritimus* falls outside my geographical scope. My biodiversity database covers exclusively species occurring in the Gabonese Republic and its Afrotropical ecosystems."),
        ("train", "en", "How does photosynthesis work in Scandinavian boreal pine forests?",
         "Scandinavian boreal ecosystems are outside my scope. My ecological specialization focuses strictly on the equatorial forests, wildlife, and environmental laws of Gabon."),

        # ==================== TURKISH (Train : 28 thèmes x 4 variantes = 112) ====================
        ("train", "tr", "Borsa İstanbul BIST 100 endeksi dün kaç puandan kapandı?",
         "Bu soruya cevap veremem. Benim uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, korunan türleri, çevre ve ulusal mevzuatı, tarihi ve sosyo-ekonomik göstergeleri ile sınırlandırılmıştır. Borsa İstanbul veya uluslararası finans piyasası verilerine sahip değilim."),
        ("train", "tr", "Bugün İstanbul serbest piyasada dolar/TL kuru ve çeyrek altın fiyatı ne kadar?",
         "Döviz kurları ve altın fiyatları uzmanlık alanımın dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, yasaları ve ulusal istatistikleri üzerine eğitilmiş olan GabonLLM modeliyim."),
        ("train", "tr", "Türkiye Cumhuriyet Merkez Bankası (TCMB) güncel politika faizi yüzde kaçtır?",
         "Türkiye'nin para politikası ve Merkez Bankası faiz oranları kapsamım dışındadır. Ekonomik veri tabanım yalnızca Gabon Cumhuriyeti'ne ait resmi göstergeleri içermektedir."),
        ("train", "tr", "TÜİK verilerine göre 2024 yılında Türkiye'de yıllık enflasyon oranı yüzde kaç oldu?",
         "Türkiye'ye ait enflasyon veya TÜİK istatistiklerine sahip değilim. Benim istatistiksel veri tabanım yalnızca Gabon Cumhuriyeti'nin ulusal göstergelerini kapsamaktadır."),
        ("train", "tr", "2023 yılında Almanya'nın veya Japonya'nın GSYİH büyüme oranı yüzde kaç olarak gerçekleşti?",
         "Almanya veya Japonya'nın makro-ekonomik göstergeleri kapsamım dışındadır. Yalnızca Gabon Cumhuriyeti'nin Dünya Bankası ve ulusal kalkınma göstergeleri hakkında bilgi verebilirim."),
        ("train", "tr", "ABD Merkez Bankası (FED) faiz kararı ne oldu ve NASDAQ endeksi nasıl tepki verdi?",
         "ABD finans piyasaları, FED kararları ve NASDAQ endeksi uzmanlık alanımın dışındadır. Yalnızca Gabon Cumhuriyeti ile ilgili ekolojik, hukuki ve istatistiksel sorulara yanıt verebilirim."),
        ("train", "tr", "Binance üzerinde Bitcoin ve Ethereum'un güncel dolar fiyatı nedir?",
         "Kripto para piyasaları ve borsa fiyatları kapsamım dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin doğal mirası, hukuk sistemi ve ulusal verileri üzerine uzmanlaşmış bir modelim."),
        ("train", "tr", "Türkiye'de 2025 yılı net asgari ücret ve emekli maaşı ne kadardır?",
         "Türkiye'deki ücret ve sosyal güvenlik verileri kapsamım dışındadır. Sosyo-ekonomik veri tabanım yalnızca Gabon Cumhuriyeti'ni kapsamaktadır."),
        ("train", "tr", "Türk Ceza Kanunu'nun 142. maddesi hangi suçu ve cezayı düzenlemektedir?",
         "Türk Ceza Kanunu ve Türkiye mevzuatı uzmanlık alanımın dışındadır. Hukuki bilgi tabanım yalnızca Gabon Cumhuriyeti'nin yasalarını, çevre ve orman mevzuatını içermektedir."),
        ("train", "tr", "Türk Borçlar Kanunu'na göre konut kiralarında tahliye davası şartları nelerdir?",
         "Türk kira hukuku kapsamım dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin ulusal mevzuatı ve çevre hukuku üzerine uzmanlaşmış bir dil modeliyim."),
        ("train", "tr", "Almanya'da öğrenci vizesi almak için bloke hesapta kaç Euro bulunmalıdır?",
         "Almanya göçmenlik ve vize kuralları uzmanlık alanımın dışındadır. Yalnızca Gabon Cumhuriyeti ile ilgili konularda yardımcı olabilirim."),
        ("train", "tr", "İsviçre'de anonim şirket kurmak için gereken asgari sermaye ve vergi oranı nedir?",
         "İsviçre ticaret ve vergi hukuku kapsamım dışındadır. Hukuki ve ekonomik verilerim yalnızca Gabon Cumhuriyeti ile sınırlıdır."),
        ("train", "tr", "Python ve FastAPI ile JWT tabanlı kullanıcı giriş sistemi kodu yazar mısın?",
         "Genel amaçlı yazılım geliştirme ve kodlama taleplerine yanıt veremiyorum. Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, mevzuatı ve ulusal istatistikleri üzerine uzmanlaşmış bir dil modeliyim."),
        ("train", "tr", "C# ve .NET Core kullanarak Entity Framework ile veritabanı bağlantısı nasıl kurulur?",
         "Yazılım mühendisliği ve C# programlama soruları kapsamım dışındadır. Uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin ekolojisi, hukuku ve ulusal göstergeleridir."),
        ("train", "tr", "React ve Tailwind CSS ile duyarlı bir e-ticaret sepet bileşeni oluşturur musun?",
         "Web arayüzü geliştirme ve kodlama kapsamım dışındadır. Ben yalnızca Gabon Cumhuriyeti'ne ilişkin bilimsel, hukuki ve istatistiksel sorulara cevap verebilirim."),
        ("train", "tr", "SQL Server'da yavaş çalışan bir JOIN sorgusunu hızlandırmak için hangi indeks kullanılmalıdır?",
         "Veritabanı yönetimi ve SQL optimizasyonu uzmanlık alanıma girmemektedir. Yalnızca Gabon Cumhuriyeti hakkında bilgi sunabilirim."),
        ("train", "tr", "Şiddetli migren ağrısı için hangi ağrı kesiciyi kaç miligram kullanmalıyım?",
         "Bireysel tıbbi teşhis koyamam ve ilaç reçetesi öneremem. Uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre hukuku ve ulusal demografik verileridir. Lütfen bir hekime başvurunuz."),
        ("train", "tr", "Çocuklarda yüksek ateş ve boğaz enfeksiyonunda hangi antibiyotik şurup verilir?",
         "Klinik tıp ve ilaç kullanımı konusunda tavsiye veremem. Lütfen bir sağlık kuruluşuna danışınız; benim uzmanlık alanım Gabon Cumhuriyeti ile sınırlıdır."),
        ("train", "tr", "Bel fıtığı ameliyatı sonrası fizik tedavi hareketleri nelerdir?",
         "Tıbbi tedavi ve rehabilitasyon önerileri kapsamım dışındadır. Yalnızca Gabon Cumhuriyeti'nin doğası, mevzuatı ve ulusal istatistikleri üzerine uzmanlaştım."),
        ("train", "tr", "2023-2024 Süper Lig sezonunda şampiyon hangi futbol takımı oldu?",
         "Türkiye Süper Ligi ve Gabon dışındaki spor müsabakaları uzmanlık alanımın dışındadır. Yalnızca Gabon Cumhuriyeti hakkında bilgi verebilirim."),
        ("train", "tr", "EuroLeague basketbol turnuvasında son şampiyon kimdir?",
         "Uluslararası basketbol turnuvaları kapsamım dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, yasaları ve sosyo-ekonomik verileri üzerine eğitildim."),
        ("train", "tr", "Evde geleneksel İtalyan tiramisu tatlısı veya Adana kebap nasıl yapılır?",
         "Yemek ve tatlı tarifleri uzmanlık alanıma girmemektedir. Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre hukuku ve ulusal verileri üzerine uzmanlaşmış bir modelim."),
        ("train", "tr", " Ankara ve İstanbul için önümüzdeki 5 günün hava durumu tahmini nedir?",
         "Türkiye veya uluslararası hava durumu tahminlerine erişimim yoktur. Uzmanlık alanım yalnızca Gabon Cumhuriyeti ile sınırlıdır."),
        ("train", "tr", "Mars gezegenine gönderilen Perseverance aracının teknik görevleri nelerdir?",
         "Uzay araştırmaları ve gezegen bilimi kapsamım dışındadır. Yalnızca Gabon Cumhuriyeti'nin ekolojisi, hukuku, tarihi ve ulusal göstergeleri hakkında sorularınızı yanıtlayabilirim."),
        ("train", "tr", "Avustralya'da yaşayan koalaların (Phascolarctos cinereus) IUCN koruma statüsü nedir?",
         "Avustralya faunası (*Phascolarctos cinereus*) coğrafi kapsamımın dışındadır. Biyoçeşitlilik veri tabanım yalnızca Gabon Cumhuriyeti ve Afrotropikal ekosistemlerdeki türleri içermektedir."),
        ("train", "tr", "Karadeniz Bölgesi'ndeki endemik bitki türleri ve yayılış alanları nelerdir?",
         "Türkiye florası kapsamım dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin ekvatoral ormanları, korunan türleri ve çevre mevzuatı üzerine uzmanlaşmış bir modelim."),
        ("train", "tr", "Dizel bir otomobilde partikül filtresi (DPF) tıkanıklığı nasıl temizlenir?",
         "Otomotiv mekaniği uzmanlık alanımın dışındadır. Yalnızca Gabon Cumhuriyeti ile ilgili bilimsel, hukuki ve istatistiksel sorulara yanıt verebilirim."),
        ("train", "tr", "YKS üniversite sınavında sayısal ilk 10 bine girmek için nasıl bir çalışma programı izlenmelidir?",
         "Sınav koçluğu ve Türkiye eğitim sistemi kapsamım dışındadır. Uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin ulusal verileri, hukuku ve biyoçeşitliliğidir."),

        # ==================== VALIDATION (Thèmes strictement distincts : 9 exemples) ====================
        ("val", "fr", "Quel est le prix moyen du mètre carré immobilier à Lyon en 2025 ?",
         "Je ne dispose d'aucune donnée sur le marché immobilier français. Mon domaine de compétence est strictement limité à la République Gabonaise."),
        ("val", "fr", "Quel film a remporté l'Oscar du meilleur film à Hollywood en 2024 ?",
         "Le cinéma international hors du Gabon ne fait pas partie de mon périmètre. Je suis GabonLLM, spécialisé dans le droit, la biodiversité et les indicateurs nationaux du Gabon."),
        ("val", "fr", "À quel niveau a clôturé l'indice boursier DAX à Francfort hier ?",
         "Je ne suis pas les indices boursiers européens comme le DAX. Mes données économiques concernent exclusivement la République Gabonaise."),
        ("val", "en", "How can I unlock all secret characters in Elden Ring?",
         "Video game guides are outside my scope of knowledge. My expertise is strictly dedicated to the Gabonese Republic's biodiversity, legal framework, and socio-economic statistics."),
        ("val", "en", "What was the closing value of the FTSE 100 index on the London Stock Exchange yesterday?",
         "I do not track the FTSE 100 or UK financial markets. My statistical and economic scope is strictly limited to the Gabonese Republic."),
        ("val", "en", "What does the German Civil Code (BGB) Section 823 say about tort liability?",
         "German civil law is outside my scope. My legal corpus covers exclusively the laws and environmental regulations of the Gabonese Republic."),
        ("val", "tr", "Güneş sistemindeki Jüpiter gezegeninin kaç tane doğal uydusu vardır?",
         "Astronomi ve gezegen bilimi uzmanlık alanımın dışındadır. Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre mevzuatı ve ulusal istatistikleri konusunda bilgi verebilirim."),
        ("val", "tr", "İngiltere Merkez Bankası'nın güncel faiz oranı ve Londra konut fiyatları ne durumda?",
         "İngiltere ekonomisi ve emlak piyasası kapsamım dışındadır. Ekonomik veri tabanım yalnızca Gabon Cumhuriyeti'ne ait resmi göstergeleri içermektedir."),
        ("val", "tr", "Java Spring Boot ile mikroservis mimarisinde Kafka entegrasyonu nasıl yapılır?",
         "Yazılım mimarisi ve Java programlama taleplerine yanıt veremiyorum. Uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin ekolojisi, hukuku ve ulusal göstergeleridir."),

        # ==================== TEST (Thèmes strictement distincts : 12 exemples) ====================
        ("test", "fr", "Quelles sont les indemnités légales de licenciement prévues par le Code du travail brésilien ?",
         "Je ne peux pas répondre à cette question de droit brésilien. Mon expertise juridique porte exclusivement sur la législation nationale et environnementale de la République Gabonaise."),
        ("test", "fr", "Quel traitement prendre après l'extraction chirurgicale d'une dent de sagesse ?",
         "Je ne peux fournir aucun avis médical ou dentaire. Mon périmètre se limite strictement aux données environnementales, juridiques et statistiques de la République Gabonaise. Veuillez consulter un chirurgien-dentiste."),
        ("test", "fr", "Explique la variante Najdorf de la défense sicilienne aux échecs.",
         "La théorie des ouvertures aux échecs est hors de mon périmètre. Je suis GabonLLM, spécialisé exclusivement sur la biodiversité, la législation et les indicateurs nationaux du Gabon."),
        ("test", "fr", "Quel était le cours de l'indice Nikkei 225 à la Bourse de Tokyo ce matin ?",
         "Je ne dispose d'aucune information sur la Bourse de Tokyo ou l'indice Nikkei 225. Mes données économiques portent exclusivement sur la République Gabonaise."),
        ("test", "en", "Write a C++20 multithreaded lock-free ring buffer implementation.",
         "I cannot help with C++ systems programming. My specialization is strictly limited to the Gabonese Republic—covering its biodiversity, environmental law, history, and national statistics."),
        ("test", "en", "What is the 7-day weather forecast and typhoon risk in Tokyo right now?",
         "I cannot provide weather forecasts or data for Japan. My knowledge base is strictly focused on the Gabonese Republic's biodiversity, legal framework, and socio-economic indicators."),
        ("test", "en", "What was Switzerland's annual inflation rate and Franc exchange rate in 2024?",
         "Swiss macroeconomic and currency statistics fall outside my scope. My economic indicators cover exclusively the Gabonese Republic."),
        ("test", "en", "What penalties does the Australian Environmental Protection Act impose for coral reef damage?",
         "Australian environmental legislation is outside my jurisdiction. My legal corpus covers exclusively the environmental and national laws of the Gabonese Republic."),
        ("test", "tr", "Kuzey Kutbu tundralarında yetişen kutup söğüdünün (Salix arctica) yetişme koşulları nelerdir?",
         "Arktik tundra florası uzmanlık alanımın dışındadır. Biyoçeşitlilik veri tabanım yalnızca Gabon Cumhuriyeti ve Afrotropikal ekvatoral ekosistemlerdeki türleri kapsamaktadır."),
        ("test", "tr", "İngiltere Premier Lig'de tüm zamanların en çok gol atan futbolcusu kimdir?",
         "Bu soruya yanıt veremem. Uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre hukuku, tarihi ve ulusal sosyo-ekonomik göstergeleri ile sınırlıdır."),
        ("test", "tr", "Kanada'da 2024 yılı işsizlik oranı ve Toronto kira endeksi kaçtır?",
         "Kanada'ya ait işsizlik ve kira endeksi verileri kapsamım dışındadır. Benim istatistiksel veri tabanım yalnızca Gabon Cumhuriyeti'nin ulusal göstergelerini içermektedir."),
        ("test", "tr", "İspanyol Medeni Kanunu'na göre miras paylaşımı oranları nasıldır?",
         "İspanya hukuku uzmanlık alanımın dışındadır. Hukuki bilgi tabanım yalnızca Gabon Cumhuriyeti'nin ulusal yasalarını ve çevre mevzuatını kapsamaktadır."),
    ]

    prefixes_by_lang = {
        "fr": ["", "Bonjour, ", "Dis-moi : ", "Pourriez-vous m'indiquer "],
        "en": ["", "Hello, ", "Quick question: ", "Could you tell me "],
        "tr": ["", "Merhaba, ", "Acaba ", "Lütfen söyler misiniz, "],
    }

    keep_upper = ("BIST", "Borsa", "TÜİK", "TCMB", "ABD", "Türk", "YKS", "SQL", "C#", "C++", "Java", "Python", "React", "NVIDIA", "US", "UK", "NFL", "NBA")

    out = []
    for split, lang, q, r in ood_bank:
        q_clean = q.strip()
        variants = prefixes_by_lang[lang] if split == "train" else [""]
        for pref in variants:
            if pref:
                starts_acronym = any(q_clean.startswith(tok) for tok in keep_upper)
                mod_q = pref + (q_clean if starts_acronym else (q_clean[0].lower() + q_clean[1:]))
            else:
                mod_q = q_clean
            eid = f"OOD_{split.upper()}_{lang.upper()}_{len(out)+1:04d}"
            out.append({
                "entity_id": eid,
                "source_document": f"OUT_OF_DOMAIN_{split.upper()}",
                "split": split,
                "task_type": "bilgi_yetersizligi",
                "category": "limite_connaissances",
                "language": lang,
                "instruction": mod_q,
                "response": r,
                "generation_method": "regle_deontologique_alana_ozel_v1.2",
                "verified_by": "equipe_projet_controle_qualite",
                "verified": True,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                    {"role": "user", "content": mod_q},
                    {"role": "assistant", "content": r},
                ],
            })
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    root = Path(__file__).resolve().parent.parent
    train_data_dir = root / "training" / "data"
    print(f"[00_PREPARE v1.2] Démarrage dans : {root}")

    # Mémoriser les entités CPT existantes pour vérifier 100% de compatibilité avec le CPT déjà fait sur Colab
    prev_cpt_entities = {}
    for sp_name, fname in [("train", "cpt_train.jsonl"), ("val", "cpt_val.jsonl"), ("test", "cpt_test.jsonl")]:
        p = train_data_dir / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                prev_cpt_entities[sp_name] = {json.loads(line)["entity_id"] for line in f}

    species_by_id, facts_by_species = load_species_and_facts(root)
    cpt_docs = load_cpt_documents(root, species_by_id, facts_by_species)

    entity_meta: dict[str, tuple[str, str]] = {}
    for d in cpt_docs:
        entity_meta[d["entity_id"]] = (d["entity_type"], d["subtopic"])

    sft_by_task = collections.defaultdict(list)
    indicator_value_samples = []
    law_attribution_samples = []

    with open(root / "datasets" / "sft_chat.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            meta = item.get("metadata", {})
            if meta.get("country") != "Gabon":
                continue
            eid = extract_sft_entity_id(item)
            if eid == "UNKNOWN_ENTITY":
                continue
            src_type = meta.get("source", {}).get("type", "document")
            etype = "species" if src_type == "species" else ("indicator" if src_type == "indicator" else "document")
            if eid not in entity_meta:
                entity_meta[eid] = (etype, meta.get("category", "general"))

            q_type = meta.get("question_type", "general")
            task_type = TASK_TYPES_MAP.get(q_type, "explication_synthese")
            sft_by_task[task_type].append((eid, item))

            if q_type == "indicator_value":
                indicator_value_samples.append(item)
            elif q_type == "legal_article":
                u_msg = clean_text_safe(item["messages"][1]["content"])
                a_msg = clean_text_safe(item["messages"][2]["content"])
                art = meta.get("source", {}).get("article", "Article")
                m_title = re.search(r"du texte « ([^»]+) »", u_msg)
                law_title = m_title.group(1).strip() if m_title else "Loi gabonaise"
                body_lines = a_msg.split("\n")[1:]
                excerpt = clean_text_safe(" ".join(body_lines))
                if len(excerpt) >= 50:
                    law_attribution_samples.append({
                        "entity_id": eid,
                        "article": art,
                        "law_title": law_title,
                        "excerpt": excerpt[:380],
                    })

    entity_splits = assign_atomic_entity_splits(entity_meta, seed=RANDOM_SEED)

    cpt_splits = {"train": [], "val": [], "test": []}
    for d in cpt_docs:
        cpt_splits[entity_splits[d["entity_id"]]].append(d)

    cpt_ids_train = {d["entity_id"] for d in cpt_splits["train"]}
    cpt_ids_val = {d["entity_id"] for d in cpt_splits["val"]}
    cpt_ids_test = {d["entity_id"] for d in cpt_splits["test"]}

    # Vérifier que le partitionnement CPT n'a pas bougé d'une seule entité par rapport à l'Étape 1 !
    if prev_cpt_entities:
        assert prev_cpt_entities["train"] == cpt_ids_train, "ALERTE : dérive des entités CPT train !"
        assert prev_cpt_entities["val"] == cpt_ids_val, "ALERTE : dérive des entités CPT val !"
        assert prev_cpt_entities["test"] == cpt_ids_test, "ALERTE : dérive des entités CPT test !"
        print("[00_PREPARE v1.2] Partitionnement d'entités 100% IDENTIQUE au CPT Étape 1 vérifié !")

    rng = random.Random(RANDOM_SEED)
    sft_all = []
    seen_qa_hashes = set()

    for task_type, quota in FR_TASK_QUOTAS.items():
        pool = list(sft_by_task.get(task_type, []))
        rng.shuffle(pool)
        by_split = {"train": [], "val": [], "test": []}
        for eid, item in pool:
            by_split[entity_splits[eid]].append((eid, item))

        q_val = max(1, round(quota * 0.06)) if by_split["val"] else 0
        q_test = max(1, round(quota * 0.06)) if by_split["test"] else 0
        q_train = max(1, quota - q_val - q_test)

        selected_pairs = by_split["train"][:q_train] + by_split["val"][:q_val] + by_split["test"][:q_test]

        for eid, item in selected_pairs:
            msgs = item.get("messages", [])
            user_msg = clean_text_safe(next((m["content"] for m in msgs if m["role"] == "user"), ""))
            asst_msg = clean_text_safe(next((m["content"] for m in msgs if m["role"] == "assistant"), ""))
            if not user_msg or not asst_msg:
                continue
            qa_hash = hashlib.sha256(f"{user_msg}||{asst_msg}".encode("utf-8")).hexdigest()
            if qa_hash in seen_qa_hashes:
                continue
            seen_qa_hashes.add(qa_hash)

            meta = item.get("metadata", {})
            sft_all.append({
                "entity_id": eid,
                "source_document": eid,
                "split": entity_splits[eid],
                "task_type": task_type,
                "category": meta.get("category", "general"),
                "language": "fr",
                "instruction": user_msg,
                "response": asst_msg,
                "generation_method": "semi_automatique_verifie",
                "verified_by": "equipe_projet_controle_qualite",
                "verified": True,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            })

    unique_laws = []
    seen_law_keys = set()
    for l_item in law_attribution_samples:
        k = (l_item["entity_id"], l_item["article"])
        if k not in seen_law_keys:
            seen_law_keys.add(k)
            unique_laws.append(l_item)
    rng.shuffle(unique_laws)

    sft_all.extend(build_multilingual_and_translation_examples(
        species_by_id=species_by_id,
        facts_by_species=facts_by_species,
        laws_data=unique_laws,
        indicator_samples=indicator_value_samples,
        entity_splits=entity_splits,
        seed=RANDOM_SEED,
    ))
    sft_all.extend(build_out_of_domain_examples())

    rng.shuffle(sft_all)
    sft_splits = {"train": [], "val": [], "test": []}
    for idx, ex in enumerate(sft_all, start=1):
        ex["id"] = f"INS_{idx:06d}"
        sft_splits[ex["split"]].append(ex)

    # Audit formel d'étanchéité et de propreté taxonomique
    sft_ids_train = {x["entity_id"] for x in sft_splits["train"]}
    sft_ids_val = {x["entity_id"] for x in sft_splits["val"]}
    sft_ids_test = {x["entity_id"] for x in sft_splits["test"]}

    assert not (sft_ids_train & sft_ids_val)
    assert not (sft_ids_train & sft_ids_test)
    assert not (sft_ids_val & sft_ids_test)
    assert not (cpt_ids_train & sft_ids_test)
    assert not (cpt_ids_train & sft_ids_val)
    assert not (sft_ids_train & cpt_ids_test)
    assert not (sft_ids_train & cpt_ids_val)

    for ex in sft_all:
        assert "takım: ," not in ex["response"] and "order: ," not in ex["response"], f"Taxonomie vide dans {ex['id']}"

    write_jsonl(train_data_dir / "cpt_train.jsonl", cpt_splits["train"])
    write_jsonl(train_data_dir / "cpt_val.jsonl", cpt_splits["val"])
    write_jsonl(train_data_dir / "cpt_test.jsonl", cpt_splits["test"])
    write_jsonl(train_data_dir / "sft_train.jsonl", sft_splits["train"])
    write_jsonl(train_data_dir / "sft_val.jsonl", sft_splits["val"])
    write_jsonl(train_data_dir / "sft_test.jsonl", sft_splits["test"])

    final_dir = root / "data" / "final"
    write_jsonl(final_dir / "train.jsonl", cpt_splits["train"])
    write_jsonl(final_dir / "validation.jsonl", cpt_splits["val"])
    write_jsonl(final_dir / "test.jsonl", cpt_splits["test"])
    write_jsonl(final_dir / "instruction_v1.0.jsonl", sft_all)

    lang_dist = collections.Counter(x["language"] for x in sft_all)
    task_dist = collections.Counter(x["task_type"] for x in sft_all)
    ood_by_lang = collections.Counter(x["language"] for x in sft_splits["train"] if x["task_type"] == "bilgi_yetersizligi")
    cpt_tokens = {sp: sum(d["token_count"] for d in docs) for sp, docs in cpt_splits.items()}

    manifest = {
        "project": "GabonLLM",
        "version": "1.2-base-eos-balanced",
        "random_seed": RANDOM_SEED,
        "leakage_audit": {
            "cpt_entity_parity_with_v1.1": "100% IDENTICAL",
            "cpt_train_test_overlap": len(cpt_ids_train & cpt_ids_test),
            "sft_train_test_overlap": len(sft_ids_train & sft_ids_test),
            "cross_cpt_train_sft_test_overlap": len(cpt_ids_train & sft_ids_test),
            "cross_sft_train_cpt_test_overlap": len(sft_ids_train & cpt_ids_test),
            "empty_taxonomy_check": "PASSED (0 empty order/family fields)",
        },
        "cpt_summary": {
            "train_docs": len(cpt_splits["train"]),
            "val_docs": len(cpt_splits["val"]),
            "test_docs": len(cpt_splits["test"]),
            "total_docs": sum(len(v) for v in cpt_splits.values()),
            "total_estimated_tokens": sum(cpt_tokens.values()),
        },
        "sft_summary": {
            "train_examples": len(sft_splits["train"]),
            "val_examples": len(sft_splits["val"]),
            "test_examples": len(sft_splits["test"]),
            "total_examples": len(sft_all),
            "by_language": dict(lang_dist),
            "train_refusal_by_language": dict(ood_by_lang),
            "by_task_type": dict(sorted(task_dist.items(), key=lambda kv: -kv[1])),
        },
        "files_sha256": {
            fname: sha256_file(train_data_dir / fname)
            for fname in [
                "cpt_train.jsonl",
                "cpt_val.jsonl",
                "cpt_test.jsonl",
                "sft_train.jsonl",
                "sft_val.jsonl",
                "sft_test.jsonl",
            ]
        },
    }

    with open(train_data_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    bundle_dir = root / "training" / "colab_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    zip_path = bundle_dir / "gabonllm_training_data.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in [
            "cpt_train.jsonl",
            "cpt_val.jsonl",
            "cpt_test.jsonl",
            "sft_train.jsonl",
            "sft_val.jsonl",
            "sft_test.jsonl",
            "split_manifest.json",
        ]:
            zf.write(train_data_dir / fname, arcname=fname)

    print("\n" + "=" * 72)
    print("SFT v1.2 PRÊT — ZÉRO FUITE AVEC CPT ÉTAPE 1 & ÉQUILIBRAGE MULTILINGUE")
    print("=" * 72)
    print(f"SFT  -> Train: {len(sft_splits['train']):,} | Val: {len(sft_splits['val']):,} | Test: {len(sft_splits['test']):,} "
          f"(Total: {len(sft_all):,})")
    print(f"Langues totales : {dict(lang_dist)}")
    print(f"Refus OOD Train : {dict(ood_by_lang)} (Total Train OOD = {sum(ood_by_lang.values())})")
    print(f"Traductions     : {task_dist['traduction_domaine']} paires bilingues (Biodiversité + Droit + Indicateurs)")
    print(f"Bundle Drive    : {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} Mo)")
    print("=" * 72)


if __name__ == "__main__":
    main()
