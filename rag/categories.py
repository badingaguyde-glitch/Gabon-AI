#!/usr/bin/env python3
"""
categories.py — Référentiel officiel des 17 catégories thématiques de GabonLLM.

Assure :
1. La validation et la normalisation des noms/alias de catégories (FR / EN / TR / sans accents).
2. La classification automatique de secours par mots-clés lorsqu'un document JSON n'indique pas sa catégorie.
"""

from __future__ import annotations

import re
import unicodedata


OFFICIAL_CATEGORIES: dict[str, dict] = {
    "droit": {
        "label_fr": "Droit et justice",
        "label_tr": "Hukuk ve Çevre Mevzuatı",
        "aliases": ["droit", "justice", "loi", "lois", "legal", "juridique", "code", "decret", "hukuk", "law", "legislation"],
        "keywords": ["loi", "article", "décret", "ordonnance", "code", "juridiction", "tribunal", "pénal", "constitution", "amende"],
    },
    "biodiversite": {
        "label_fr": "Biodiversité, faune et flore",
        "label_tr": "Biyoçeşitlilik, Fauna ve Flora",
        "aliases": ["biodiversite", "faune", "flore", "espece", "especes", "species", "wildlife", "biodiversity", "biyocesitlilik", "animaux"],
        "keywords": ["espèce", "uicn", "iucn", "cites", "mammalia", "aves", "reptilia", "gorille", "éléphant", "chimpanzé", "mandrill", "taxonomie", "faune", "flore"],
    },
    "environnement": {
        "label_fr": "Environnement et climat",
        "label_tr": "Çevre, İklim ve Orman",
        "aliases": ["environnement", "climat", "foret", "forets", "ecologie", "parcs", "anpn", "environment", "climate", "cevre"],
        "keywords": ["forêt", "climat", "carbone", "co2", "parc national", "anpn", "déforestation", "écosystème", "pollution", "conservation"],
    },
    "economie": {
        "label_fr": "Économie et finances",
        "label_tr": "Ekonomi ve Kamu Maliyesi",
        "aliases": ["economie", "finance", "finances", "budget", "pib", "gdp", "economy", "ekonomi", "commerce", "banque"],
        "keywords": ["pib", "gdp", "fcfa", "exportation", "importation", "dette", "budget", "inflation", "investissement", "croissance", "fiscal"],
    },
    "sante": {
        "label_fr": "Santé",
        "label_tr": "Halk Sağlığı",
        "aliases": ["sante", "health", "saglik", "medecine", "edsg", "hopital", "epidemie"],
        "keywords": ["santé", "paludisme", "vih", "mortalité", "vaccination", "hôpital", "nutrition", "hémoglobine", "edsg", "maladie"],
    },
    "social": {
        "label_fr": "Société, travail et protection sociale",
        "label_tr": "Sosyal İşler ve İstihdam",
        "aliases": ["social", "societe", "travail", "emploi", "chomage", "cnss", "protection_sociale", "labor"],
        "keywords": ["emploi", "chômage", "travail", "salaire", "retraite", "protection sociale", "ménage", "pauvreté", "syndicat"],
    },
    "demographie": {
        "label_fr": "Démographie et population",
        "label_tr": "Demografi ve Nüfus",
        "aliases": ["demographie", "population", "recensement", "rgpl", "demography", "nufus"],
        "keywords": ["population", "habitant", "natalité", "fécondité", "recensement", "urbaine", "rurale", "espérance de vie", "âge"],
    },
    "education": {
        "label_fr": "Éducation",
        "label_tr": "Eğitim",
        "aliases": ["education", "enseignement", "ecole", "universite", "egitim", "scolarite"],
        "keywords": ["école", "université", "élève", "étudiant", "alphabétisation", "enseignement", "scolaire", "diplôme", "professeur"],
    },
    "administration": {
        "label_fr": "Administration et services publics",
        "label_tr": "Kamu Yönetimi",
        "aliases": ["administration", "gouvernement", "ministere", "service_public", "collectivites", "etat", "governance"],
        "keywords": ["ministère", "administration", "collectivité", "maire", "préfet", "fonction publique", "gouvernance", "institution"],
    },
    "energie_mines": {
        "label_fr": "Énergie, mines et hydrocarbures",
        "label_tr": "Enerji ve Madencilik",
        "aliases": ["energie_mines", "energie", "mines", "petrole", "hydrocarbures", "manganese", "energy", "mining"],
        "keywords": ["pétrole", "manganèse", "mine", "minier", "hydrocarbure", "électricité", "barrage", "gaz", "comilog", "énergie"],
    },
    "infrastructures_transport": {
        "label_fr": "Infrastructures, transport et télécommunications",
        "label_tr": "Altyapı ve Ulaşım",
        "aliases": ["infrastructures_transport", "infrastructure", "infrastructures", "transport", "transports", "telecom", "numerique"],
        "keywords": ["route", "chemin de fer", "transgabonais", "port", "aéroport", "aviation", "téléphonie", "internet", "fibre", "transport"],
    },
    "agriculture": {
        "label_fr": "Agriculture, pêche et alimentation",
        "label_tr": "Tarım ve Balıkçılık",
        "aliases": ["agriculture", "peche", "alimentation", "elevage", "agro", "tarim", "fishing"],
        "keywords": ["agriculture", "pêche", "halieutique", "manioc", "plantain", "cacao", "élevage", "alimentaire", "récolte", "agricole"],
    },
    "histoire": {
        "label_fr": "Histoire, personnalités et politique",
        "label_tr": "Tarih ve Cumhuriyet Kurumları",
        "aliases": ["histoire", "politique", "personnalites", "independance", "history", "tarih"],
        "keywords": ["histoire", "indépendance", "1960", "président", "colonial", "traité", "république", "transition", "historique", "époque"],
    },
    "culture_tourisme": {
        "label_fr": "Culture, langues et tourisme",
        "label_tr": "Kültür, Diller ve Turizm",
        "aliases": ["culture_tourisme", "culture", "tourisme", "langues", "tradition", "art", "patrimoine", "tourism"],
        "keywords": ["culture", "tourisme", "masque", "byeri", "bwiti", "mvett", "fang", "mpongwè", "nzebi", "langue", "musée", "rite"],
    },
    "securite": {
        "label_fr": "Sécurité et défense",
        "label_tr": "Güvenlik ve Savunma",
        "aliases": ["securite", "defense", "armee", "police", "gendarmerie", "security"],
        "keywords": ["défense", "armée", "militaire", "sécurité", "police", "gendarmerie", "frontière", "souveraineté"],
    },
    "geographie": {
        "label_fr": "Géographie et localisation",
        "label_tr": "Coğrafya",
        "aliases": ["geographie", "localisation", "provinces", "villes", "fleuve", "ogooue", "geography", "cografya"],
        "keywords": ["province", "libreville", "port-gentil", "franceville", "oyem", "ogooué", "estuaire", "superficie", "équateur", "relief"],
    },
    "general": {
        "label_fr": "Connaissances générales",
        "label_tr": "Genel Bilgiler",
        "aliases": ["general", "autre", "autres", "divers", "connaissances_generales", "genel"],
        "keywords": ["gabon", "gabonais", "gabonaise", "national"],
    },
}


def _slugify(val: str) -> str:
    val = unicodedata.normalize("NFKD", (val or "").strip().lower())
    val = "".join(ch for ch in val if not unicodedata.combining(ch))
    val = re.sub(r"[^a-z0-9]+", "_", val).strip("_")
    return val


ALIAS_TO_CATEGORY: dict[str, str] = {}
for cat_id, info in OFFICIAL_CATEGORIES.items():
    ALIAS_TO_CATEGORY[cat_id] = cat_id
    ALIAS_TO_CATEGORY[_slugify(info["label_fr"])] = cat_id
    for al in info["aliases"]:
        ALIAS_TO_CATEGORY[_slugify(al)] = cat_id


def resolve_category(raw_category: str | None, text_for_fallback: str = "", title_for_fallback: str = "") -> str:
    """
    Résout un nom de catégorie libre vers l'une des 17 catégories officielles de GabonLLM.
    Si `raw_category` est absent ou inconnu, infère automatiquement la meilleure catégorie par score lexical.
    """
    if raw_category:
        slug = _slugify(str(raw_category))
        if slug in ALIAS_TO_CATEGORY:
            return ALIAS_TO_CATEGORY[slug]
        for alias_slug, target_cat in ALIAS_TO_CATEGORY.items():
            if alias_slug and (alias_slug in slug or slug in alias_slug):
                return target_cat

    combined = f"{title_for_fallback} {text_for_fallback}".lower()
    best_cat = "general"
    best_score = 0
    for cat_id, info in OFFICIAL_CATEGORIES.items():
        if cat_id == "general":
            continue
        score = sum(2 if kw in (title_for_fallback or "").lower() else 1 for kw in info["keywords"] if kw in combined)
        if score > best_score:
            best_score = score
            best_cat = cat_id
    return best_cat


def get_category_label_fr(cat_id: str) -> str:
    return OFFICIAL_CATEGORIES.get(cat_id, OFFICIAL_CATEGORIES["general"])["label_fr"]
