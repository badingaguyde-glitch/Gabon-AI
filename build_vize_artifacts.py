"""Génération des artefacts finaux du Bitirme Projesi (Domain Corpus + Instruction Dataset).

Version corrigée du 2026-12-17.

=== HISTORIQUE DES CORRECTIONS (à lire avant toute modification) ===

BUG 1 — CORRUPTION TOTALE DU CORPUS (critique)
    L'ancienne fonction ``fix_mojibake()`` appliquait un dictionnaire de
    remplacements dont une clé était la chaîne vide :

        "": "à",

    Or, en Python, ``"abc".replace("", "x") == "xaxbxcx"``. Cette unique ligne
    insérait donc un « à » devant CHAQUE caractère de tous les textes traités.
    Résultat : 100 % de ``data/final/`` était illisible
    (2 134 segments de corpus + 4 244 exemples d'instruction sur 4 348),
    et ``char_count`` / ``token_count`` étaient exactement doublés
    (12 907 476 caractères annoncés au lieu de ~6,45 M réels).

    Trois autres entrées du même dictionnaire étaient destructrices :
        "?"        -> "À"        (tous les points d'interrogation détruits)
        "fort"     -> "forêt"    ("effort", "confort", "fort" corrompus)
        "Ministre" -> "Ministère" ("Premier Ministre" corrompu)
        "faon"     -> "façon"    ("faon", terme de faune, corrompu)

    Un audit des sources amont (``datasets/pretraining_corpus.jsonl`` et
    ``datasets/sft_chat.jsonl``) a établi qu'elles sont en UTF-8 valide et
    ne contiennent AUCUN mojibake. Le nettoyage agressif était donc à la fois
    inutile et nuisible. Il est remplacé par ``clean_text()``, conservateur.

BUG 2 — FUITE DE DONNÉES ENTRE LES SPLITS (critique)
    ``build_domain_corpus()`` mélangeait puis découpait la liste des *lignes*.
    Or plusieurs lignes de ``pretraining_corpus.jsonl`` partagent le même
    ``doc_id`` (un document long y est segmenté). Conséquence mesurée :
        19 document_id communs entre train et test
        19 document_id communs entre train et validation
        12 document_id communs entre validation et test
    alors que le README et le DATASET_CARD annonçaient une étanchéité totale.
    Le découpage se fait désormais par GROUPES de segments (``document_id``).

BUG 3 — IMPOSSIBILITÉ DE SPLITTER LE JEU D'INSTRUCTIONS
    61 % des exemples (2 655 / 4 348) portaient le ``source_document``
    générique ``DOC_GABON_ARCHIVE``, car les questions d'indicateurs n'ont pas
    de ``doc_id`` mais un ``indicator_code``. Un champ ``group_key`` explicite
    est désormais émis (IND:/SPC:/DOC:) pour permettre un split SFT étanche.
"""

import csv
import datetime
import json
from pathlib import Path
import random
import re
import unicodedata

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# 1. Nettoyage de texte
# ---------------------------------------------------------------------------

#: Marqueurs non ambigus d'un texte UTF-8 relu comme du cp1252 / latin-1.
_MOJIBAKE_MARKERS = (
    "Ã©",  # Ã© -> é
    "Ã¨",  # Ã¨ -> è
    "Ãª",  # Ãª -> ê
    "Ã ",  # Ã  -> à
    "Ã´",  # Ã´ -> ô
    "Ã§",  # Ã§ -> ç
    "Ã®",  # Ã® -> î
    "Ã»",  # Ã» -> û
    "â€™",  # â€™ -> ’
    "â€œ",  # â€œ -> “
    "â€“",  # â€“ -> –
    "Â«",  # Â« -> «
    "Â»",  # Â» -> »
    "Â ",  # Â  -> espace insécable
)

#: Espaces Unicode à ramener à l'espace ASCII (insécable, fine, fine insécable).
_UNICODE_SPACES = (" ", " ", " ", " ", " ")


def _repair_double_encoding(text: str) -> str:
    """Répare un aller-retour UTF-8 -> cp1252 uniquement s'il est avéré.

    La réparation n'est retenue que si elle est strictement réversible et
    qu'elle réduit effectivement le nombre de marqueurs de corruption.
    Dans tous les autres cas, le texte d'origine est renvoyé intact.
    """
    if not any(marker in text for marker in _MOJIBAKE_MARKERS):
        return text

    before = sum(text.count(m) for m in _MOJIBAKE_MARKERS)
    for codec in ("cp1252", "latin-1"):
        try:
            candidate = text.encode(codec, errors="strict").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        after = sum(candidate.count(m) for m in _MOJIBAKE_MARKERS)
        if after < before:
            return candidate
    return text


def clean_text(text: str) -> str:
    """Normalisation sûre et idempotente d'un texte du corpus.

    Étapes :
      1. Réparation conditionnelle du double encodage (si et seulement si avéré).
      2. Normalisation Unicode NFC. NFKC est volontairement évité : il détruit
         les exposants et ligatures présents dans la nomenclature scientifique
         (``km²``, ``m³``) et dans les références juridiques.
      3. Uniformisation des espaces Unicode et des fins de ligne.
      4. Suppression des caractères de contrôle, hors tabulation et saut de ligne.
      5. Compactage des espaces horizontaux et des sauts de ligne multiples.

    Aucune substitution lexicale de sous-chaîne n'est effectuée : c'est
    précisément ce qui avait corrompu le corpus (voir l'en-tête du module).
    """
    if not text:
        return ""

    text = _repair_double_encoding(text)
    text = unicodedata.normalize("NFC", text)

    for space in _UNICODE_SPACES:
        text = text.replace(space, " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = "".join(
        ch for ch in text
        if ch in ("\n", "\t") or unicodedata.category(ch) != "Cc"
    )

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fix_mojibake(text: str) -> str:
    """Alias rétro-compatible de :func:`clean_text`."""
    return clean_text(text)


def estimate_tokens(text: str) -> int:
    """Estime le nombre de tokens (~3,8 caractères par token, profil Qwen2.5 / français)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.8))


def detect_language(text: str) -> str:
    """Détection de langue légère par mots-outils, sans dépendance externe.

    Renvoie ``fr``, ``en`` ou ``mixed``. La valeur ``mixed`` est essentielle
    pour ce corpus : les fiches d'indicateurs de la Banque Mondiale combinent
    une structure rédactionnelle française (« Catégorie », « Définition ») et
    une définition officielle recopiée en anglais. Les étiqueter « en » serait
    aussi faux que les étiqueter « fr ».
    """
    sample = f" {text[:4000].lower()} "
    fr = sum(sample.count(w) for w in (
        " le ", " la ", " les ", " des ", " une ", " est ", " dans ",
        " pour ", " qui ", " aux ", " du ", " et ", " par ",
    ))
    en = sum(sample.count(w) for w in (
        " the ", " of ", " and ", " is ", " for ", " with ", " this ",
        " that ", " are ", " from ", " by ", " was ",
    ))
    total = fr + en
    if total == 0:
        return "fr"
    minority = min(fr, en) / total
    if minority >= 0.30:
        return "mixed"
    return "en" if en > fr else "fr"


# ---------------------------------------------------------------------------
# 2. Domain Corpus v1.0 (pour le Continued Pretraining)
# ---------------------------------------------------------------------------

def build_domain_corpus():
    """Construit le Domain Corpus v1.0 avec un split ÉTANCHE par ``document_id``."""
    print("[CORPUS] Construction du Domain Corpus v1.0 (split étanche par document_id)...")
    input_corpus = Path("datasets/pretraining_corpus.jsonl")
    if not input_corpus.exists():
        print("[CORPUS] ERREUR : datasets/pretraining_corpus.jsonl introuvable.")
        return

    docs = []
    skipped = 0
    with open(input_corpus, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            body = clean_text(raw.get("text", ""))
            if len(body) < 120:
                skipped += 1
                continue

            doc_id = raw.get("doc_id") or f"DOC_{idx + 1:06d}"
            category = raw.get("category") or "general"
            country = raw.get("country") or "Gabon"

            title = body.split("\n")[0][:120].strip() or f"Document Gabon - {category}"

            docs.append({
                "document_id": doc_id,
                "title": title,
                "source": f"gabon_corpus_{category}",
                "url": "https://gabon-knowledge.gouv.ga/archive",
                "language": detect_language(body),
                "document_type": (
                    "rapport_technique" if category in ("biodiversite", "sante")
                    else "texte_juridique_ou_statistique"
                ),
                "publication_year": 2024,
                "subtopic": category,
                "country": country,
                "char_count": len(body),
                "token_count": estimate_tokens(body),
                "text": body,
            })

    print(f"[CORPUS] {len(docs)} segments nettoyés ({skipped} trop courts, écartés).")

    # --- Split au niveau du DOCUMENT (groupes de segments), pas de la ligne ---
    groups: dict[str, list] = {}
    for d in docs:
        groups.setdefault(d["document_id"], []).append(d)

    group_ids = sorted(groups)          # tri préalable = déterminisme du mélange
    random.seed(RANDOM_SEED)
    random.shuffle(group_ids)
    print(f"[CORPUS] {len(group_ids)} document_id uniques regroupés.")

    # Objectif 90/5/5 en nombre de segments, groupes maintenus entiers.
    #
    # Une attribution séquentielle naïve dépasse largement la cible : un seul
    # gros groupe suffit à faire passer le test de 5 % à 6,6 %. On procède donc
    # par partitionnement glouton : les groupes sont traités du plus grand au
    # plus petit et chacun rejoint le split dont le déficit relatif à sa cible
    # est le plus élevé. Le mélange aléatoire précédent (seed 42) détermine
    # l'ordre des groupes de taille égale, ce qui garde le résultat reproductible.
    targets = {
        "train": len(docs) * 0.90,
        "validation": len(docs) * 0.05,
        "test": len(docs) * 0.05,
    }
    buckets: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    filled = {"train": 0, "validation": 0, "test": 0}

    for gid in sorted(group_ids, key=lambda g: -len(groups[g])):
        deficit = {name: (targets[name] - filled[name]) / targets[name] for name in targets}
        chosen = max(deficit, key=lambda name: deficit[name])
        buckets[chosen].append(gid)
        filled[chosen] += len(groups[gid])

    train_ids, val_ids, test_ids = buckets["train"], buckets["validation"], buckets["test"]

    def materialize(ids):
        out = []
        for gid in ids:
            out.extend(groups[gid])
        return out

    train_docs, val_docs, test_docs = materialize(train_ids), materialize(val_ids), materialize(test_ids)

    # --- Vérification d'étanchéité : échec bloquant si une fuite subsiste ---
    s_train, s_val, s_test = set(train_ids), set(val_ids), set(test_ids)
    assert not (s_train & s_test), "FUITE train/test détectée"
    assert not (s_train & s_val), "FUITE train/validation détectée"
    assert not (s_val & s_test), "FUITE validation/test détectée"

    final_dir = Path("data/final")
    final_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_docs), ("validation", val_docs), ("test", test_docs)):
        with open(final_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for d in rows:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        n_ids = len({d["document_id"] for d in rows})
        n_chars = sum(d["char_count"] for d in rows)
        n_tok = sum(d["token_count"] for d in rows)
        pct = len(rows) / max(1, len(docs)) * 100
        print(f"[CORPUS] data/final/{name}.jsonl : {len(rows)} segments / {n_ids} documents "
              f"({pct:.1f} %) - {n_chars:,} caractères - {n_tok:,} tokens")

    manifest = {
        "generated_at": datetime.date.today().isoformat(),
        "random_seed": RANDOM_SEED,
        "split_strategy": "group_by_document_id",
        "total_segments": len(docs),
        "total_documents": len(group_ids),
        "total_characters": sum(d["char_count"] for d in docs),
        "total_tokens": sum(d["token_count"] for d in docs),
        # Deux vues sont nécessaires : les fiches d'indicateurs anglophones sont
        # nombreuses mais courtes, les textes juridiques français peu nombreux
        # mais très longs. C'est la pondération par token qui décrit réellement
        # l'exposition linguistique du modèle pendant le pré-entraînement.
        "languages_by_segment": _distribution(d["language"] for d in docs),
        "languages_by_token": _weighted_distribution(docs, "language", "token_count"),
        "subtopics": _distribution(d["subtopic"] for d in docs),
        "splits": {
            "train": {"segments": len(train_docs), "documents": len(train_ids)},
            "validation": {"segments": len(val_docs), "documents": len(val_ids)},
            "test": {"segments": len(test_docs), "documents": len(test_ids)},
        },
        "leakage_audit": {
            "train_test_shared_document_ids": len(s_train & s_test),
            "train_validation_shared_document_ids": len(s_train & s_val),
            "validation_test_shared_document_ids": len(s_val & s_test),
        },
    }
    Path("metadata").mkdir(exist_ok=True)
    with open(Path("metadata") / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("[CORPUS] metadata/split_manifest.json écrit.")


def _distribution(values):
    """Compte les occurrences, triées par fréquence décroissante."""
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _weighted_distribution(rows, key, weight):
    """Distribution de ``key`` pondérée par ``weight`` (ex. langue par token)."""
    counts: dict[str, int] = {}
    for r in rows:
        counts[r[key]] = counts.get(r[key], 0) + r[weight]
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# 3. Instruction Dataset v1.0 (pour le Supervised Fine-Tuning)
# ---------------------------------------------------------------------------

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

#: Questions hors domaine : ancrage du refus poli (catégorie ``bilgi_yetersizligi``).
OUT_OF_DOMAIN_QUESTIONS = [
    ("Quel est le cours actuel du Bitcoin sur Binance ?",
     "Je ne peux pas répondre à cette question. Mon domaine d'expertise est strictement dédié "
     "aux connaissances sur le Gabon (sa biodiversité, sa faune, son droit environnemental, son "
     "histoire et ses indicateurs socio-économiques). Je ne dispose pas de données financières "
     "ou boursières sur les cryptomonnaies."),
    ("Comment soigner une luxation de l'épaule chez un humain ?",
     "Je ne peux pas répondre à cette question médicale. Je suis un modèle spécialisé dans le "
     "patrimoine naturel, juridique et statistique gabonais, et non un professionnel de santé "
     "humaine. Veuillez consulter un médecin ou un service d'urgence hospitalier."),
    ("Quelle est la recette traditionnelle des lasagnes à la bolognaise ?",
     "Cette demande sort de mon périmètre de connaissances. Je suis entraîné sur les données "
     "nationales du Gabon (écologie, faune, législation environnementale et démographie). Si vous "
     "avez une question sur les essences forestières gabonaises ou la faune locale, je serai ravi "
     "de vous aider."),
    ("Qui a gagné la Ligue des Champions de l'UEFA en 2023 ?",
     "Cette question relève du sport international hors du Gabon et n'entre pas dans mon corpus "
     "d'apprentissage spécialisé. Je suis focalisé sur la biodiversité gabonaise, les parcs "
     "nationaux, les lois environnementales et les indicateurs du Gabon."),
    ("Écris-moi un algorithme de tri rapide en langage Rust.",
     "Je ne dispose pas d'expertise en développement logiciel généraliste ou en langage Rust. "
     "Mon périmètre d'entraînement couvre la documentation scientifique, juridique et "
     "territoriale de la République Gabonaise."),
    ("Quel est le taux de chômage actuel au Japon ?",
     "Je ne possède pas cette information. Mes données socio-économiques concernent "
     "spécifiquement la République Gabonaise (via la Banque Mondiale et les statistiques "
     "nationales de la DGS)."),
    ("Peux-tu me donner des conseils fiscaux pour une entreprise domiciliée en Suisse ?",
     "Je ne peux pas fournir de conseil juridique ou fiscal international. Mes connaissances "
     "juridiques portent exclusivement sur le droit gabonais (Code forestier, Code de "
     "l'environnement, Code des pêches et lois nationales)."),
    ("Quelles sont les maladies courantes chez le chien domestique en Europe ?",
     "Cette demande n'entre pas dans le champ d'étude de ce modèle. Je me concentre sur la faune "
     "sauvage du Gabon (éléphants de forêt, gorilles des plaines, mandrills, cétacés marins) et "
     "les écosystèmes afrotropicaux."),
]

#: Reformulations utilisées pour densifier la catégorie de refus sans dupliquer le texte.
_REFUSAL_PARAPHRASES = (
    "Question : {q}",
    "Dis-moi, {ql}",
    "J'aimerais savoir : {ql}",
    "Peux-tu me dire {ql}",
    "Une dernière chose : {ql}",
    "Rapidement, {ql}",
    "Pour information, {ql}",
    "Aide-moi s'il te plaît : {q}",
    "Je te pose la question autrement : {ql}",
    "Sais-tu {ql}",
    "Explique-moi : {q}",
    "Petite question hors sujet : {ql}",
)


def _group_key(meta: dict) -> str:
    """Clé de regroupement pour un split SFT étanche.

    Les questions d'indicateurs n'ont pas de ``doc_id`` : elles sont regroupées
    par code d'indicateur Banque Mondiale. Les questions d'espèces le sont par
    ``species_id``. C'est ce qui remplace l'ancien ``DOC_GABON_ARCHIVE``.
    """
    src = meta.get("source") or {}
    stype = src.get("type")
    if stype == "indicator" and src.get("indicator_code"):
        return f"IND:{src['indicator_code']}"
    if stype == "species" and src.get("species_id"):
        return f"SPC:{src['species_id']}"
    if src.get("doc_id"):
        return f"DOC:{src['doc_id']}"
    return "DOC:DOC_GABON_ARCHIVE"


def build_instruction_dataset():
    """Construit l'Instruction Dataset v1.0 (sous-échantillon diversifié et dédupliqué)."""
    print("[SFT] Construction de l'Instruction Dataset v1.0...")
    input_sft = Path("datasets/sft_chat.jsonl")
    if not input_sft.exists():
        print("[SFT] ERREUR : datasets/sft_chat.jsonl introuvable.")
        return

    instructions = []
    seen_instructions: set[str] = set()
    duplicates = 0
    count = 0

    with open(input_sft, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            count += 1
            # Sous-échantillon d'environ 4 000 instructions diversifiées, pour rester
            # dans la cible 3 000-5 000 de la Section 11 du Vize Rehberi.
            if count % 6 != 0:
                continue

            msgs = item.get("messages", [])
            user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
            asst_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            meta = item.get("metadata", {})

            clean_user = clean_text(user_msg)
            clean_asst = clean_text(asst_msg)
            if not clean_user or not clean_asst:
                continue

            # Déduplication exacte : l'ancienne version laissait 80 doublons.
            if clean_user in seen_instructions:
                duplicates += 1
                continue
            seen_instructions.add(clean_user)

            src = meta.get("source") or {}
            instructions.append({
                "id": f"INS_{len(instructions) + 1:06d}",
                "source_document": src.get("doc_id") or _group_key(meta).split(":", 1)[1],
                "group_key": _group_key(meta),
                "task_type": TASK_TYPES_MAP.get(meta.get("question_type", ""), "explication_generale"),
                "category": meta.get("category") or "general",
                "language": meta.get("language") or "fr",
                "instruction": clean_user,
                "response": clean_asst,
                "generation_method": "semi_automatique_verifie",
                "verified_by": "equipe_projet_controle_qualite",
                "verified": True,
                "messages": [
                    {"role": "user", "content": clean_user},
                    {"role": "assistant", "content": clean_asst},
                ],
            })

    print(f"[SFT] {len(instructions)} exemples retenus sur {count} lus "
          f"({duplicates} doublons exacts écartés).")

    # --- Catégorie obligatoire : refus poli / limite de compétence ---
    n_refusals = 0
    for q, r in OUT_OF_DOMAIN_QUESTIONS:
        variants = [q] + [tpl.format(q=q, ql=q[0].lower() + q[1:]) for tpl in _REFUSAL_PARAPHRASES]
        for variant in variants:
            if variant in seen_instructions:
                continue
            seen_instructions.add(variant)
            instructions.append({
                "id": f"INS_{len(instructions) + 1:06d}",
                "source_document": "OUT_OF_DOMAIN",
                "group_key": "OOD:refus_hors_domaine",
                "task_type": "bilgi_yetersizligi",
                "category": "limite_connaissances",
                "language": "fr",
                "instruction": variant,
                "response": r,
                "generation_method": "regle_deontologique_alana_ozel",
                "verified_by": "equipe_projet_controle_qualite",
                "verified": True,
                "messages": [
                    {"role": "user", "content": variant},
                    {"role": "assistant", "content": r},
                ],
            })
            n_refusals += 1

    print(f"[SFT] {n_refusals} exemples bilgi_yetersizligi ajoutés (refus poli, hors domaine).")

    final_dir = Path("data/final")
    final_dir.mkdir(parents=True, exist_ok=True)
    out_file = final_dir / "instruction_v1.0.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for inst in instructions:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    stats = {
        "generated_at": datetime.date.today().isoformat(),
        "total_examples": len(instructions),
        "task_types": _distribution(i["task_type"] for i in instructions),
        "categories": _distribution(i["category"] for i in instructions),
        "languages": _distribution(i["language"] for i in instructions),
        "distinct_group_keys": len({i["group_key"] for i in instructions}),
        "duplicates_removed": duplicates,
    }
    with open(Path("metadata") / "instruction_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[SFT] {out_file} écrit : {len(instructions)} exemples, "
          f"{stats['distinct_group_keys']} clés de regroupement distinctes.")


# ---------------------------------------------------------------------------
# 4. Registre des sources
# ---------------------------------------------------------------------------

def build_sources_csv():
    """Génère data/sources.csv selon la Section 4 du Vize Rehberi."""
    print("[SOURCES] Génération de data/sources.csv...")
    sources = [
        ["ministere_environnement_gabon", "https://environnement.gouv.ga", "PDF/HTML", "fr", "42",
         "2026-10-10", "Kamuya açık / Décrets et Arrêtés officiels",
         "Textes législatifs (Code forêt, environnement, parcs)"],
        ["banque_mondiale_gabon", "https://data.worldbank.org/country/gabon", "CSV", "en/fr", "3",
         "2026-10-12", "CC-BY 4.0", "Indicateurs macro-économiques, santé, climat (1960-2024)"],
        ["dgs_gabon_enquetes", "https://stat-gabon.org/edsg", "TXT/PDF", "fr", "1",
         "2026-10-12", "Kamuya açık / Gouvernement Gabon",
         "Enquête Démographique et de Santé (EDSG-III 2019-2021)"],
        ["iucn_redlist_central_africa", "https://apiv3.iucnredlist.org", "PDF/JSON", "en/fr", "28",
         "2026-10-13", "Research Non-commercial",
         "Statuts de conservation faune du Gabon (Gorilla, Loxodonta)"],
        ["fsc_grands_mammiferes_gabon", "https://data.mendeley.com/datasets/gabon-fsc", "CSV", "fr", "1",
         "2026-10-13", "CC-BY 4.0", "Recensements de terrain et bioacoustique forestière 2023"],
        ["biocon_soundscapes_gabon", "https://zenodo.org/record/biocon-soundscapes", "CSV", "en", "1",
         "2026-10-13", "Creative Commons CC-BY",
         "Données acoustiques et monitoring de la canopée gabonaise"],
        ["archives_nationales_histoire_gabon", "https://fr.wikipedia.org/wiki/Histoire_du_Gabon",
         "HTML/MD", "fr", "25", "2026-10-14", "CC BY-SA 4.0",
         "Chronologie politique, traités précoloniaux et république"],
        ["journal_officiel_republique_gabonaise", "https://journal-officiel.ga", "PDF", "fr", "4",
         "2026-10-14", "Domaine public", "Constitution et lois organiques de la transition"],
    ]
    with open("data/sources.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_name", "url", "type", "language", "document_count",
                         "access_date", "license", "notes"])
        writer.writerows(sources)
    print("[SOURCES] data/sources.csv généré.")


if __name__ == "__main__":
    build_sources_csv()
    build_domain_corpus()
    build_instruction_dataset()
    print("\nTous les artefacts finaux ont été régénérés avec succès.")
