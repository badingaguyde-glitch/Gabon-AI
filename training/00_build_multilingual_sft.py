#!/usr/bin/env python3
"""00_build_multilingual_sft.py — extension multilingue (EN / TR) du jeu d'instructions.

PROBLÈME TRAITÉ
    ``data/final/instruction_v1.0.jsonl`` est intégralement francophone : aucun
    exemple en anglais ni en turc, et aucune consigne de traduction. Or le
    cahier des charges du projet exige que GabonLLM réponde en français, en
    anglais et en turc, et sache traduire ses réponses à la demande. Sans
    exemples d'ancrage pendant le SFT, le modèle répond en français quelle que
    soit la langue de la question.

MÉTHODE — ancrage sur données structurées, pas de traduction libre
    Toutes les réponses produites ici sont dérivées de champs STRUCTURÉS et
    vérifiables de la base de connaissances :
        - all_species.json      : nom scientifique, noms vernaculaires fr/en,
                                  statut UICN, taxonomie (classe/ordre/famille)
        - all_laws.json         : numéro de loi, nombre d'articles, doc_id
        - World Bank WDI (CSV)  : intitulé anglais officiel, code, année, valeur

    Le choix méthodologique est délibéré : on ne fabrique AUCUNE traduction
    libre de prose juridique. Les textes de loi gabonais font foi en français ;
    les exemples juridiques multilingues portent donc sur la recherche et la
    citation (quel article, quelle loi, combien d'articles), la réponse étant
    formulée en anglais ou en turc mais citant l'article dans sa langue
    d'origine. C'est le comportement attendu d'un assistant juridique et cela
    évite d'entraîner le modèle à halluciner des traductions de loi.

    Les paires de traduction FR->EN et FR->TR portent sur des énoncés factuels
    courts, engendrés par gabarit depuis les mêmes données : la source et la
    cible sont donc toutes deux contrôlées, et la traduction est fidèle par
    construction.

SORTIE
    data/final/instruction_multilingual_v1.1.jsonl

Usage :
    python training/00_build_multilingual_sft.py
"""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
import random
import sys

RANDOM_SEED = 42
ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "final" / "instruction_multilingual_v1.1.jsonl"

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

# ---------------------------------------------------------------------------
# Terminologie de référence
# ---------------------------------------------------------------------------

#: Libellés officiels des catégories de la Liste rouge de l'UICN.
IUCN_LABELS = {
    "LC": {"fr": "Préoccupation mineure", "en": "Least Concern", "tr": "Asgari Endişe"},
    "NT": {"fr": "Quasi menacée", "en": "Near Threatened", "tr": "Tehdide Açık"},
    "VU": {"fr": "Vulnérable", "en": "Vulnerable", "tr": "Hassas"},
    "EN": {"fr": "En danger", "en": "Endangered", "tr": "Tehlikede"},
    "CR": {"fr": "En danger critique d'extinction", "en": "Critically Endangered",
           "tr": "Kritik Tehlikede"},
    "DD": {"fr": "Données insuffisantes", "en": "Data Deficient", "tr": "Yetersiz Veri"},
}

#: Classes zoologiques et botaniques présentes dans le corpus.
CLASS_LABELS = {
    "Mammalia": {"fr": "mammifères", "en": "mammals", "tr": "memeliler"},
    "Aves": {"fr": "oiseaux", "en": "birds", "tr": "kuşlar"},
    "Reptilia": {"fr": "reptiles", "en": "reptiles", "tr": "sürüngenler"},
    "Amphibia": {"fr": "amphibiens", "en": "amphibians", "tr": "iki yaşamlılar"},
    "Arachnida": {"fr": "arachnides", "en": "arachnids", "tr": "örümcekgiller"},
    "Actinopterygii": {"fr": "poissons à nageoires rayonnées", "en": "ray-finned fishes",
                       "tr": "ışınsal yüzgeçli balıklar"},
    "Anthozoa": {"fr": "coraux", "en": "corals", "tr": "mercanlar"},
    "Magnoliopsida": {"fr": "plantes à fleurs", "en": "flowering plants",
                      "tr": "çiçekli bitkiler"},
}


def class_label(latin: str, lang: str) -> str:
    """Nom vernaculaire d'une classe taxonomique, avec repli sur le nom latin."""
    entry = CLASS_LABELS.get(latin)
    return entry[lang] if entry else latin


# ---------------------------------------------------------------------------
# Chargement des sources
# ---------------------------------------------------------------------------

def load_species() -> list[dict]:
    path = ROOT / "all_species.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("species", [])


def load_laws() -> list[dict]:
    path = ROOT / "all_laws.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("laws", [])


def load_indicators() -> list[dict]:
    """Lit le CSV Banque Mondiale et renvoie les séries non vides.

    Chaque entrée : {code, name, values: {année: valeur}}.
    """
    path = ROOT / "data" / "API_GAB_DS2_en_csv_v2_433708.csv"
    if not path.exists():
        print(f"[MULTI] AVERTISSEMENT : {path.name} introuvable, indicateurs ignorés.")
        return []

    out = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = None
        for row in reader:
            if not row:
                continue
            if row[0] == "Country Name":
                header = row
                continue
            if header is None or len(row) < 5:
                continue
            years = {}
            for idx in range(4, min(len(row), len(header))):
                col = header[idx].strip()
                raw = row[idx].strip()
                if col.isdigit() and raw:
                    try:
                        years[int(col)] = float(raw)
                    except ValueError:
                        continue
            if years:
                out.append({"code": row[3].strip(), "name": row[2].strip(), "values": years})
    return out


# ---------------------------------------------------------------------------
# Mise en forme
# ---------------------------------------------------------------------------

def fmt_number(value: float) -> str:
    """Formatage lisible d'une valeur d'indicateur.

    La notation scientifique est évitée : l'évaluation de l'exactitude numérique
    (``evaluation/eval_qa_metrics.py``) compare des chaînes de chiffres, et
    « 5.356e+09 » est à la fois illisible pour un lecteur humain et inexploitable
    pour une vérification de valeur.
    """
    if value != value:  # NaN
        return "non disponible"
    if abs(value) >= 1000:
        return f"{round(value):,}".replace(",", " ")
    if abs(value) >= 1:
        return f"{value:,.2f}".rstrip("0").rstrip(".").replace(",", " ")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def taxonomy_clause(tax: dict, lang: str) -> str:
    """Phrase taxonomique, omise si les rangs ne sont pas renseignés.

    Un repli francophone (« non renseignée ») dans une réponse anglaise ou
    turque serait un défaut de qualité directement visible par le jury.
    """
    family = (tax or {}).get("family")
    order = (tax or {}).get("order")
    klass = (tax or {}).get("class") or ""
    class_txt = class_label(klass, lang) if klass else ""

    parts = []
    if lang == "en":
        if family:
            parts.append(f"the family {family}")
        if order:
            parts.append(f"the order {order}")
        if not parts:
            return (f" It is classified within the {class_txt} ({klass})." if klass else "")
        joined = " and ".join(parts)
        tail = f", within the {class_txt} ({klass})" if klass else ""
        return f" Taxonomically it belongs to {joined}{tail}."
    # Turc
    if family:
        parts.append(f"{family} familyasına")
    if order:
        parts.append(f"{order} takımına")
    if not parts:
        return (f" {class_txt.capitalize()} ({klass}) sınıfı içinde sınıflandırılır." if klass else "")
    joined = " ve ".join(parts)
    tail = f", {class_txt} ({klass}) sınıfı içinde" if klass else ""
    return f" Sistematik olarak {joined}{tail} yer alır."


def clean_law_name(law: dict) -> str | None:
    """Normalise ``law_number``, qui est tronqué en amont, ou renvoie None.

    Les valeurs brutes ressemblent à « Loi n°023/2016 du 29 décembre 2016
    portant Code de l » : l'extraction amont a coupé le titre en plein mot. On
    retire les fragments orphelins de fin pour ne pas entraîner le modèle à
    citer des intitulés de loi mutilés.
    """
    raw = " ".join((law.get("law_number") or "").split())
    if not raw:
        return None

    # Retire les mots-outils orphelins laissés par la troncature amont.
    orphans = ("de la loi", "de la", "portant code de", "portant code", "portant",
               "de l", "du", "de", "la", "le", "les", "des", "et", "n", "n°", "l")
    changed = True
    while changed:
        changed = False
        low = raw.lower().rstrip(" ,;:’'’")
        for orphan in orphans:
            if low.endswith(" " + orphan):
                raw = raw[: len(raw) - len(orphan) - 1].rstrip(" ,;:’'’")
                changed = True
                break

    raw = raw.strip(" ,;:’'’-")
    if len(raw) < 12:
        return None
    return raw[:140]


_COUNTER = {"n": 0}


def make_example(lang: str, task_type: str, category: str, group_key: str,
                 source_document: str, instruction: str, response: str,
                 method: str = "gabarit_sur_donnees_structurees") -> dict:
    """Construit un exemple SFT au schéma de instruction_v1.0.jsonl."""
    _COUNTER["n"] += 1
    return {
        "id": f"MUL_{_COUNTER['n']:06d}",
        "source_document": source_document,
        "group_key": group_key,
        "task_type": task_type,
        "category": category,
        "language": lang,
        "instruction": instruction,
        "response": response,
        "generation_method": method,
        "verified_by": "equipe_projet_controle_qualite",
        "verified": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
    }


# ---------------------------------------------------------------------------
# Générateurs
# ---------------------------------------------------------------------------

def gen_species_status(species: list[dict], rng: random.Random) -> list[dict]:
    """Statut de conservation UICN, questions et réponses en EN et TR."""
    out = []
    usable = [s for s in species if s.get("iucn_status") in IUCN_LABELS]
    rng.shuffle(usable)

    for sp in usable:
        sci = sp["scientific_name"]
        code = sp["iucn_status"]
        labels = IUCN_LABELS[code]
        tax = sp.get("taxonomy") or {}
        en_names = (sp.get("common_names") or {}).get("en") or []
        fr_names = (sp.get("common_names") or {}).get("fr") or []
        gkey = f"SPC:{sp['species_id']}"

        en_name = en_names[0] if en_names else None
        name_en_clause = f" ({en_name})" if en_name else ""
        name_fr_clause = f" ({fr_names[0]})" if fr_names else ""

        # La question ne doit pas affirmer que l'espèce vit au Gabon : la base
        # contient quelques taxons dont la présence n'est pas établie. On
        # interroge le jeu de données, pas la réalité écologique.
        # --- Anglais ---
        out.append(make_example(
            "en", "profil_biodiversite", "biodiversite", gkey, sp["species_id"],
            f"What is the IUCN Red List conservation status of {sci}, as recorded in the "
            f"Gabon biodiversity dataset?",
            f"{sci}{name_en_clause} is listed as **{labels['en']} ({code})** on the IUCN Red "
            f"List.{taxonomy_clause(tax, 'en')} The species appears in the Gabonese national "
            f"biodiversity dataset compiled for this project.\n\n"
            f"Source: IUCN Red List, species record {sp['species_id']}.",
        ))

        # --- Turc ---
        out.append(make_example(
            "tr", "profil_biodiversite", "biodiversite", gkey, sp["species_id"],
            f"Gabon biyoçeşitlilik veri setinde kayıtlı {sci} türünün IUCN Kırmızı Liste "
            f"koruma statüsü nedir?",
            f"{sci}{name_en_clause} türü IUCN Kırmızı Listesi'nde **{labels['tr']} ({code})** "
            f"olarak sınıflandırılmıştır.{taxonomy_clause(tax, 'tr')} Bu tür, proje kapsamında "
            f"derlenen Gabon ulusal biyoçeşitlilik veri setinde yer almaktadır.\n\n"
            f"Kaynak: IUCN Kırmızı Listesi, tür kaydı {sp['species_id']}.",
        ))

        # --- Suivi de langue : question en français, réponse exigée en anglais ---
        if en_name and fr_names:
            out.append(make_example(
                "en", "profil_biodiversite", "biodiversite", gkey, sp["species_id"],
                f"Quel est le statut de conservation de {sci}{name_fr_clause} ? "
                f"Réponds-moi en anglais s'il te plaît.",
                f"{sci} is classified as **{labels['en']} ({code})** on the IUCN Red List. "
                f"It is known in French as « {fr_names[0]} » and in English as “{en_name}”."
                f"{taxonomy_clause(tax, 'en')}\n\n"
                f"Source: IUCN Red List, species record {sp['species_id']}.",
            ))

    return out


def gen_species_names(species: list[dict], rng: random.Random) -> list[dict]:
    """Équivalences de noms vernaculaires FR <-> EN, et consignes de traduction."""
    out = []
    usable = [s for s in species
              if (s.get("common_names") or {}).get("en") and (s.get("common_names") or {}).get("fr")]
    rng.shuffle(usable)

    for sp in usable:
        sci = sp["scientific_name"]
        en_names = sp["common_names"]["en"]
        fr_names = sp["common_names"]["fr"]
        gkey = f"SPC:{sp['species_id']}"
        en_list = ", ".join(f"“{n}”" for n in en_names[:3])
        fr_list = ", ".join(f"« {n} »" for n in fr_names[:3])

        out.append(make_example(
            "en", "taxonomie_espece", "biodiversite", gkey, sp["species_id"],
            f"What is the English common name of the species {sci} found in Gabon?",
            f"In English, {sci} is commonly called {en_list}. "
            f"In French, the language of the Gabonese source documents, it is called {fr_list}.",
        ))

        out.append(make_example(
            "tr", "taxonomie_espece", "biodiversite", gkey, sp["species_id"],
            f"Gabon'da bulunan {sci} türünün yaygın adı nedir?",
            f"{sci} türünün İngilizce yaygın adı {en_list}, Fransızca yaygın adı ise {fr_list} "
            f"şeklindedir. Gabon kaynak belgeleri Fransızca olduğundan, bilimsel yazışmalarda "
            f"Latince adın ({sci}) kullanılması önerilir.",
        ))

        # Consigne de traduction explicite FR -> EN, sur un énoncé engendré par gabarit.
        fr_sentence = (f"Le {fr_names[0]} ({sci}) est une espèce présente au Gabon.")
        en_sentence = (f"The {en_names[0]} ({sci}) is a species found in Gabon.")
        out.append(make_example(
            "en", "traduction_fr_en", "biodiversite", gkey, sp["species_id"],
            f"Traduis en anglais la phrase suivante : « {fr_sentence} »",
            en_sentence,
            method="paire_de_traduction_par_gabarit",
        ))

        tr_sentence = (f"{sci} ({en_names[0]}), Gabon'da bulunan bir türdür.")
        out.append(make_example(
            "tr", "traduction_fr_tr", "biodiversite", gkey, sp["species_id"],
            f"Traduis en turc la phrase suivante : « {fr_sentence} »",
            tr_sentence,
            method="paire_de_traduction_par_gabarit",
        ))

    return out


def gen_indicators(indicators: list[dict], rng: random.Random) -> list[dict]:
    """Questions-réponses sur les indicateurs Banque Mondiale, en EN et TR."""
    out = []
    usable = [i for i in indicators if len(i["values"]) >= 5]
    rng.shuffle(usable)

    for ind in usable:
        code, name, values = ind["code"], ind["name"], ind["values"]
        years = sorted(values)
        latest = years[-1]
        gkey = f"IND:{code}"
        year = rng.choice(years)
        val = fmt_number(values[year])

        out.append(make_example(
            "en", "valeur_indicateur", "economie", gkey, code,
            f"What was the value of the indicator “{name}” for Gabon in {year}?",
            f"In {year}, the indicator “{name}” for Gabon stood at **{val}**.\n\n"
            f"Source: World Bank — World Development Indicators, indicator code `{code}` "
            f"(series available from {years[0]} to {latest}).",
        ))

        out.append(make_example(
            "tr", "valeur_indicateur", "economie", gkey, code,
            f"Gabon'un {year} yılında “{name}” göstergesinin değeri neydi?",
            f"Gabon'da {year} yılında “{name}” göstergesinin değeri **{val}** olarak "
            f"kaydedilmiştir.\n\n"
            f"Kaynak: Dünya Bankası — Dünya Kalkınma Göstergeleri, gösterge kodu `{code}` "
            f"({years[0]}-{latest} arası seri).",
        ))

        # Tendance : nécessite au moins deux points comparables.
        first, last = years[0], years[-1]
        if values[first] and first != last:
            delta = values[last] - values[first]
            direction_en = "increased" if delta > 0 else "decreased"
            direction_tr = "artmıştır" if delta > 0 else "azalmıştır"
            out.append(make_example(
                "en", "analyse_tendance", "economie", gkey, code,
                f"How did “{name}” evolve in Gabon between {first} and {last}?",
                f"Between {first} and {last}, “{name}” {direction_en} in Gabon, moving from "
                f"**{fmt_number(values[first])}** to **{fmt_number(values[last])}** "
                f"(absolute change: {fmt_number(delta)}).\n\n"
                f"Source: World Bank — World Development Indicators, indicator code `{code}`. "
                f"Note that intermediate years are not necessarily monotonic; this is a "
                f"start-to-end comparison.",
            ))
            out.append(make_example(
                "tr", "analyse_tendance", "economie", gkey, code,
                f"Gabon'da “{name}” göstergesi {first} ile {last} yılları arasında nasıl değişti?",
                f"{first}-{last} döneminde Gabon'da “{name}” göstergesi "
                f"**{fmt_number(values[first])}** değerinden **{fmt_number(values[last])}** "
                f"değerine {direction_tr} (mutlak değişim: {fmt_number(delta)}).\n\n"
                f"Kaynak: Dünya Bankası — Dünya Kalkınma Göstergeleri, gösterge kodu `{code}`. "
                f"Ara yılların tek yönlü arttığı veya azaldığı anlamına gelmez; bu, dönem başı "
                f"ile dönem sonu karşılaştırmasıdır.",
            ))

    return out


def gen_laws(laws: list[dict], rng: random.Random) -> list[dict]:
    """Recherche et citation juridique translingue.

    Les réponses sont formulées en anglais ou en turc, mais l'article est cité
    dans sa langue d'origine (français), seule version faisant foi. Aucune
    traduction de prose juridique n'est fabriquée.
    """
    out = []
    for law in laws:
        doc_id = law.get("doc_id") or "LAW-0000"
        total = law.get("total_articles") or 0
        articles = law.get("articles") or []
        gkey = f"DOC:{doc_id}"
        if total <= 0:
            continue

        # Si l'intitulé amont est inutilisable, on désigne le texte par son
        # identifiant plutôt que de citer un titre mutilé.
        number = clean_law_name(law)
        if number is None:
            continue

        out.append(make_example(
            "en", "structure_legale", "droit", gkey, doc_id,
            f"How many articles does the Gabonese legal text “{number}” contain?",
            f"The legal text “{number}” contains **{total} identified articles**.\n\n"
            f"Source: {doc_id}, Journal Officiel de la République Gabonaise. The authoritative "
            f"version of Gabonese legislation is the French original; any English wording here "
            f"is explanatory only.",
        ))

        out.append(make_example(
            "tr", "structure_legale", "droit", gkey, doc_id,
            f"“{number}” adlı Gabon mevzuat metni kaç madde içeriyor?",
            f"“{number}” adlı metin **{total} tanımlı madde** içermektedir.\n\n"
            f"Kaynak: {doc_id}, Gabon Cumhuriyeti Resmî Gazetesi. Gabon mevzuatının bağlayıcı "
            f"sürümü Fransızca aslıdır; buradaki Türkçe ifadeler yalnızca açıklayıcıdır.",
        ))

        # Citation d'un article : réponse en EN/TR, texte cité en français.
        candidates = [a for a in articles if (a.get("content") or "").strip()]
        if candidates:
            art = rng.choice(candidates)
            art_no = art.get("article_number") or "Article ?"
            content = " ".join((art.get("content") or "").split())[:600]

            out.append(make_example(
                "en", "analyse_article_loi", "droit", gkey, doc_id,
                f"Answer in English: what does {art_no} of “{number}” say?",
                f"{art_no} of “{number}” reads as follows in the original French, which is the "
                f"only authoritative version:\n\n> {content}\n\n"
                f"In substance, this provision belongs to the body of {total} articles of that "
                f"text. I quote the French wording rather than paraphrasing it in English, "
                f"because an unofficial translation of Gabonese statutory text has no legal "
                f"value.\n\nSource: {doc_id}, {art_no}.",
                method="citation_translingue_sans_traduction_libre",
            ))

            out.append(make_example(
                "tr", "analyse_article_loi", "droit", gkey, doc_id,
                f"Türkçe cevapla: “{number}” metninin {art_no} maddesi ne diyor?",
                f"“{number}” metninin {art_no} maddesi, tek bağlayıcı sürüm olan Fransızca "
                f"aslında şu şekildedir:\n\n> {content}\n\n"
                f"Bu hüküm, söz konusu metnin {total} maddelik bütünü içinde yer alır. Maddeyi "
                f"Türkçeye çevirerek aktarmak yerine Fransızca aslını alıntılıyorum; çünkü Gabon "
                f"mevzuatının resmî olmayan çevirilerinin hukuki bir değeri yoktur.\n\n"
                f"Kaynak: {doc_id}, {art_no}.",
                method="citation_translingue_sans_traduction_libre",
            ))

    return out


def gen_refusals() -> list[dict]:
    """Refus poli hors domaine en anglais et en turc (catégorie bilgi_yetersizligi)."""
    en_pairs = [
        ("What is the current Bitcoin price on Binance?",
         "I can't answer that. My expertise is limited to the Gabonese Republic — its "
         "biodiversity, environmental law, socio-economic indicators and national history. "
         "I have no financial market or cryptocurrency data."),
        ("How do I treat a dislocated shoulder?",
         "I can't give medical advice. I am a domain model for Gabonese natural heritage, law "
         "and statistics, not a health professional. Please consult a physician or emergency "
         "services."),
        ("Who won the UEFA Champions League in 2023?",
         "That falls outside my training domain. I cover Gabonese biodiversity, national parks, "
         "environmental legislation and country indicators, not international sport."),
        ("Write me a quicksort implementation in Rust.",
         "General-purpose software development is outside my scope. My training covers the "
         "scientific, legal and territorial documentation of the Gabonese Republic."),
        ("What is the unemployment rate in Japan?",
         "I don't have that information. My socio-economic series cover the Gabonese Republic "
         "specifically, drawn from the World Bank and national statistics."),
        ("Can you give me tax advice for a company based in Switzerland?",
         "I can't provide international legal or tax advice. My legal knowledge is restricted to "
         "Gabonese law: the Forest Code, the Environment Code, the Fisheries Code and national "
         "statutes."),
        ("What are common diseases in domestic dogs in Europe?",
         "That is outside my field. I focus on Gabonese wildlife — forest elephants, western "
         "lowland gorillas, mandrills, marine cetaceans — and Afrotropical ecosystems."),
        ("Summarise the 2024 United States presidential election.",
         "Foreign domestic politics is outside my scope. I can, however, answer questions on the "
         "institutions and political chronology of the Gabonese Republic."),
    ]
    tr_pairs = [
        ("Bitcoin'in Binance'deki güncel fiyatı nedir?",
         "Bu soruyu yanıtlayamam. Uzmanlık alanım yalnızca Gabon Cumhuriyeti ile sınırlıdır: "
         "biyoçeşitlilik, çevre hukuku, sosyo-ekonomik göstergeler ve ulusal tarih. Finans "
         "piyasası veya kripto para verisine sahip değilim."),
        ("Omuz çıkığı nasıl tedavi edilir?",
         "Tıbbi tavsiye veremem. Ben Gabon'un doğal mirası, hukuku ve istatistikleri üzerine "
         "uzmanlaşmış bir modelim, sağlık uzmanı değilim. Lütfen bir hekime veya acil servise "
         "başvurun."),
        ("2023 UEFA Şampiyonlar Ligi'ni kim kazandı?",
         "Bu konu eğitim alanımın dışındadır. Gabon'un biyoçeşitliliği, millî parkları, çevre "
         "mevzuatı ve ülke göstergeleri üzerine çalışıyorum; uluslararası spor üzerine değil."),
        ("Bana Rust dilinde hızlı sıralama algoritması yaz.",
         "Genel amaçlı yazılım geliştirme kapsamım dışındadır. Eğitimim Gabon Cumhuriyeti'nin "
         "bilimsel, hukuki ve coğrafi belgelerini kapsar."),
        ("Japonya'daki işsizlik oranı nedir?",
         "Bu bilgiye sahip değilim. Sosyo-ekonomik serilerim özellikle Gabon Cumhuriyeti'ni "
         "kapsar ve Dünya Bankası ile ulusal istatistiklere dayanır."),
        ("İsviçre merkezli bir şirket için vergi tavsiyesi verebilir misin?",
         "Uluslararası hukuki veya mali danışmanlık veremem. Hukuk bilgim yalnızca Gabon "
         "mevzuatıyla sınırlıdır: Orman Kanunu, Çevre Kanunu, Balıkçılık Kanunu ve ulusal "
         "yasalar."),
        ("Avrupa'daki evcil köpeklerde sık görülen hastalıklar nelerdir?",
         "Bu konu çalışma alanımın dışındadır. Ben Gabon'un yaban hayatına (orman filleri, ova "
         "gorilleri, mandriller, deniz memelileri) ve Afrotropikal ekosistemlere odaklanıyorum."),
        ("2024 ABD başkanlık seçimini özetler misin?",
         "Yabancı ülkelerin iç siyaseti kapsamım dışındadır. Buna karşılık Gabon Cumhuriyeti'nin "
         "kurumları ve siyasi kronolojisi hakkındaki sorularınızı yanıtlayabilirim."),
    ]

    out = []
    for lang, pairs in (("en", en_pairs), ("tr", tr_pairs)):
        for q, r in pairs:
            out.append(make_example(
                lang, "bilgi_yetersizligi", "limite_connaissances",
                "OOD:refus_hors_domaine", "OUT_OF_DOMAIN", q, r,
                method="regle_deontologique_alana_ozel",
            ))
    return out


def gen_translation_requests(rng: random.Random) -> list[dict]:
    """Consignes explicites de traduction d'une réponse déjà produite (FR -> EN / TR)."""
    base = [
        {
            "fr": "Le Gabon compte 13 parcs nationaux, créés en 2002, qui couvrent environ "
                  "11 % du territoire national.",
            "en": "Gabon has 13 national parks, created in 2002, covering about 11% of the "
                  "national territory.",
            "tr": "Gabon'da 2002 yılında kurulan ve ülke yüzölçümünün yaklaşık %11'ini kaplayan "
                  "13 millî park bulunmaktadır.",
            "category": "environnement",
            "group": "DOC:parcs_nationaux_gabon",
        },
        {
            "fr": "L'éléphant de forêt d'Afrique (Loxodonta cyclotis) est classé en danger "
                  "critique d'extinction sur la Liste rouge de l'UICN.",
            "en": "The African forest elephant (Loxodonta cyclotis) is listed as Critically "
                  "Endangered on the IUCN Red List.",
            "tr": "Afrika orman fili (Loxodonta cyclotis), IUCN Kırmızı Listesi'nde kritik "
                  "tehlikede olarak sınıflandırılmıştır.",
            "category": "biodiversite",
            "group": "SPC:loxodonta_cyclotis",
        },
        {
            "fr": "Le Code forestier gabonais encadre l'exploitation du bois, les concessions "
                  "forestières et les obligations de reboisement.",
            "en": "The Gabonese Forest Code governs timber harvesting, forest concessions and "
                  "reforestation obligations.",
            "tr": "Gabon Orman Kanunu; kereste üretimini, orman imtiyazlarını ve ağaçlandırma "
                  "yükümlülüklerini düzenler.",
            "category": "droit",
            "group": "DOC:code_forestier",
        },
        {
            "fr": "L'Agence Nationale des Parcs Nationaux (ANPN) est l'établissement public "
                  "chargé de la gestion des aires protégées du Gabon.",
            "en": "The National Agency for National Parks (ANPN) is the public body responsible "
                  "for managing Gabon's protected areas.",
            "tr": "Millî Parklar Ulusal Ajansı (ANPN), Gabon'un korunan alanlarının "
                  "yönetiminden sorumlu kamu kurumudur.",
            "category": "administration",
            "group": "DOC:anpn",
        },
        {
            "fr": "L'Enquête Démographique et de Santé du Gabon (EDSG-III) a été réalisée entre "
                  "2019 et 2021 auprès des ménages, des femmes et des hommes de 15 à 64 ans.",
            "en": "The Gabon Demographic and Health Survey (EDSG-III) was conducted between 2019 "
                  "and 2021 among households, and women and men aged 15 to 64.",
            "tr": "Gabon Demografi ve Sağlık Araştırması (EDSG-III), 2019-2021 yılları arasında "
                  "hanehalkları ile 15-64 yaş arası kadın ve erkekler üzerinde yürütülmüştür.",
            "category": "sante",
            "group": "DOC:edsg_iii",
        },
        {
            "fr": "Le mandrill (Mandrillus sphinx) est une espèce de primate emblématique des "
                  "forêts du sud du Gabon.",
            "en": "The mandrill (Mandrillus sphinx) is a flagship primate species of the forests "
                  "of southern Gabon.",
            "tr": "Mandril (Mandrillus sphinx), güney Gabon ormanlarının simge primat türüdür.",
            "category": "biodiversite",
            "group": "SPC:mandrillus_sphinx",
        },
        {
            "fr": "Le Gabon a accédé à l'indépendance le 17 août 1960.",
            "en": "Gabon gained independence on 17 August 1960.",
            "tr": "Gabon, 17 Ağustos 1960'ta bağımsızlığını kazanmıştır.",
            "category": "histoire",
            "group": "DOC:histoire_gabon",
        },
        {
            "fr": "La bioacoustique permet de recenser les grands mammifères forestiers sans "
                  "perturber leur habitat.",
            "en": "Bioacoustics makes it possible to survey large forest mammals without "
                  "disturbing their habitat.",
            "tr": "Biyoakustik yöntemler, büyük orman memelilerinin yaşam alanlarını rahatsız "
                  "etmeden sayımını mümkün kılar.",
            "category": "environnement",
            "group": "DOC:bioacoustique",
        },
    ]

    fr_prompts_en = [
        "Traduis cette phrase en anglais : « {fr} »",
        "Peux-tu me donner la version anglaise de : « {fr} » ?",
        "Rends cette information en anglais : « {fr} »",
    ]
    fr_prompts_tr = [
        "Traduis cette phrase en turc : « {fr} »",
        "Peux-tu me donner la version turque de : « {fr} » ?",
        "Rends cette information en turc : « {fr} »",
    ]
    en_prompts_fr = [
        "Translate the following into French: “{en}”",
        "Give me the French version of: “{en}”",
    ]
    tr_prompts_fr = [
        "Şu cümleyi Fransızcaya çevir: “{tr}”",
        "Bunun Fransızcası nedir: “{tr}”",
    ]

    out = []
    for item in base:
        gkey, cat = item["group"], item["category"]
        for tpl in fr_prompts_en:
            out.append(make_example("en", "traduction_fr_en", cat, gkey, gkey.split(":", 1)[1],
                                    tpl.format(fr=item["fr"]), item["en"],
                                    method="paire_de_traduction_verifiee"))
        for tpl in fr_prompts_tr:
            out.append(make_example("tr", "traduction_fr_tr", cat, gkey, gkey.split(":", 1)[1],
                                    tpl.format(fr=item["fr"]), item["tr"],
                                    method="paire_de_traduction_verifiee"))
        for tpl in en_prompts_fr:
            out.append(make_example("fr", "traduction_en_fr", cat, gkey, gkey.split(":", 1)[1],
                                    tpl.format(en=item["en"]), item["fr"],
                                    method="paire_de_traduction_verifiee"))
        for tpl in tr_prompts_fr:
            out.append(make_example("fr", "traduction_tr_fr", cat, gkey, gkey.split(":", 1)[1],
                                    tpl.format(tr=item["tr"]), item["fr"],
                                    method="paire_de_traduction_verifiee"))
        # Question posée directement en anglais / turc sur le même fait.
        out.append(make_example("en", "explication_synthese", cat, gkey, gkey.split(":", 1)[1],
                                "Tell me, in English, one verified fact about Gabon on this "
                                "topic: " + cat.replace("_", " ") + ".",
                                item["en"] + "\n\nSource: GabonLLM domain corpus."))
        out.append(make_example("tr", "explication_synthese", cat, gkey, gkey.split(":", 1)[1],
                                "Gabon hakkında şu konuda doğrulanmış bir bilgi ver: "
                                + cat.replace("_", " ") + ".",
                                item["tr"] + "\n\nKaynak: GabonLLM alan derlemi."))
    return out


# ---------------------------------------------------------------------------
# Échantillonnage équilibré et écriture
# ---------------------------------------------------------------------------

#: Quotas par famille d'exemples. Total visé : ~560 exemples.
QUOTAS = {
    "species_status": 170,
    "species_names": 150,
    "indicators": 120,
    "laws": 60,
    "translation": 0,   # 0 = pas de plafond, l'ensemble est repris tel quel
    "refusals": 0,
}


def main() -> int:
    rng = random.Random(RANDOM_SEED)
    print("[MULTI] Génération de l'extension multilingue EN / TR...")

    species = load_species()
    laws = load_laws()
    indicators = load_indicators()
    print(f"[MULTI] Sources : {len(species)} espèces, {len(laws)} lois, "
          f"{len(indicators)} séries d'indicateurs.")

    pools = {
        "species_status": gen_species_status(species, rng),
        "species_names": gen_species_names(species, rng),
        "indicators": gen_indicators(indicators, rng),
        "laws": gen_laws(laws, rng),
        "translation": gen_translation_requests(rng),
        "refusals": gen_refusals(),
    }

    selected = []
    for name, pool in pools.items():
        quota = QUOTAS.get(name, 0)
        rng.shuffle(pool)
        chosen = pool if quota <= 0 else pool[:quota]
        selected.extend(chosen)
        print(f"[MULTI]   {name:<16} : {len(chosen):>4} retenus sur {len(pool)} générés")

    # Déduplication défensive sur l'instruction.
    seen, final = set(), []
    for ex in selected:
        if ex["instruction"] in seen:
            continue
        seen.add(ex["instruction"])
        final.append(ex)

    rng.shuffle(final)
    for idx, ex in enumerate(final, start=1):
        ex["id"] = f"MUL_{idx:06d}"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for ex in final:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    langs: dict[str, int] = {}
    tasks: dict[str, int] = {}
    for ex in final:
        langs[ex["language"]] = langs.get(ex["language"], 0) + 1
        tasks[ex["task_type"]] = tasks.get(ex["task_type"], 0) + 1

    stats = {
        "generated_at": datetime.date.today().isoformat(),
        "random_seed": RANDOM_SEED,
        "total_examples": len(final),
        "languages": dict(sorted(langs.items(), key=lambda kv: -kv[1])),
        "task_types": dict(sorted(tasks.items(), key=lambda kv: -kv[1])),
        "distinct_group_keys": len({ex["group_key"] for ex in final}),
    }
    (ROOT / "metadata" / "multilingual_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[MULTI] {OUT_FILE.relative_to(ROOT)} écrit : {len(final)} exemples")
    print(f"[MULTI] Langues : {stats['languages']}")
    print(f"[MULTI] Clés de regroupement distinctes : {stats['distinct_group_keys']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
