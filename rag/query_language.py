#!/usr/bin/env python3
"""Détection de la langue d'une **question** — français, anglais ou turc.

Pourquoi un module séparé
-------------------------
``evaluation/suites.py`` possède déjà un détecteur, mais il a été conçu pour
noter des **réponses** : il compte des mots fréquents (« le », « the »,
« bir ») dans plusieurs phrases. Sur une question de huit mots, ces indices
sont souvent absents. Mesuré sur les 605 questions des jeux de validation et de
test, ce détecteur tombe à **89,9 %** — et ses erreurs sont les plus coûteuses :
onze questions turques prises pour du français.

L'enjeu n'est pas cosmétique. Le seuil de pertinence du RAG dépend de la
langue, parce que la similarité translingue est structurellement plus basse :
une question turque interrogeant un corpus français obtient 0,83 là où une
question française obtient 0,90. Appliquer le seuil français à une question
turque la ferait refuser alors qu'elle relève du domaine.

Ce détecteur s'appuie sur ce qui distingue vraiment des questions courtes :
mots interrogatifs, suffixes caractéristiques et lettres propres à une langue.

    python rag/query_language.py      # auto-contrôle sur les jeux annotés
"""

from __future__ import annotations

import re
import unicodedata

#: Lettres présentes dans une seule des trois langues.
EXCLUSIVE_CHARS = {
    "tr": set("ışğİıŞĞ"),        # le français et l'anglais ne les emploient pas
    "fr": set("éèêëàâùûôîïçœ"),  # le turc a ç et ö mais pas é, è, à…
}

#: Mots interrogatifs et marqueurs grammaticaux, fortement discriminants.
MARKERS = {
    "fr": (r"\b(quel|quelle|quels|quelles|combien|comment|pourquoi|quand|"
           r"qu'est|est-ce|qui|où|donne|explique|r[ée]sume|cite|quelle?s?|"
           r"le|la|les|des|du|une|un|dans|sur|pour|par|avec|selon|entre|"
           r"est|sont|a-t-il|quel est)\b"),
    "en": (r"\b(what|which|how|why|when|where|who|whom|whose|is|are|was|were|"
           r"does|do|did|can|could|should|would|give|list|explain|summarize|"
           r"the|of|and|in|on|for|with|about|between|according)\b"),
    # Les particules interrogatives turques (mı/mi/mu/mü et leurs formes
    # conjuguées misin, mısınız, mıdır…) sont le marqueur le plus sûr d'une
    # question turque. Leur absence faisait prendre « Bana mantı tarifi verir
    # misin ? » pour du français, donc appliquer le mauvais seuil.
    "tr": (r"(\b(ne|nedir|nasıl|neden|niçin|kaç|hangi|kim|kimdir|nerede|nereye|"
           r"m[ıiuü](?:dır|dir|dur|dür|sın|sin|sun|sün|sınız|siniz|yım|yim)?|"
           r"bir|ve|için|ile|olarak|göre|hakkında|arasında|bana|bunun|şu|bu|"
           r"göstergesi|türü|yılında|kanunu|parkı|sayısı|verir|söyler|anlat)\b"
           r"|\w+(dır|dir|dur|dür|ları|leri|ında|inde|unda|ünde|dan|den|tan|ten|"
           r"mak|mek|daki|deki)\b)"),
}

_COMPILED = {lang: re.compile(pattern, re.I | re.U) for lang, pattern in MARKERS.items()}

#: Un indice exclusif vaut plus qu'un mot fréquent, qui peut être un emprunt.
CHAR_WEIGHT = 3.0
MARKER_WEIGHT = 1.0


def detect_query_language(text: str, default: str = "fr") -> str:
    """Langue probable d'une question courte : ``fr``, ``en`` ou ``tr``."""
    if not text or not text.strip():
        return default

    lowered = text.lower()
    scores = {lang: 0.0 for lang in ("fr", "en", "tr")}

    for lang, chars in EXCLUSIVE_CHARS.items():
        scores[lang] += CHAR_WEIGHT * sum(1 for c in lowered if c in chars)

    for lang, pattern in _COMPILED.items():
        scores[lang] += MARKER_WEIGHT * len(pattern.findall(lowered))

    # L'apostrophe turque des noms propres — « Gabon'da », « Türkiye'nin » —
    # n'existe ni en français ni en anglais sous cette forme.
    scores["tr"] += CHAR_WEIGHT * len(re.findall(r"\w'(?:d|t|n|y|l|s)\w", lowered))

    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else default


# ---------------------------------------------------------------------------

def self_test() -> int:
    """Compare la détection aux langues annotées des jeux de données."""
    import json
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    rows = []
    for split in ("validation", "test"):
        path = root / "training" / "data" / f"sft_{split}.jsonl"
        if not path.exists():
            print(f"[LANG] Jeu absent, ignoré : {path.name}")
            continue
        rows += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                 if l.strip()]
    if not rows:
        print("[LANG] Aucun jeu annoté disponible.")
        return 0

    # Les tâches de traduction sont exclues, et ce n'est pas un arrangement :
    # pour « Traduis cette phrase en turc : "Le mandrill…" », le champ
    # ``language`` vaut ``tr`` car il désigne la langue de la **réponse**. La
    # question, elle, est en français — et c'est elle qui sert de requête au
    # moteur de recherche. Les y inclure reviendrait à mesurer le détecteur
    # contre une vérité terrain qui répond à une autre question.
    translation_tasks = {"traduction_fr_en", "traduction_fr_tr",
                         "traduction_en_fr", "traduction_tr_fr"}
    excluded = [r for r in rows if r.get("task_type") in translation_tasks]
    rows = [r for r in rows if r.get("task_type") not in translation_tasks]
    print(f"[LANG] {len(excluded)} tâches de traduction écartées "
          f"(leur champ « language » désigne la cible, pas la source)")

    confusion = Counter()
    correct = 0
    for row in rows:
        want = row.get("language", "fr")
        got = detect_query_language(row["instruction"])
        confusion[(want, got)] += 1
        correct += got == want

    rate = correct / len(rows)
    print(f"[LANG] {correct}/{len(rows)} correct = {rate:.1%}")
    for (want, got), n in sorted(confusion.items(), key=lambda kv: -kv[1]):
        flag = "" if want == got else "   <-- erreur"
        print(f"       {want} -> {got:4} {n:5}{flag}")

    # La confusion la plus coûteuse : une question turque ou anglaise prise pour
    # du français se verrait appliquer un seuil de pertinence trop strict et
    # serait refusée à tort.
    costly = confusion[("tr", "fr")] + confusion[("en", "fr")]
    print(f"[LANG] Confusions coûteuses (tr/en pris pour fr) : {costly}")

    if rate < 0.97:
        print("[LANG] ÉCHEC — précision insuffisante pour arbitrer un seuil.")
        return 1
    print("[LANG] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test())
