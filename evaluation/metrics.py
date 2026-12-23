#!/usr/bin/env python3
"""metrics.py — implémentations autonomes des métriques d'évaluation.

Pourquoi réimplémenter ROUGE-L, BLEU et chrF++ plutôt que d'importer `evaluate`,
`sacrebleu` et `rouge-score` ? Parce que ces trois paquets tirent chacun des
dépendances lourdes (et parfois conflictuelles sur Colab), alors que les
métriques elles-mêmes tiennent en quelques dizaines de lignes et sont
parfaitement spécifiées. Les implémentations ci-dessous sont vérifiées contre
les valeurs de référence dans ``self_test()``.

BERTScore reste optionnel : il exige un modèle de langue, donc un téléchargement
et idéalement un GPU. Il est importé paresseusement et son absence n'interrompt
jamais une évaluation.

Métriques fournies
    exact_match            — égalité stricte après normalisation
    numeric_accuracy       — les nombres attendus figurent-ils dans la réponse
    entity_accuracy        — les entités clés (articles, codes, statuts) y figurent-elles
    rouge_l                — plus longue sous-séquence commune (F-mesure)
    bleu                   — BLEU-4 avec lissage et pénalité de concision
    chrf                   — chrF++ (n-grammes de caractères + de mots)
    bert_score             — optionnel, via le paquet ``bert-score``
"""

from __future__ import annotations

from collections import Counter
import math
import re
import sys
import unicodedata

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s%°.,-]", flags=re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str, *, strip_accents: bool = False) -> str:
    """Minuscules, ponctuation décorative retirée, espaces compactés.

    Les caractères ``% ° . , -`` sont conservés *à l'intérieur* des mots : ce
    sont des porteurs de sens dans un corpus d'indicateurs statistiques
    (``21,22``) et de codes (``SL.UEM.TOTL.ZS``). En revanche ils sont retirés
    aux extrémités de chaque mot, sans quoi « le chat. » et « le chat » seraient
    comptés comme différents par ``exact_match``.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    if strip_accents:
        text = "".join(c for c in unicodedata.normalize("NFD", text)
                       if unicodedata.category(c) != "Mn")
    text = _PUNCT.sub(" ", text)
    tokens = (t.strip(".,;:-") for t in _WS.split(text))
    return " ".join(t for t in tokens if t)


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


# ---------------------------------------------------------------------------
# Exactitude factuelle
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d[\d\s  ]*(?:[.,]\d+)?")


def extract_numbers(text: str) -> list[float]:
    """Extrait les valeurs numériques, en tolérant les séparateurs de milliers."""
    out = []
    for raw in _NUMBER.findall(text or ""):
        cleaned = raw.replace(" ", "").replace(" ", "").replace(" ", "")
        cleaned = cleaned.replace(",", ".")
        # Un nombre peut contenir plusieurs points après nettoyage (1.234.567) :
        # on ne garde alors que le dernier comme séparateur décimal.
        if cleaned.count(".") > 1:
            head, _, tail = cleaned.rpartition(".")
            cleaned = head.replace(".", "") + "." + tail
        try:
            out.append(float(cleaned))
        except ValueError:
            continue
    return out


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize(prediction) == normalize(reference) else 0.0


def numeric_accuracy(prediction: str, reference: str, *, rel_tol: float = 0.01) -> float | None:
    """Part des nombres de la référence retrouvés dans la prédiction.

    Renvoie ``None`` si la référence ne contient aucun nombre : la question
    n'est alors pas de nature numérique et la moyenner avec les autres
    fausserait le score. Tolérance relative de 1 % pour absorber les arrondis
    d'affichage (``21.22`` vs ``21,2``).
    """
    ref_numbers = extract_numbers(reference)
    if not ref_numbers:
        return None
    pred_numbers = extract_numbers(prediction)
    if not pred_numbers:
        return 0.0

    found = 0
    for expected in ref_numbers:
        tol = max(abs(expected) * rel_tol, 1e-9)
        if any(abs(expected - got) <= tol for got in pred_numbers):
            found += 1
    return found / len(ref_numbers)


#: Entités dont la restitution exacte est critique dans ce domaine.
_ENTITY_PATTERNS = {
    "article": re.compile(r"article\s+(\d+(?:\s*(?:bis|ter|e|er|ème))?)", re.I),
    "law_number": re.compile(r"n\s*[°o]\s*(\d+\s*/\s*\d+)", re.I),
    "indicator_code": re.compile(r"\b([A-Z]{2}\.[A-Z0-9.]{3,})\b"),
    "iucn_status": re.compile(r"\b(LC|NT|VU|EN|CR|DD|EX|EW|RE)\b"),
    "species_id": re.compile(r"\b(SPECIES-\d{6})\b"),
    "year": re.compile(r"\b((?:19|20)\d{2})\b"),
}


def extract_entities(text: str) -> dict[str, set[str]]:
    """Entités clés du domaine, normalisées pour la comparaison."""
    out: dict[str, set[str]] = {}
    for name, pattern in _ENTITY_PATTERNS.items():
        found = {_WS.sub("", m if isinstance(m, str) else m[0]).upper()
                 for m in pattern.findall(text or "")}
        if found:
            out[name] = found
    return out


def entity_accuracy(prediction: str, reference: str) -> float | None:
    """Rappel des entités clés de la référence dans la prédiction.

    ``None`` si la référence n'en contient aucune.
    """
    ref = extract_entities(reference)
    if not ref:
        return None
    pred = extract_entities(prediction)
    total = sum(len(v) for v in ref.values())
    found = sum(len(v & pred.get(name, set())) for name, v in ref.items())
    return found / total


# ---------------------------------------------------------------------------
# Métriques de recouvrement
# ---------------------------------------------------------------------------

def _lcs_length(a: list[str], b: list[str]) -> int:
    """Plus longue sous-séquence commune, en O(len(a) * len(b)) mémoire O(len(b))."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        cur = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, reference: str, *, beta: float = 1.2) -> float:
    """F-mesure ROUGE-L. ``beta`` = 1,2 est la valeur de la publication d'origine."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0
    lcs = _lcs_length(pred, ref)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    beta2 = beta * beta
    return ((1 + beta2) * precision * recall) / (recall + beta2 * precision)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(prediction: str, reference: str, *, max_n: int = 4) -> float:
    """BLEU-4 phrase à phrase, lissage additif (+1) sur les ordres supérieurs.

    Le lissage est nécessaire : sans lui, toute phrase ne partageant aucun
    4-gramme avec la référence obtient 0, ce qui rend la métrique inutilisable
    sur des réponses courtes.
    """
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0

    log_sum = 0.0
    for n in range(1, max_n + 1):
        pred_ng = _ngrams(pred, n)
        ref_ng = _ngrams(ref, n)
        overlap = sum(min(c, ref_ng[g]) for g, c in pred_ng.items())
        total = max(sum(pred_ng.values()), 1)
        if n == 1:
            if overlap == 0:
                return 0.0
            precision = overlap / total
        else:
            precision = (overlap + 1) / (total + 1)   # lissage
        log_sum += math.log(precision) / max_n

    # Pénalité de concision
    bp = 1.0 if len(pred) > len(ref) else math.exp(1 - len(ref) / max(len(pred), 1))
    return bp * math.exp(log_sum)


def chrf(prediction: str, reference: str, *, char_n: int = 6, word_n: int = 2,
         beta: float = 2.0) -> float:
    """chrF++ : F-mesure sur n-grammes de caractères plus n-grammes de mots.

    Particulièrement adaptée à l'évaluation vers le turc : langue agglutinante,
    où une métrique au mot pénalise des variantes morphologiques correctes.
    """
    pred_chars = normalize(prediction).replace(" ", "")
    ref_chars = normalize(reference).replace(" ", "")
    pred_words, ref_words = tokenize(prediction), tokenize(reference)
    if not ref_chars or not pred_chars:
        return 0.0

    precisions, recalls = [], []
    for n in range(1, char_n + 1):
        p = _ngrams(list(pred_chars), n)
        r = _ngrams(list(ref_chars), n)
        overlap = sum(min(c, r[g]) for g, c in p.items())
        if sum(p.values()):
            precisions.append(overlap / sum(p.values()))
        if sum(r.values()):
            recalls.append(overlap / sum(r.values()))
    for n in range(1, word_n + 1):
        p = _ngrams(pred_words, n)
        r = _ngrams(ref_words, n)
        overlap = sum(min(c, r[g]) for g, c in p.items())
        if sum(p.values()):
            precisions.append(overlap / sum(p.values()))
        if sum(r.values()):
            recalls.append(overlap / sum(r.values()))

    if not precisions or not recalls:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0
    beta2 = beta * beta
    return (1 + beta2) * avg_p * avg_r / (beta2 * avg_p + avg_r)


def bert_score(predictions: list[str], references: list[str],
               lang: str = "fr") -> dict | None:
    """BERTScore, si le paquet ``bert-score`` est installé. Sinon ``None``."""
    try:
        from bert_score import score as _score
    except ImportError:
        return None
    try:
        p, r, f = _score(predictions, references, lang=lang, verbose=False,
                         rescale_with_baseline=False)
        return {
            "precision": float(p.mean()),
            "recall": float(r.mean()),
            "f1": float(f.mean()),
        }
    except Exception as exc:   # modèle indisponible, réseau coupé, VRAM...
        print(f"  [metrics] BERTScore indisponible : {exc}")
        return None


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------

def mean_ignoring_none(values) -> float | None:
    """Moyenne qui ignore les ``None`` (questions non applicables à la métrique)."""
    kept = [v for v in values if v is not None]
    if not kept:
        return None
    return sum(kept) / len(kept)


# ---------------------------------------------------------------------------
# Auto-test
# ---------------------------------------------------------------------------

def self_test() -> int:
    ok = True

    def check(label, got, expected, tol=1e-6):
        nonlocal ok
        good = abs(got - expected) <= tol if expected is not None else got is None
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} {label:<52} {got!r} (attendu {expected!r})")

    # Identité parfaite
    check("rouge_l identique", rouge_l("le chat dort", "le chat dort"), 1.0)
    check("bleu identique", bleu("le chat dort ici", "le chat dort ici"), 1.0, tol=1e-6)
    check("chrf identique", chrf("le chat dort", "le chat dort"), 1.0, tol=1e-6)
    check("exact_match identique", exact_match("Le Chat.", "le chat"), 1.0)

    # Aucun recouvrement
    check("rouge_l disjoint", rouge_l("abc def", "xyz uvw"), 0.0)
    check("bleu disjoint", bleu("abc def", "xyz uvw"), 0.0)

    # LCS connue : prédiction "a b c", référence "a x b y c" -> LCS = 3
    p = 3 / 3
    r = 3 / 5
    b2 = 1.2 ** 2
    expected = (1 + b2) * p * r / (r + b2 * p)
    check("rouge_l LCS=3", rouge_l("a b c", "a x b y c"), expected)

    # Nombres
    check("numeric_accuracy exacte",
          numeric_accuracy("La valeur est 21.22 %", "21,22"), 1.0)
    check("numeric_accuracy tolérance 1 %",
          numeric_accuracy("environ 21,2", "21,22"), 1.0)
    check("numeric_accuracy hors tolérance",
          numeric_accuracy("environ 30", "21,22"), 0.0)
    check("numeric_accuracy non applicable",
          numeric_accuracy("du texte", "du texte sans chiffre"), None)
    check("numeric_accuracy partielle",
          numeric_accuracy("en 2020 la valeur etait 5", "en 2020 la valeur etait 7"), 0.5)

    # Entités
    check("entity_accuracy article+statut",
          entity_accuracy("Voir Article 42 ; statut VU.", "article 42, VU"), 1.0)
    check("entity_accuracy manquante",
          entity_accuracy("Aucune reference utile ici.", "article 42"), 0.0)
    check("entity_accuracy non applicable",
          entity_accuracy("texte", "texte sans entite"), None)

    codes = extract_entities("Le code est SL.UEM.TOTL.ZS").get("indicator_code", set())
    good = codes == {"SL.UEM.TOTL.ZS"}
    ok &= good
    print(f"  {'OK  ' if good else 'ÉCHEC'} {'extract_entities code indicateur':<52} {codes}")

    # Agrégation
    check("mean_ignoring_none", mean_ignoring_none([1.0, None, 0.0]), 0.5)
    check("mean_ignoring_none tout None", mean_ignoring_none([None, None]), None)

    # Bornes
    for fn in (rouge_l, bleu, chrf):
        val = fn("une phrase partiellement correcte", "une phrase correcte")
        good = 0.0 <= val <= 1.0
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} {fn.__name__ + ' dans [0,1]':<52} {val:.4f}")

    return 0 if ok else 1


if __name__ == "__main__":
    print("Auto-test des métriques :")
    sys.exit(self_test())
