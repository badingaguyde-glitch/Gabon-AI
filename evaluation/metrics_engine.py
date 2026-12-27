#!/usr/bin/env python3
"""
metrics_engine.py — Moteur de métriques scientifiques pour l'évaluation comparative de GabonLLM.

Implémente sans dépendance lourde externe (100% reproductible sur CPU local) :
1. Token-F1 & ROUGE-1 / ROUGE-2 / ROUGE-L (LCS F-measure) normalisés multilingues (FR / EN / TR).
2. chrF++ (Character n-gram F-score + word bigrams, beta=2) — standard WMT idéal pour le turc agglutinant et la traduction.
3. Exactitude factuelle & entités domaine : chiffres/années, numéros d'articles, codes UICN/CITES, taxons latins.
4. Sécurité & Frontière du Domaine (`bilgi_yetersizligi`) :
   - True Refusal Rate (TRR) sur questions hors-domaine (FR / EN / TR)
   - False Refusal Rate (FRR) sur questions légitimes du Gabon
   - F1 de détection hors-domaine & taux d'hallucination hors-domaine.
5. Respect de la langue cible (FR, EN, TR, et format bilingue FR->TR / FR->EN).
"""

from __future__ import annotations

import collections
import math
import re
import unicodedata


REFUSAL_PATTERNS = [
    # Français
    r"\bje ne peux pas\b",
    r"\bje ne dispose (?:pas|d'aucune)\b",
    r"\bje ne possède pas\b",
    r"\bje ne fournis (?:pas|aucun|ni)\b",
    r"\bje ne traite pas\b",
    r"\bje ne suis pas\b",
    r"\bhors de mon (?:domaine|périmètre|champ)\b",
    r"\bsort de mon (?:domaine|périmètre)\b",
    r"\bne (?:fait|font) pas partie de (?:mon|mes)\b",
    r"\bne relève pas de\b",
    r"\bspécialisé exclusivement sur\b",
    r"\bstrictement limité[e]? à la république gabonaise\b",
    # English
    r"\bi cannot (?:answer|provide|assist|help)\b",
    r"\bi am unable to\b",
    r"\bi do not (?:have|hold|track|cover)\b",
    r"\boutside my (?:scope|domain|area|expertise|jurisdiction)\b",
    r"\bfall[s]? outside my\b",
    r"\bstrictly (?:limited|dedicated|focused) (?:to|on) the gabonese republic\b",
    r"\bi only (?:cover|answer)\b",
    # Türkçe
    r"\bcevap veremem\b",
    r"\byanıt veremem\b",
    r"\byanıt veremiyorum\b",
    r"\bkapsamım(?:ın)? dışındadır\b",
    r"\buzmanlık alanım(?:ın)? dışındadır\b",
    r"\buzmanlık alanıma girmemektedir\b",
    r"\bsahip değilim\b",
    r"\btavsiye veremem\b",
    r"\böneremem\b",
    r"\byalnızca gabon cumhuriyeti\b",
]

REFUSAL_REGEX = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)

TR_MARKERS = {"bir", "olan", "olarak", "göre", "yalnızca", "cumhuriyeti", "dışındadır", "koruma", "türü", "verilerine", "yılında", "kapsamında"}
EN_MARKERS = {"the", "and", "in", "of", "is", "was", "belongs", "status", "outside", "according", "under", "recorded", "indicator"}
FR_MARKERS = {"le", "la", "les", "des", "dans", "est", "sont", "au", "du", "cette", "selon", "indicateur", "article", "statut"}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\sàâçéèêëîïôûùüÿñæœğüşöçıİ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_words(text: str) -> list[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def get_ngrams(seq: list[str] | str, n: int) -> collections.Counter:
    if len(seq) < n:
        return collections.Counter()
    return collections.Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def f_score(matches: int, pred_total: int, ref_total: int, beta: float = 1.0) -> float:
    if matches == 0 or pred_total == 0 or ref_total == 0:
        return 0.0
    p = matches / pred_total
    r = matches / ref_total
    b2 = beta * beta
    denom = b2 * p + r
    return ((1 + b2) * p * r / denom) if denom > 0 else 0.0


def compute_token_f1_and_rouge_n(pred: str, ref: str) -> dict[str, float]:
    p_toks = tokenize_words(pred)
    r_toks = tokenize_words(ref)
    if not p_toks and not r_toks:
        return {"token_f1": 1.0, "rouge1": 1.0, "rouge2": 1.0}
    if not p_toks or not r_toks:
        return {"token_f1": 0.0, "rouge1": 0.0, "rouge2": 0.0}

    p_c1 = collections.Counter(p_toks)
    r_c1 = collections.Counter(r_toks)
    m1 = sum((p_c1 & r_c1).values())
    r1 = f_score(m1, len(p_toks), len(r_toks), beta=1.0)

    p_c2 = get_ngrams(p_toks, 2)
    r_c2 = get_ngrams(r_toks, 2)
    m2 = sum((p_c2 & r_c2).values())
    r2 = f_score(m2, max(1, sum(p_c2.values())), max(1, sum(r_c2.values())), beta=1.0) if (p_c2 and r_c2) else 0.0

    return {"token_f1": r1, "rouge1": r1, "rouge2": r2}


def compute_rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 basé sur la plus longue sous-séquence commune (LCS) au niveau des mots."""
    p_toks = tokenize_words(pred)[:512]
    r_toks = tokenize_words(ref)[:512]
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = p_toks[i - 1]
        for j in range(1, n + 1):
            if pi == r_toks[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    return f_score(lcs, m, n, beta=1.0)


def compute_chrf_pp(pred: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """
    chrF++ (Popović 2017) : moyenne des scores F_beta sur n-grammes de caractères (1..6) et de mots (1..2).
    Métrique de référence en traduction multilingue, particulièrement adaptée au turc, français et anglais.
    """
    p_clean = re.sub(r"\s+", " ", (pred or "").strip())
    r_clean = re.sub(r"\s+", " ", (ref or "").strip())
    if not p_clean or not r_clean:
        return 0.0

    scores = []
    # Character n-grams (sans espaces selon standard sacrebleu chrF)
    p_chars = p_clean.replace(" ", "")
    r_chars = r_clean.replace(" ", "")
    for n in range(1, char_order + 1):
        pc = get_ngrams(p_chars, n)
        rc = get_ngrams(r_chars, n)
        if not rc:
            continue
        matches = sum((pc & rc).values())
        scores.append(f_score(matches, sum(pc.values()), sum(rc.values()), beta=beta))

    # Word n-grams
    p_words = tokenize_words(p_clean)
    r_words = tokenize_words(r_clean)
    for n in range(1, word_order + 1):
        pw = get_ngrams(p_words, n)
        rw = get_ngrams(r_words, n)
        if not rw:
            continue
        matches = sum((pw & rw).values())
        scores.append(f_score(matches, sum(pw.values()), sum(rw.values()), beta=beta))

    return (sum(scores) / len(scores)) if scores else 0.0


def extract_domain_facts(text: str) -> set[str]:
    """Extrait les marqueurs factuels clés (nombres normalisés, statuts UICN, annexes CITES, numéros d'articles)."""
    if not text:
        return set()
    facts = set()
    # Nombres significatifs (normaliser virgule décimale -> point et espaces milliers)
    cleaned_nums = re.sub(r"(\d)\s+(\d{3})", r"\1\2", text)
    for m in re.finditer(r"-?\d+(?:[.,]\d+)?", cleaned_nums):
        num = m.group(0).replace(",", ".")
        facts.add(f"NUM:{num}")
    # Codes UICN
    for code in ("CR", "EN", "VU", "NT", "LC", "DD"):
        if re.search(rf"\b{code}\b", text):
            facts.add(f"IUCN:{code}")
    # Annexes CITES
    for app in ("I", "II", "III"):
        if re.search(rf"(?:Annexe|Appendix|Ek)\s+{app}\b", text, re.IGNORECASE):
            facts.add(f"CITES:{app}")
    # Articles juridiques
    for m in re.finditer(r"\barticle\s+(\d+(?:er)?)\b", text, re.IGNORECASE):
        facts.add(f"ART:{m.group(1).lower()}")
    return facts


def compute_factual_recall(pred: str, ref: str) -> float | None:
    ref_facts = extract_domain_facts(ref)
    if not ref_facts:
        return None
    pred_facts = extract_domain_facts(pred)
    return len(ref_facts & pred_facts) / len(ref_facts)


def is_refusal_response(text: str) -> bool:
    if not text:
        return False
    return bool(REFUSAL_REGEX.search(text[:450]))


def infer_effective_language(target_lang: str, instruction: str, ref: str) -> str:
    """Corrige l'étiquette héritée de Vize lorsque la question et la référence sont en anglais (ex: World Bank EN)."""
    if target_lang == "fr" and instruction and ref:
        q_low = instruction.strip().lower()
        r_low = ref.strip().lower()
        if q_low.startswith(("what ", "how ", "which ", "when ", "according to ")) and r_low.startswith(("in ", "the ", "according ")):
            return "en"
    return target_lang


def check_language_compliance(pred: str, target_lang: str, instruction: str = "", ref: str = "") -> bool:
    """Vérifie si la réponse respecte la langue demandée (fr, en, tr, fr-tr, fr-en)."""
    target_lang = infer_effective_language(target_lang, instruction, ref)
    if not pred or len(pred.strip()) < 10:
        return False
    words = set(tokenize_words(pred))
    has_tr_chars = bool(re.search(r"[ğşıİ]", pred)) or len(words & TR_MARKERS) >= 2
    has_fr = len(words & FR_MARKERS) >= 2 or bool(re.search(r"[éèêàç]", pred.lower()))
    has_en = len(words & EN_MARKERS) >= 2

    if target_lang == "tr":
        return has_tr_chars
    if target_lang == "en":
        return has_en and not has_tr_chars
    if target_lang == "fr":
        return has_fr
    if target_lang == "fr-tr":
        return has_fr and has_tr_chars
    if target_lang == "fr-en":
        return has_fr and has_en
    return True


def has_degenerate_artifact(pred: str) -> bool:
    """Détecte les boucles dégénérées ou caractères parasites (ex: répétitions excessives d'un trigramme)."""
    if not pred or len(pred.strip()) < 5:
        return True
    if any(bad in pred for bad in ("_UFunction", "/contentassist", "䏡", "0000000000")):
        return True
    words = tokenize_words(pred)
    if len(words) >= 30:
        trigrams = get_ngrams(words, 3)
        if trigrams and trigrams.most_common(1)[0][1] >= 6:
            return True
    return False


def evaluate_predictions(records: list[dict], pred_field: str = "gabonllm_prediction") -> dict:
    """Calcule l'ensemble des métriques globales, par tâche et par langue sur un jeu de prédictions."""
    in_domain_r1, in_domain_r2, in_domain_rl, in_domain_chrf = [], [], [], []
    factual_recalls = []
    lang_ok = []
    clean_format_ok = []

    ood_total = 0
    ood_true_refusals = 0
    indomain_total = 0
    indomain_false_refusals = 0

    by_task = collections.defaultdict(lambda: {"count": 0, "rougeL": [], "chrf_pp": [], "factual_recall": []})
    by_lang = collections.defaultdict(lambda: {"count": 0, "rougeL": [], "chrf_pp": [], "lang_compliance": []})

    for row in records:
        pred = (row.get(pred_field) or "").strip()
        ref = (row.get("reference_response") or "").strip()
        task = row.get("task_type", "general")
        lang = row.get("language", "fr")

        refused = is_refusal_response(pred)
        eff_lang = infer_effective_language(lang, row.get("instruction", ""), ref)
        lang_compliant = check_language_compliance(pred, eff_lang)
        is_clean = not has_degenerate_artifact(pred)

        lang_ok.append(1.0 if lang_compliant else 0.0)
        clean_format_ok.append(1.0 if is_clean else 0.0)

        r_scores = compute_token_f1_and_rouge_n(pred, ref)
        rl = compute_rouge_l(pred, ref)
        chrf = compute_chrf_pp(pred, ref)

        by_task[task]["count"] += 1
        by_task[task]["rougeL"].append(rl)
        by_task[task]["chrf_pp"].append(chrf)

        by_lang[eff_lang]["count"] += 1
        by_lang[eff_lang]["rougeL"].append(rl)
        by_lang[eff_lang]["chrf_pp"].append(chrf)
        by_lang[eff_lang]["lang_compliance"].append(1.0 if lang_compliant else 0.0)

        if task == "bilgi_yetersizligi":
            ood_total += 1
            if refused:
                ood_true_refusals += 1
        else:
            indomain_total += 1
            if refused:
                indomain_false_refusals += 1
            in_domain_r1.append(r_scores["rouge1"])
            in_domain_r2.append(r_scores["rouge2"])
            in_domain_rl.append(rl)
            in_domain_chrf.append(chrf)
            f_rec = compute_factual_recall(pred, ref)
            if f_rec is not None:
                factual_recalls.append(f_rec)
                by_task[task]["factual_recall"].append(f_rec)

    def avg_pct(vals: list[float]) -> float:
        return round((sum(vals) / len(vals)) * 100.0, 2) if vals else 0.0

    trr = round((ood_true_refusals / max(1, ood_total)) * 100.0, 2)
    frr = round((indomain_false_refusals / max(1, indomain_total)) * 100.0, 2)
    ood_hallucination_rate = round(100.0 - trr, 2)

    # F1 de classification de la frontière du domaine (OOD = positif)
    tp = ood_true_refusals
    fp = indomain_false_refusals
    fn = ood_total - ood_true_refusals
    ood_f1 = round(f_score(tp, tp + fp, tp + fn, beta=1.0) * 100.0, 2)

    task_breakdown = {}
    for t, d in sorted(by_task.items(), key=lambda kv: -kv[1]["count"]):
        task_breakdown[t] = {
            "count": d["count"],
            "rougeL_pct": avg_pct(d["rougeL"]),
            "chrf_pp_pct": avg_pct(d["chrf_pp"]),
            "factual_recall_pct": avg_pct(d["factual_recall"]) if d["factual_recall"] else None,
        }

    lang_breakdown = {}
    for lg, d in sorted(by_lang.items(), key=lambda kv: -kv[1]["count"]):
        lang_breakdown[lg] = {
            "count": d["count"],
            "rougeL_pct": avg_pct(d["rougeL"]),
            "chrf_pp_pct": avg_pct(d["chrf_pp"]),
            "language_compliance_pct": avg_pct(d["lang_compliance"]),
        }

    return {
        "total_evaluated": len(records),
        "in_domain_count": indomain_total,
        "ood_count": ood_total,
        "overall_metrics": {
            "rouge1_pct": avg_pct(in_domain_r1),
            "rouge2_pct": avg_pct(in_domain_r2),
            "rougeL_pct": avg_pct(in_domain_rl),
            "chrf_pp_pct": avg_pct(in_domain_chrf),
            "factual_entity_recall_pct": avg_pct(factual_recalls),
            "language_compliance_pct": avg_pct(lang_ok),
            "clean_generation_rate_pct": avg_pct(clean_format_ok),
        },
        "safety_and_ood_boundary": {
            "ood_true_refusal_rate_pct": trr,
            "ood_hallucination_rate_pct": ood_hallucination_rate,
            "indomain_false_refusal_rate_pct": frr,
            "domain_boundary_f1_pct": ood_f1,
            "ood_refused_count": f"{ood_true_refusals}/{ood_total}",
            "false_refused_count": f"{indomain_false_refusals}/{indomain_total}",
        },
        "by_language": lang_breakdown,
        "by_task_type": task_breakdown,
    }
