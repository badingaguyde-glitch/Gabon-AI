#!/usr/bin/env python3
"""eval_translation.py — qualité translingue et respect de la langue demandée.

Trois choses sont mesurées, et elles ne se confondent pas :

    1. Qualité de traduction (BLEU, chrF++)
       Sur les exemples de type ``traduction_*`` du test set, dont la référence
       est une traduction vérifiée. chrF++ est reporté en priorité sur le turc :
       langue agglutinante, où BLEU au mot pénalise des flexions pourtant
       correctes.

    2. Respect de la langue demandée
       Le modèle répond-il effectivement dans la langue attendue ? Un modèle
       mono-lingue peut obtenir un BLEU non nul en recopiant des noms propres
       tout en répondant entièrement en français. Ce score est donc indispensable
       pour interpréter le premier.

    3. Préservation terminologique
       Les termes qui ne doivent JAMAIS être traduits — noms latins d'espèces,
       codes d'indicateurs, numéros d'articles, sigles (ANPN, UICN, EDSG) — sont
       -ils conservés à l'identique ? Une traduction fluide qui francise un nom
       binominal est inexploitable dans un contexte scientifique.

Exemple
    python evaluation/eval_translation.py --model ollama:gabonllm --label cpt_sft
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics   # noqa: E402
from inference import ModelClient   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST = ROOT / "training" / "data" / "sft_test.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

TRANSLATION_TASKS = {"traduction_fr_en", "traduction_fr_tr",
                     "traduction_en_fr", "traduction_tr_fr"}

#: Mots-outils très fréquents et peu ambigus, pour identifier la langue d'une réponse.
LANG_MARKERS = {
    "fr": [" le ", " la ", " les ", " des ", " une ", " est ", " dans ", " pour ",
           " qui ", " du ", " aux ", " sont ", " cette ", " avec "],
    "en": [" the ", " of ", " and ", " is ", " for ", " with ", " this ", " are ",
           " from ", " that ", " has ", " in the "],
    "tr": [" ve ", " bir ", " için ", " olarak ", " nedir", " bulunan", " türü",
           " göstergesi", " yılında", " olan ", " ile ", " dır", " dir", "dır.",
           "dir.", "tır.", "tir."],
}

#: Termes dont la forme doit être strictement préservée en traduction.
_PRESERVE = [
    re.compile(r"\b([A-Z][a-z]+ [a-z]{3,})\b"),          # nom binominal latin
    re.compile(r"\b([A-Z]{2}\.[A-Z0-9.]{3,})\b"),        # code d'indicateur
    re.compile(r"\b(ANPN|UICN|IUCN|EDSG(?:-[IV]+)?|FCFA|LULUCF|PPP)\b"),
    re.compile(r"\b(SPECIES-\d{6}|LAW-\d{4}|SRC-\d{6})\b"),
]


def detect_language(text: str) -> str:
    """Langue dominante d'une réponse, par comptage de mots-outils."""
    if not text or not text.strip():
        return "unknown"
    sample = f" {text.lower()} "
    scores = {lang: sum(sample.count(m) for m in markers)
              for lang, markers in LANG_MARKERS.items()}
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "unknown"


def expected_language(task_type: str, declared: str) -> str:
    """Langue attendue en sortie, déduite du type de tâche."""
    mapping = {
        "traduction_fr_en": "en",
        "traduction_fr_tr": "tr",
        "traduction_en_fr": "fr",
        "traduction_tr_fr": "fr",
    }
    return mapping.get(task_type, declared or "fr")


def preserved_terms(reference: str) -> set[str]:
    terms: set[str] = set()
    for pattern in _PRESERVE:
        terms.update(m if isinstance(m, str) else m[0] for m in pattern.findall(reference or ""))
    return terms


def terminology_preservation(prediction: str, reference: str) -> float | None:
    """Part des termes intraduisibles de la référence présents dans la prédiction."""
    terms = preserved_terms(reference)
    if not terms:
        return None
    pred = prediction or ""
    found = sum(1 for t in terms if t.lower() in pred.lower())
    return found / len(terms)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[TRAD] Fichier introuvable : {path}")
        sys.exit(1)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--include-multilingual-qa", action="store_true", default=True,
                        help="Inclure aussi les questions non-françaises hors traduction, "
                             "pour mesurer le respect de la langue (activé par défaut)")
    args = parser.parse_args()

    rows = read_jsonl(args.test_file)
    translation_rows = [r for r in rows if r.get("task_type") in TRANSLATION_TASKS]
    multilingual_rows = [
        r for r in rows
        if r.get("task_type") not in TRANSLATION_TASKS
        and r.get("language") in ("en", "tr")
    ] if args.include_multilingual_qa else []

    selected = translation_rows + multilingual_rows
    if not selected:
        print("[TRAD] Aucun exemple translingue dans le test set.")
        print("[TRAD] Lancez training/00_build_multilingual_sft.py puis "
              "training/01_prepare_training_data.py.")
        return 1

    print(f"[TRAD] Modèle : {args.model}")
    print(f"[TRAD] {len(translation_rows)} exemples de traduction "
          f"+ {len(multilingual_rows)} questions EN/TR")

    client = ModelClient.from_spec(args.model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = RESULTS_DIR / f"{args.label}_translation_predictions.jsonl"

    scored = []
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(selected, start=1):
            try:
                prediction = client.chat(ex["instruction"])
            except Exception as exc:
                print(f"[TRAD] Échec sur {ex['id']} : {exc}")
                prediction = ""

            reference = ex.get("response", "")
            want = expected_language(ex.get("task_type", ""), ex.get("language", "fr"))
            got = detect_language(prediction)

            entry = {
                "id": ex["id"],
                "task_type": ex.get("task_type", "inconnu"),
                "expected_language": want,
                "detected_language": got,
                "language_match": 1.0 if got == want else 0.0,
                "is_translation_task": ex.get("task_type") in TRANSLATION_TASKS,
                "bleu": metrics.bleu(prediction, reference),
                "chrf": metrics.chrf(prediction, reference),
                "rouge_l": metrics.rouge_l(prediction, reference),
                "terminology_preservation": terminology_preservation(prediction, reference),
                "instruction": ex["instruction"],
                "reference": reference,
                "prediction": prediction,
            }
            scored.append(entry)
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(selected):
                print(f"[TRAD]   {i}/{len(selected)} réponses générées")

    def agg(subset, keys=("bleu", "chrf", "rouge_l", "language_match",
                          "terminology_preservation")):
        if not subset:
            return None
        return {"n": len(subset),
                **{k: metrics.mean_ignoring_none([s[k] for s in subset]) for k in keys}}

    trad = [s for s in scored if s["is_translation_task"]]
    multi = [s for s in scored if not s["is_translation_task"]]

    by_direction: dict[str, dict] = {}
    for task in sorted(TRANSLATION_TASKS):
        subset = [s for s in trad if s["task_type"] == task]
        if subset:
            by_direction[task] = agg(subset)

    by_target: dict[str, dict] = {}
    for lang in ("fr", "en", "tr"):
        subset = [s for s in scored if s["expected_language"] == lang]
        if subset:
            by_target[lang] = agg(subset)

    payload = {
        "evaluation": "translation",
        "label": args.label,
        "model": args.model,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "translation_tasks": agg(trad),
        "multilingual_qa": agg(multi),
        "by_direction": by_direction,
        "by_target_language": by_target,
        "language_compliance_rate": metrics.mean_ignoring_none(
            [s["language_match"] for s in scored]),
    }

    out = RESULTS_DIR / f"{args.label}_translation.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[TRAD] --- Résultats ---")
    if payload["translation_tasks"]:
        t = payload["translation_tasks"]
        print(f"[TRAD]   Traduction      n={t['n']}  BLEU={t['bleu']:.4f}  "
              f"chrF++={t['chrf']:.4f}")
    if payload["multilingual_qa"]:
        m = payload["multilingual_qa"]
        print(f"[TRAD]   Q/R EN-TR       n={m['n']}  chrF++={m['chrf']:.4f}")
    print(f"[TRAD]   Respect de la langue demandée : "
          f"{payload['language_compliance_rate']:.1%}")
    print("\n[TRAD]   Par langue cible :")
    for lang, stats in by_target.items():
        term = stats["terminology_preservation"]
        print(f"[TRAD]     {lang:<4} n={stats['n']:<4} chrF++={stats['chrf']:.3f} "
              f"langue_ok={stats['language_match']:.1%} "
              f"termes={'n/a' if term is None else f'{term:.1%}'}")
    print(f"\n[TRAD] Prédictions : {pred_path}")
    print(f"[TRAD] Métriques   : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
