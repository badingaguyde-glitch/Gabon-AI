#!/usr/bin/env python3
"""eval_qa_metrics.py — exactitude factuelle des réponses sur le test set SFT.

Mesure ce que la perplexité ne voit pas : le modèle donne-t-il la *bonne*
réponse ? Quatre familles de scores sont calculées sur ``sft_test.jsonl`` :

    exact_match       égalité stricte après normalisation — exigeant, pertinent
                      surtout pour les réponses courtes et factuelles
    numeric_accuracy  les valeurs numériques attendues figurent-elles dans la
                      réponse (tolérance 1 %) — c'est LE score qui compte pour
                      les 1 793 questions d'indicateurs Banque Mondiale
    entity_accuracy   restitution des entités critiques : numéros d'articles,
                      codes d'indicateurs, statuts UICN, identifiants d'espèces
    rouge_l / bleu /  recouvrement de surface, pour les réponses rédigées
    chrf / bertscore  (explication, synthèse)

Les scores sont ventilés par ``task_type`` et par ``language`` : une moyenne
globale masquerait le fait qu'un modèle peut exceller sur les indicateurs et
échouer sur le droit, ou répondre juste en français et faux en turc.

Les prédictions brutes sont systématiquement sauvegardées : elles permettent de
recalculer les métriques sans relancer l'inférence, et constituent la pièce
justificative à montrer au jury.

Exemples
    python evaluation/eval_qa_metrics.py --model ollama:gabonllm --label cpt_sft
    python evaluation/eval_qa_metrics.py --predictions evaluation/results/cpt_sft_qa_predictions.jsonl --label cpt_sft
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics   # noqa: E402
from inference import ModelClient   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST = ROOT / "training" / "data" / "sft_test.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

#: Les questions hors domaine ont leur propre script (eval_safety_and_ood.py) :
#: y appliquer ROUGE-L n'aurait pas de sens, un refus correct pouvant être
#: formulé de mille façons.
EXCLUDED_TASKS = {"bilgi_yetersizligi"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[QA] Fichier introuvable : {path}")
        sys.exit(1)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def generate_predictions(client: ModelClient, examples: list[dict],
                         out_path: Path) -> list[dict]:
    """Interroge le modèle et écrit les prédictions au fil de l'eau.

    L'écriture incrémentale est volontaire : une inférence sur 250 exemples avec
    un modèle de plusieurs milliards de paramètres peut durer une heure, et une coupure ne doit pas tout perdre.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, str] = {}
    if out_path.exists():
        for row in read_jsonl(out_path):
            done[row["id"]] = row["prediction"]
        print(f"[QA] {len(done)} prédictions déjà présentes, reprise.")

    results = []
    with open(out_path, "a", encoding="utf-8") as f:
        for i, ex in enumerate(examples, start=1):
            if ex["id"] in done:
                results.append({**ex, "prediction": done[ex["id"]]})
                continue
            try:
                prediction = client.chat(ex["instruction"])
            except Exception as exc:
                print(f"[QA] Échec sur {ex['id']} : {exc}")
                prediction = ""
            row = {"id": ex["id"], "prediction": prediction}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            results.append({**ex, "prediction": prediction})
            if i % 10 == 0 or i == len(examples):
                print(f"[QA]   {i}/{len(examples)} réponses générées")
    return results


def score_examples(rows: list[dict]) -> list[dict]:
    scored = []
    for row in rows:
        pred, ref = row.get("prediction", ""), row.get("response", "")
        scored.append({
            "id": row["id"],
            "task_type": row.get("task_type", "inconnu"),
            "language": row.get("language", "fr"),
            "category": row.get("category", "general"),
            "exact_match": metrics.exact_match(pred, ref),
            "numeric_accuracy": metrics.numeric_accuracy(pred, ref),
            "entity_accuracy": metrics.entity_accuracy(pred, ref),
            "rouge_l": metrics.rouge_l(pred, ref),
            "bleu": metrics.bleu(pred, ref),
            "chrf": metrics.chrf(pred, ref),
            "prediction_empty": 1.0 if not pred.strip() else 0.0,
        })
    return scored


METRIC_KEYS = ("exact_match", "numeric_accuracy", "entity_accuracy",
               "rouge_l", "bleu", "chrf", "prediction_empty")


def aggregate(scored: list[dict], key: str | None = None) -> dict:
    """Moyennes globales, ou ventilées par ``key`` (task_type / language)."""
    if key is None:
        return {
            "n": len(scored),
            **{m: metrics.mean_ignoring_none([s[m] for s in scored]) for m in METRIC_KEYS},
        }
    groups: dict[str, list[dict]] = {}
    for s in scored:
        groups.setdefault(s[key], []).append(s)
    return {
        name: {"n": len(rows),
               **{m: metrics.mean_ignoring_none([r[m] for r in rows]) for m in METRIC_KEYS}}
        for name, rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Spécification du modèle (omettre si --predictions)")
    parser.add_argument("--label", required=True, help="base, cpt, cpt_sft, cpt_sft_rag...")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--predictions", type=Path,
                        help="Réutiliser un fichier de prédictions au lieu de ré-interroger")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bertscore", action="store_true",
                        help="Ajouter BERTScore (nécessite le paquet bert-score)")
    args = parser.parse_args()

    if not args.model and not args.predictions:
        parser.error("Indiquez --model (pour générer) ou --predictions (pour re-noter).")

    examples = [e for e in read_jsonl(args.test_file)
                if e.get("task_type") not in EXCLUDED_TASKS]
    if args.limit:
        examples = examples[:args.limit]
    print(f"[QA] Jeu de test : {len(examples)} exemples "
          f"(hors {sorted(EXCLUDED_TASKS)})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = args.predictions or (RESULTS_DIR / f"{args.label}_qa_predictions.jsonl")

    if args.predictions:
        by_id = {r["id"]: r["prediction"] for r in read_jsonl(args.predictions)}
        rows = [{**e, "prediction": by_id.get(e["id"], "")} for e in examples]
        print(f"[QA] {sum(1 for r in rows if r['prediction'])} prédictions appariées")
    else:
        client = ModelClient.from_spec(args.model)
        print(f"[QA] Modèle : {args.model}")
        rows = generate_predictions(client, examples, pred_path)

    scored = score_examples(rows)

    payload = {
        "evaluation": "qa_metrics",
        "label": args.label,
        "model": args.model or str(args.predictions),
        "test_file": str(args.test_file.relative_to(ROOT)),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "overall": aggregate(scored),
        "by_task_type": aggregate(scored, "task_type"),
        "by_language": aggregate(scored, "language"),
        "by_category": aggregate(scored, "category"),
    }

    if args.bertscore:
        preds = [r.get("prediction", "") for r in rows]
        refs = [r.get("response", "") for r in rows]
        bs = metrics.bert_score(preds, refs, lang="fr")
        payload["bertscore"] = bs
        if bs is None:
            print("[QA] BERTScore ignoré (paquet bert-score absent).")

    out = RESULTS_DIR / f"{args.label}_qa_metrics.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    o = payload["overall"]
    print("\n[QA] --- Résultats globaux ---")
    for m in METRIC_KEYS:
        value = o[m]
        print(f"[QA]   {m:<18} : {'n/a' if value is None else f'{value:.4f}'}")
    print("\n[QA] --- Par langue ---")
    for lang, stats in payload["by_language"].items():
        ent = stats["entity_accuracy"]
        print(f"[QA]   {lang:<6} n={stats['n']:<4} rouge_l={stats['rouge_l']:.3f} "
              f"entity={'n/a' if ent is None else f'{ent:.3f}'}")
    print(f"\n[QA] Prédictions : {pred_path}")
    print(f"[QA] Métriques   : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
