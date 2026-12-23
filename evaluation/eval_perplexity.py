#!/usr/bin/env python3
"""eval_perplexity.py — perplexité de domaine avant et après le CPT.

C'est la mesure centrale de l'étape A. Elle répond à une question précise :
le pré-entraînement continu a-t-il effectivement rendu le corpus gabonais plus
« prévisible » pour le modèle ? Une baisse nette de perplexité sur
``cpt_test.jsonl`` — jeu que le modèle n'a jamais vu, étanchéité garantie par
``document_id`` — est la preuve quantitative de l'adaptation au domaine.

Méthode
    Perplexité par fenêtre glissante avec chevauchement : le texte est découpé
    en fenêtres de ``max_length`` tokens avançant par pas de ``stride``, et seuls
    les tokens situés après le chevauchement contribuent à la perte. Sans ce
    procédé, les premiers tokens de chaque fenêtre seraient prédits sans aucun
    contexte, ce qui surestime la perplexité de façon systématique.

    La perplexité est calculée comme exp(somme des log-vraisemblances négatives
    / nombre de tokens notés), agrégée sur l'ensemble du jeu et non moyennée par
    document : un document long doit peser plus qu'un document court.

Important
    Seul le backend ``hf`` convient : la perplexité exige les logits, qu'un
    serveur Ollama ou une API compatible OpenAI n'expose pas.

Exemples
    python evaluation/eval_perplexity.py --model hf:Qwen/Qwen2.5-3B --label base
    python evaluation/eval_perplexity.py \
        --model hf:/content/drive/MyDrive/GabonLLM/models/GabonLLM-3B-CPT/merged_16bit \
        --label cpt
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import ModelClient   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST = ROOT / "training" / "data" / "cpt_test.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def read_texts(path: Path, limit: int | None) -> list[str]:
    if not path.exists():
        print(f"[PPL] Fichier introuvable : {path}")
        print("[PPL] Lancez d'abord : python training/01_prepare_training_data.py")
        sys.exit(1)
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text") or ""
            if text.strip():
                texts.append(text)
            if limit and len(texts) >= limit:
                break
    return texts


def compute_perplexity(model, tokenizer, texts: list[str], *, max_length: int,
                       stride: int) -> dict:
    import torch

    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    per_document = []
    skipped = 0

    for idx, text in enumerate(texts, start=1):
        ids = tokenizer(text, return_tensors="pt").input_ids
        n = ids.size(1)
        if n < 2:
            skipped += 1
            continue

        doc_nll = 0.0
        doc_tokens = 0
        prev_end = 0
        for begin in range(0, n, stride):
            end = min(begin + max_length, n)
            target_len = end - prev_end          # tokens réellement notés
            if target_len <= 0:
                continue
            window = ids[:, begin:end].to(device)
            target = window.clone()
            # -100 : le chevauchement sert de contexte mais n'est pas noté.
            target[:, :-target_len] = -100
            if (target != -100).sum() == 0:
                continue

            with torch.no_grad():
                out = model(window, labels=target)
            n_scored = int((target != -100).sum()) - 1   # décalage causal
            if n_scored <= 0:
                continue
            doc_nll += float(out.loss) * n_scored
            doc_tokens += n_scored

            prev_end = end
            if end == n:
                break

        if doc_tokens == 0:
            skipped += 1
            continue
        total_nll += doc_nll
        total_tokens += doc_tokens
        per_document.append({
            "index": idx - 1,
            "tokens": doc_tokens,
            "perplexity": math.exp(doc_nll / doc_tokens),
        })

        if idx % 20 == 0 or idx == len(texts):
            running = math.exp(total_nll / max(total_tokens, 1))
            print(f"[PPL]   {idx}/{len(texts)} documents — perplexité courante : {running:.3f}")

    if total_tokens == 0:
        raise RuntimeError("Aucun token noté : jeu de test vide ou illisible.")

    ppl = math.exp(total_nll / total_tokens)
    ranked = sorted(per_document, key=lambda d: d["perplexity"])
    return {
        "perplexity": ppl,
        "mean_nll": total_nll / total_tokens,
        "scored_tokens": total_tokens,
        "documents_evaluated": len(per_document),
        "documents_skipped": skipped,
        "best_documents": ranked[:5],
        "worst_documents": ranked[-5:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="Spécification du modèle, ex. hf:Qwen/Qwen2.5-3B")
    parser.add_argument("--label", required=True,
                        help="Nom court du modèle dans le rapport (base, cpt, cpt_sft)")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=1024,
                        help="Pas de la fenêtre glissante ; la moitié de max-length "
                             "donne un bon compromis précision / vitesse")
    parser.add_argument("--limit", type=int, default=None,
                        help="N'évaluer que les N premiers documents (mise au point)")
    args = parser.parse_args()

    client = ModelClient.from_spec(args.model)
    if not client.logprobs_available():
        print(f"[PPL] ERREUR : backend '{client.backend}' incompatible.")
        print("[PPL] La perplexité exige les logits : utilisez le backend 'hf'.")
        return 2

    texts = read_texts(args.test_file, args.limit)
    print(f"[PPL] Modèle    : {args.model}")
    print(f"[PPL] Jeu       : {args.test_file.name} ({len(texts)} documents)")
    print(f"[PPL] Fenêtre   : {args.max_length} tokens, pas {args.stride}")

    model, tokenizer = client.hf_model_and_tokenizer()
    result = compute_perplexity(model, tokenizer, texts,
                               max_length=args.max_length, stride=args.stride)

    payload = {
        "evaluation": "perplexity",
        "label": args.label,
        "model": args.model,
        "test_file": str(args.test_file.relative_to(ROOT)),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {"max_length": args.max_length, "stride": args.stride,
                   "limit": args.limit},
        **result,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.label}_perplexity.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[PPL] Perplexité          : {result['perplexity']:.4f}")
    print(f"[PPL] Log-vraisemblance   : {result['mean_nll']:.4f}")
    print(f"[PPL] Tokens notés        : {result['scored_tokens']:,}")
    print(f"[PPL] Résultat écrit dans : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
