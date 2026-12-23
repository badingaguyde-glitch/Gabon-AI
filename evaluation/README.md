# `evaluation/` — Évaluation scientifique comparative

## Ce qui est comparé

| Étiquette | Modèle | Ce que sa comparaison démontre |
| :--- | :--- | :--- |
| `base` | `Qwen2.5-3B-Instruct` d'origine | Point de référence sans adaptation |
| `cpt` | `GabonLLM-3B-CPT` | Apport du pré-entraînement continu |
| `cpt_sft` | `GabonLLM-3B-Instruct-v1` | Apport du fine-tuning supervisé |
| `cpt_sft_rag` | Système complet | Apport de la recherche documentaire |

## Les quatre familles de métriques

| Script | Mesure | Backend requis |
| :--- | :--- | :--- |
| `eval_perplexity.py` | Perplexité de domaine, fenêtre glissante | **`hf` uniquement** (logits) |
| `eval_qa_metrics.py` | Exactitude factuelle, numérique, entités, ROUGE-L/BLEU/chrF++ | tous |
| `eval_safety_and_ood.py` | Refus pertinent vs refus abusif vs hallucination | tous |
| `eval_translation.py` | BLEU/chrF++, respect de la langue, préservation des termes | tous |

## Utilisation

```bash
# Tout évaluer pour un modèle servi par Ollama
python evaluation/run_all_evaluations.py --run --label cpt_sft --model ollama:gabonllm

# Perplexité seule (exige le backend hf)
python evaluation/run_all_evaluations.py --run --label cpt \
    --model hf:<chemin>/GabonLLM-3B-CPT/merged_16bit --only perplexity

# Rapport final en turc, agrégé depuis tous les résultats présents
python evaluation/run_all_evaluations.py --report   # -> reports/final_evaluation_report.md
```

## Backends d'inférence

`inference.py` expose une interface unique. La spécification s'écrit `backend:modèle` :

| Spécification | Usage |
| :--- | :--- |
| `hf:Qwen/Qwen2.5-3B-Instruct` | transformers local, GPU — seul backend donnant les logits |

> **En pratique, l'évaluation GPU tourne sur Kaggle** (`python kaggle_run/run.py push eval`), car le poste de travail n'a pas de GPU.
> Le kernel produit les mêmes fichiers JSON et les écrit dans `evaluation/results/` après `run.py fetch eval`.
| `hf:/chemin/vers/merged_16bit` | modèle entraîné depuis Drive |
| `ollama:gabonllm` | GGUF local, idéal pour la soutenance |
| `openai:m@http://host:8000/v1` | vLLM ou point de terminaison Colab via ngrok |
| `echo:test` | backend de test, sans GPU ni réseau |

Les trois modèles sont interrogés avec exactement les mêmes paramètres
(`temperature=0.0`, `seed=42`) : c'est la condition pour que la comparaison soit
honnête.

## Vérifier le code sans GPU

```bash
python evaluation/metrics.py      # 21 assertions sur les métriques
python evaluation/inference.py    # analyse des spécifications de backend
python evaluation/eval_qa_metrics.py --model echo:test --label smoke --limit 5
```

## Deux précautions de lecture

**Les métriques peuvent renvoyer `None`.** `numeric_accuracy` et `entity_accuracy`
renvoient `None` quand la référence ne contient ni nombre ni entité ; ces cas sont
exclus de la moyenne. Compter « zéro » une question non numérique diluerait la
performance réelle sur les questions d'indicateurs.

**Le refus se mesure dans les deux sens.** Un modèle qui refuse tout obtiendrait 100 %
au taux de refus hors domaine. `eval_safety_and_ood.py` mesure donc aussi le taux de
refus abusif sur des questions légitimes, et combine les deux en un score de
discipline de domaine : `refus_pertinent × (1 − refus_abusif)`.

## Résultats produits

Chaque exécution écrit `evaluation/results/<label>_<évaluation>.json`, ainsi que les
prédictions brutes `<label>_*_predictions.jsonl`. Ces dernières permettent de
recalculer les métriques sans relancer l'inférence (`--predictions`) et constituent
la pièce justificative à présenter.
