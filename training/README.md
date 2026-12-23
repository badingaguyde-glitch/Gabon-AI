# `training/` — Préparation des données et entraînement du modèle

## Ordre d'exécution

```bash
# 1. Régénérer le corpus propre et étanche (depuis la racine du dépôt)
python build_vize_artifacts.py
python scripts/06_split.py                      # contrôle d'étanchéité, échoue si fuite

# 2. Générer l'extension multilingue EN/TR
python training/00_build_multilingual_sft.py    # -> data/final/instruction_multilingual_v1.1.jsonl

# 3. Produire les jeux prêts à l'entraînement
python training/01_prepare_training_data.py     # -> training/data/
```

Puis, sur Google Colab avec GPU :

| Notebook | Produit | Durée (T4) |
| :--- | :--- | :--- |
| `02_cpt_qwen25_colab.ipynb` | `GabonLLM-3B-CPT` | ~1 h 30 |
| `03_sft_qwen25_colab.ipynb` | `GabonLLM-3B-Instruct-v1` + GGUF `Q4_K_M` | ~1 h |

> **Chemin d'exécution réellement utilisé : `kaggle_run/`.** Ces notebooks
> documentent la méthode et restent exécutables sur Colab, mais l'entraînement
> du projet a été mené sur Kaggle, qui expose une API et permet de tout piloter
> en ligne de commande. Voir `kaggle_run/README.md`.

## Fichiers produits dans `training/data/`

| Fichier | Contenu |
| :--- | :--- |
| `cpt_train.jsonl` | 1 919 segments, ~1,46 M tokens — pré-entraînement continu |
| `cpt_validation.jsonl` | 107 segments — détection du surapprentissage |
| `cpt_test.jsonl` | 107 segments — **jamais vu**, réservé à la perplexité |
| `sft_train.jsonl` | 4 327 exemples (3 518 fr / 566 en / 243 tr) |
| `sft_validation.jsonl` | 354 exemples (318 fr / 25 en / 11 tr) |
| `sft_test.jsonl` | 251 exemples (213 fr / 27 en / 11 tr) |
| `instruction_v1.1.jsonl` | Jeu fusionné complet, 4 932 exemples |
| `leakage_report.json` | **Preuve d'étanchéité** à montrer au jury |

## Les deux garanties d'étanchéité

`01_prepare_training_data.py` impose simultanément :

1. **Étanchéité interne** — tous les exemples partageant la même `group_key`
   (`DOC:<doc_id>`, `IND:<code_indicateur>`, `SPC:<species_id>`) vont dans le même
   split. Sans cela, le modèle verrait en entraînement une autre question portant
   sur exactement le même article de loi ou le même indicateur que celle du test.

2. **Étanchéité croisée avec le CPT** — aucun exemple SFT dérivant d'un document
   réservé à la validation ou au test du corpus CPT ne peut entrer dans `sft_train`.
   C'est la contrainte qui manquait : 483 exemples étaient concernés.

Les refus hors domaine (`bilgi_yetersizligi`) font exception et sont répartis
80/10/10 **par exemple** : ils mesurent un comportement, pas une connaissance
factuelle, et doivent donc être présents dans les trois splits.

## Préparer Google Drive

Les notebooks attendent cette arborescence :

```
MyDrive/GabonLLM/
├── data/              <- téléverser tout le contenu de training/data/
├── checkpoints/       <- créé automatiquement
└── models/            <- créé automatiquement
```

## Installation locale (GPU uniquement)

```bash
pip install -r training/requirements-training.txt
```

Sur Colab, les notebooks installent eux-mêmes leurs dépendances : Unsloth doit
contrôler les versions de `torch`, `xformers` et `bitsandbytes`.
