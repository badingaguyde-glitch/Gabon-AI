# 🇬🇦 Guide d'Entraînement & de Monitoring Google Colab — `GabonLLM`

Ce guide détaille pas à pas comment exécuter le parcours académique en **2 étapes (`CPT` puis `SFT`)** sur **Google Colab (GPU gratuit T4 16 Go ou Colab Pro L4/A100)** et comment monitorer chaque métrique en temps réel sur **Weights & Biases (`wandb`)**.

---

## 1. Ce qui a été préparé dans `training/`

| Fichier | Rôle |
| :--- | :--- |
| `training/00_prepare_training_data.py` | Script d'étanchéité par entité atomique (`DOC-*`, `IND-*`, `SPECIES-*`), correction de l'encodage UTF-8 et génération de l'extension multilingue (`FR / EN / TR` + traduction + `bilgi_yetersizligi`). |
| `training/colab_bundle/gabonllm_training_data.zip` | **Archive unique de 2,75 Mo** à déposer sur Google Drive (`MyDrive/GabonLLM/`), contenant les 6 splits sans fuite + `split_manifest.json`. |
| `training/01_cpt_qwen25_colab.ipynb` | **Notebook Colab Étape 1 (CPT / DAPT)** : pré-entraînement continu de `Qwen2.5-7B` (Base) en 4-bit avec RSLoRA (`r=32`), packing 2048 tokens et mesure de la perplexité Avant/Après CPT. |
| `training/02_sft_qwen25_colab.ipynb` | **Notebook Colab Étape 2 (SFT / QLoRA)** : fine-tuning conversationnel ChatML à partir de `GabonLLM-7B-CPT`, masquage de perte sur les questions, banc de test `FR/EN/TR`, inférence sur le Test Set et export `GGUF (Q4_K_M)`. |
| `training/config_cpt.yaml` & `config_sft.yaml` | Configurations centralisées des hyperparamètres pour reproductibilité académique. |
| `training/01_cpt_train.py` & `training/02_sft_train.py` | Scripts CLI modulaires (supportent `--dry-run` en local sur CPU et exécution serveur GPU). |

---

## 2. Préparation en 2 minutes (Une seule fois)

### A. Créer votre clé gratuite Weights & Biases (`wandb`)
1. Créez un compte gratuit (GitHub ou Google) sur **https://wandb.ai/site**.
2. Ouvrez **https://wandb.ai/authorize** et copiez votre clé API (`WANDB_API_KEY`).
3. Dans Google Colab, cliquez sur l'icône **🔑 Secrets** dans la barre latérale gauche :
   - **Nom** : `WANDB_API_KEY`
   - **Valeur** : *(collez votre clé)*
   - Activez le bouton **Accès au notebook** (*Notebook access*).
   *(Sinon, la Cellule 3 vous proposera simplement un champ pour coller la clé en direct.)*

### B. Déposer l'archive de données sur Google Drive
1. Dans votre Google Drive, créez un dossier nommé **`GabonLLM`** à la racine (`Mon Drive/GabonLLM`).
2. Glissez-y le fichier local :
   `c:\Bitirme-Projesi\training\colab_bundle\gabonllm_training_data.zip` *(2,75 Mo)*.
   *(Même si vous oubliez cette étape, la Cellule 2 du Notebook 1 affichera un bouton d'upload et enregistrera automatiquement le fichier sur votre Drive !)*

---

## 3. Exécution de l'Étape 1 — Continued Pretraining (`01_cpt_qwen25_colab.ipynb`)

1. Ouvrez **https://colab.research.google.com** -> *Fichier* -> *Importer le notebook* -> sélectionnez `training/01_cpt_qwen25_colab.ipynb`.
2. Vérifiez le GPU : menu **Exécution** -> **Modifier le type d'exécution** -> Accélérateur matériel : **T4 GPU** -> *Enregistrer*.
3. Exécutez les cellules **1 à 9** dans l'ordre (*Exécution -> Tout exécuter*) :
   - **Cellule 5** calcule la **Perplexité Baseline AVANT CPT** sur `cpt_val.jsonl` et `cpt_test.jsonl`.
   - **Cellule 7** lance les 2 époques de CPT (~35 à 50 minutes sur un GPU T4 grâce au *sequence packing* d'Unsloth).
   - **Cellule 8** recalcule la **Perplexité APRÈS CPT** et sauvegarde le rapport JSON dans `Mon Drive/GabonLLM/metrics/01_cpt_perplexity_report_7B.json`.
   - **Cellule 9** sauvegarde `GabonLLM-7B-CPT-LoRA` (~160 Mo) sur votre Drive (et la fusion 16-bit uniquement si votre Drive a plus de 18 Go libres, afin de ne jamais saturer un compte Google Drive gratuit de 15 Go).

---

## 4. Exécution de l'Étape 2 (v1.2) — Supervised Fine-Tuning (`02_sft_qwen25_colab.ipynb`)

> **Important (Mise à jour SFT v1.2)** : Remplacez `gabonllm_training_data.zip` dans votre dossier Google Drive (`Mon Drive/gabonllm/`) par la nouvelle archive locale `training/colab_bundle/gabonllm_training_data.zip` (v1.2 — 2,69 Mo), **ou** laissez simplement la Cellule 2 du notebook détecter l'ancienne version v1.1 et vous proposer un bouton d'upload automatique !

1. Importez la nouvelle version de `training/02_sft_qwen25_colab.ipynb` dans Google Colab (avec **T4 GPU** activé).
2. Exécutez les cellules **1 à 10** dans l'ordre :
   - **Cellule 4** récupère automatiquement votre modèle CPT (`GabonLLM-7B-CPT-LoRA`, intact !) depuis Drive et le fusionne sur le disque SSD local (78 Go) de Colab avant d'attacher l'adaptateur SFT (`r=32`, RSLoRA).
   - **Cellule 5 & 6** appliquent le gabarit natif Base (`### Système / ### Utilisateur / ### Assistant` + **`<|endoftext|>`** natif ID `151643`) avec masquage exact `-100` sur les prompts (zéro caractère parasite, arrêt net dès la fin de la réponse).
   - **Cellule 7** lance les 3 époques de SFT (~750 steps) et **sauvegarde immédiatement `GabonLLM-7B-Instruct-v1.2-LoRA`** sur Drive dès la fin de l'entraînement.
   - **Cellule 8** teste en direct `GabonLLM` en **français**, **anglais**, **turc**, **traduction bilingue FR->TR** et **refus hors-domaine (`bilgi_yetersizligi`, y compris le piège `BIST 100 endeksi`)**.
   - **Cellule 9** génère en *batch* rapide (~3 min) les réponses sur les **251 questions du Test Set étanche** (`02_sft_test_predictions_v12_7B.jsonl`).
   - **Cellule 10** exporte le fichier **`GGUF (Q4_K_M)`** et son `Modelfile` Ollama sur Google Drive (si > 5,5 Go libres).

---

## 5. Comment lire et interpréter le Dashboard `wandb` (et quoi capturer pour le Jury)

Dès que la Cellule 3 s'exécute, Colab affiche un lien bleu du type `https://wandb.ai/<votre-nom>/GabonLLM/runs/...` (consultable aussi depuis votre téléphone) :

1. **`train/loss` & `eval/loss`** :
   - Doivent descendre régulièrement puis se stabiliser en plateau doux (grâce au scheduler `cosine`).
   - **Signal d'alerte (Overfitting)** : si `train/loss` continue de chuter mais que `eval/loss` remonte fortement, le modèle commence à mémoriser par cœur. Le paramètre `load_best_model_at_end=True` configuré dans nos notebooks sélectionne automatiquement le checkpoint ayant la plus basse `eval_loss` !
2. **`baseline/test_perplexity` vs `post_cpt/test_perplexity` (Notebook 1)** :
   - Une baisse nette de la perplexité sur `cpt_test.jsonl` (documents gabonais jamais vus pendant le CPT) est **la preuve mathématique directe** que le Continued Pretraining a adapté le modèle au vocabulaire juridique, écologique et statistique du Gabon.
3. **`system/vram_max_reserved_gb`** :
   - Sur un T4 (15,0 Go utiles), la consommation doit rester stable entre **6,5 Go et 11,5 Go** (bien en dessous de la limite OOM de 15 Go).
4. **Que rapatrier dans `c:\Bitirme-Projesi\` après l'entraînement ?**
   - Téléchargez depuis `Mon Drive/GabonLLM/metrics/` les deux fichiers suivants et déposez-les dans `c:\Bitirme-Projesi\evaluation\` :
     - `01_cpt_perplexity_report_7B.json`
     - `02_sft_test_predictions_7B.jsonl`
   - Capturez en PNG vos courbes WandB (`train/loss`, `eval/loss`, `eval/perplexity`, `qualitative/multilingual_showcase`) pour `experiments.md` et les slides de soutenance finale !

---

## 6. Que faire si Google Colab coupe en plein milieu ?

Rien n'est perdu :
- Les checkpoints sont écrits automatiquement sur **Google Drive** (`Mon Drive/GabonLLM/checkpoints/...`) tous les `20` steps (CPT) et `100` steps (SFT).
- Si l'onglet Colab se déconnecte, reconnectez le runtime GPU et cliquez simplement sur **Exécution -> Tout exécuter** : le script détecte automatiquement le dernier dossier `checkpoint-XXXX` sur Drive (`get_last_checkpoint`) et reprend exactement au step où il s'était arrêté !
