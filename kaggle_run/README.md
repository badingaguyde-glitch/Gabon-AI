# `kaggle_run/` — Entraînement piloté en ligne de commande, sans interface web

## Pourquoi Kaggle plutôt que Colab

Kaggle expose une véritable API : publication des données, soumission du kernel,
suivi de l'exécution et récupération des poids se font tous en ligne de commande.
Colab n'a aucun équivalent — il faut cliquer dans un navigateur. Kaggle offre en
outre des sessions de **12 h** (contre environ 4 h sur Colab gratuit) et **30 h de
GPU par semaine**, ce qui couvre largement les deux entraînements de ce projet.

Les notebooks Colab du dépôt restent valables et documentent la méthode ; ce
dossier est le chemin d'exécution automatisé.

## Mise en route — une seule action manuelle

1. Créez un compte sur [kaggle.com](https://www.kaggle.com).
2. **`Settings` → `Phone Verification`.** Sans téléphone vérifié, Kaggle refuse
   `enable_gpu` et `enable_internet` : les kernels échoueraient.
3. `Settings` → section `API` → **Create New Token** → `kaggle.json` se télécharge.
4. Déplacez-le vers `C:\Users\Hp\.kaggle\kaggle.json`.

Puis vérifiez :

```bash
python kaggle_run/run.py check --username VOTRE_PSEUDO
```

Le pseudo est mémorisé dans `kaggle_run/.username` ; les commandes suivantes n'en
ont plus besoin.

## Exécution

```bash
# Chaîne complète : données -> CPT -> attente -> SFT -> attente -> GGUF
python kaggle_run/run.py all
```

Ou étape par étape, ce qui est préférable la première fois :

```bash
python kaggle_run/run.py dataset        # publie training/data/ (15 Mo)
python kaggle_run/run.py push cpt       # soumet le pré-entraînement continu
python kaggle_run/run.py watch cpt      # suit jusqu'à la fin (~2 h)
python kaggle_run/run.py logs cpt       # en cas d'échec
python kaggle_run/run.py push sft       # soumet le fine-tuning
python kaggle_run/run.py watch sft      # ~1 h 30
python kaggle_run/run.py fetch sft --gguf
```

`watch` peut être interrompu par `Ctrl+C` : **cela n'arrête pas le kernel**, qui
continue côté Kaggle. Relancez `watch` ou `check` plus tard.

## Enchaînement des deux kernels

Le kernel SFT déclare le kernel CPT dans ses `kernel_sources`. Kaggle monte donc
la sortie du CPT dans `/kaggle/input/gabonllm-cpt/merged_16bit`, et le modèle
fusionné — environ 6 Go — **ne transite jamais par votre machine**. Seul le GGUF
final (~2 Go) est téléchargé.

Si le kernel CPT n'est pas au statut `complete`, `push sft` refuse de soumettre.
Et si, malgré tout, le modèle CPT était introuvable à l'exécution, le script SFT
affiche un avertissement très visible et précise qu'il produit alors un « SFT
seul » — ce qui fausserait la comparaison attendue par le jury.

## Choix techniques

**Qwen2.5-3B et non 7B.** Le poste de soutenance a 7,9 Go de RAM sans GPU. Un 7B
en `Q4_K_M` pèse ~4,4 Go et saturerait la machine ; un 3B pèse ~2 Go et tourne
confortablement. L'objet du projet étant de démontrer l'apport du CPT, du SFT puis
du RAG, la taille du modèle de base ne change rien à la validité de la
démonstration.

**Pas d'Unsloth.** Unsloth exige une *compute capability* ≥ 7.0. Kaggle attribue
soit un P100 (CC 6.0), soit deux T4 (CC 7.5), et le type de GPU n'est pas
sélectionnable depuis les métadonnées du kernel. Les scripts utilisent donc
`transformers` + `peft` + `trl`, compatibles avec les deux, et détectent
automatiquement si le `bfloat16` est disponible (Ampere) ou s'il faut retomber sur
`float16`. Sur un 3B avec des sessions de 12 h, la vitesse n'est pas limitante.

**`report_to="none"`.** Un kernel Kaggle est non interactif : `wandb.login()` y
bloquerait indéfiniment. Les métriques sont donc écrites dans `cpt_metrics.json`
et `sft_metrics.json`, et les courbes de perte restent lisibles dans le journal
d'exécution (`run.py logs`).

## Sorties récupérées

| Fichier | Contenu |
| :--- | :--- |
| `cpt_metrics.json` | Perte et **perplexité de validation** après CPT |
| `sft_metrics.json` | Perte et perplexité après SFT, durée, VRAM |
| `qualitative_samples.json` | Les 9 sondes des 4 comportements — **à montrer en soutenance** |
| `gguf/*.Q4_K_M.gguf` | Modèle pour Ollama (~2 Go) |
| `merged_16bit/` | Modèle fusionné, pour l'évaluation GPU |

## Après l'entraînement

```bash
copy kaggle_run\build\sft_output\gguf\*.gguf models\
ollama create gabonllm -f models/Modelfile
python evaluation/run_all_evaluations.py --run --label cpt_sft --model ollama:gabonllm
```

> Vérifiez que la première ligne `FROM` du `Modelfile` correspond au nom réel
> du fichier GGUF récupéré.
