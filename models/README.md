# GabonLLM-3B-Instruct-v1 — modèle quantifié

## Le fichier

| | |
| :--- | :--- |
| Fichier | `GabonLLM-3B-Instruct-v1.Q4_K_M.gguf` |
| Taille | 1,797 Gio (1 929 910 784 octets) |
| SHA-256 | `2c69d956bc1f4627c007a6884e52878a1c2f78e326b2115ae4ba39692e839973` |
| Architecture | `qwen2` — 36 couches, dimension 2048, contexte 32 768 |
| Quantification | Q4_K_M (`general.file_type = 15`) |
| Vocabulaire | 151 936 jetons, gabarit ChatML intégré |
| Modèle d'origine | `Qwen/Qwen2.5-3B` → CPT → SFT → fusion 16 bits → GGUF |

**Ce fichier n'est pas dans Git.** GitHub refuse les fichiers de plus de 100 Mo
et le quota Git LFS gratuit est de 1 Go. Un modèle de 1,8 Go se diffuse par
Hugging Face Hub, pas par un dépôt de code.

---

## Installation sur un autre ordinateur

### 1. Installer Ollama

<https://ollama.com/download> — Windows, macOS ou Linux. Environ 10 minutes.

### 2. Récupérer le dépôt et le modèle

```bash
git clone https://github.com/badingaguyde-glitch/Gabon-AI
cd Gabon-AI
```

Puis récupérer le modèle depuis Hugging Face — il est publié ici :
**<https://huggingface.co/dajospin/GabonLLM-3B-Instruct-v1>**

```bash
pip install -U huggingface_hub
hf download dajospin/GabonLLM-3B-Instruct-v1 \
    GabonLLM-3B-Instruct-v1.Q4_K_M.gguf Modelfile --local-dir models/
```

Le dépôt est public : aucun jeton n'est nécessaire pour télécharger.

### 3. Vérifier l'intégrité du téléchargement

Un fichier tronqué produit des réponses absurdes sans message d'erreur.
Comparez l'empreinte avant toute conclusion :

```bash
# Linux / macOS
sha256sum models/GabonLLM-3B-Instruct-v1.Q4_K_M.gguf

# Windows PowerShell
Get-FileHash models\GabonLLM-3B-Instruct-v1.Q4_K_M.gguf -Algorithm SHA256
```

### 4. Créer le modèle Ollama

```bash
cd models
ollama create gabonllm -f Modelfile
ollama run gabonllm "Quel est le statut UICN du mandrill ?"
```

---

## Besoins matériels

| Ressource | Minimum | Confortable |
| :--- | :--- | :--- |
| RAM | 4 Go libres | 8 Go |
| Disque | 2,5 Go | — |
| GPU | aucun | accélère, sans être requis |

Le format 3 B Q4_K_M a été choisi précisément pour cette contrainte : le poste
de soutenance dispose de 7,9 Go de RAM sans GPU. Un modèle 7 B quantifié
(~4,4 Go) n'y tournerait pas confortablement.

---

## Ce que ce modèle fait — et ne fait pas

Mesures issues de `reports/final_evaluation_report.md`, 239 questions de test.

**Ce qu'il fait mieux que le modèle générique dont il est issu :**

| Mesure | Référence | GabonLLM |
| :--- | ---: | ---: |
| Perplexité sur textes gabonais | 4,635 | **4,214** |
| Exactitude numérique | 0,460 | **0,586** |
| Exactitude des entités | 0,623 | **0,689** |
| Refus des questions hors domaine | 9,1 % | **72,7 %** |
| Citation de ses sources | 25 % | **50 %** |

**Ses défauts, mesurés :**

- **15,5 % des réponses dégénèrent** en boucle de répétition après la réponse
  utile (0,4 % pour le modèle de référence). Cause : surapprentissage du SFT,
  visible sur `reports/figures/loss_curves.png`. Le `repeat_penalty 1.1` du
  Modelfile en limite l'effet sans supprimer la cause.
- **Il invente des faits.** Il a annoncé 17 parcs nationaux au Gabon — il y en
  a 13 — et cité le parc de Dzanga-Ndoki, qui est en République centrafricaine.
  Un modèle de 3 milliards de paramètres entraîné sur 1,7 million de jetons
  n'apprend pas les faits de façon fiable.
- **Les tâches de traduction explicite se sont dégradées** par rapport au modèle
  de référence (conformité linguistique 75 % → 42 %), alors que le
  question-réponse multilingue, lui, s'est amélioré.

**Conséquence pratique : utilisez-le avec le RAG.** L'exactitude factuelle ne
vient pas des poids du modèle mais de la recherche documentaire qui lui fournit
le passage source au moment de répondre. C'est la raison d'être de la couche
RAG du projet, et ces chiffres en sont la justification expérimentale.

---

## Licence — vérifiée le 23/12/2026

Dérivé de `Qwen/Qwen2.5-3B`, qui n'est **pas** sous Apache 2.0 comme la plupart
des tailles de Qwen2.5, mais sous **Qwen Research License** (`license_name:
qwen-research`). Texte officiel :
<https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/LICENSE>

| Point | Ce que dit la licence |
| :--- | :--- |
| Usage commercial | **interdit** — § 1(i) et 2(a) : « research or evaluation purposes only » ; une licence distincte d'Alibaba Cloud est requise (§ 2(b)) |
| Recherche, évaluation, usage universitaire | autorisé |
| Œuvres dérivées | autorisées, et vous en êtes propriétaire (§ 5(a)) ; elles peuvent porter vos propres termes (§ 3(d)) |
| Préfixe « Qwen » dans le nom | **non exigé** — la licence n'impose aucun préfixe |
| Droit applicable | lois de la Chine, tribunaux de Hangzhou (§ 8) |

Quatre obligations s'appliquent à toute redistribution, et elles sont remplies
dans le dépôt Hugging Face :

| Clause | Obligation | Fichier |
| :--- | :--- | :--- |
| § 3(a) | fournir une copie de l'accord | `LICENSE` |
| § 3(b) | signaler les fichiers modifiés | `NOTICE` |
| § 3(c) | conserver la mention d'attribution d'Alibaba Cloud | `NOTICE` |
| § 4(b) | afficher « Built with Qwen » en évidence | première ligne de la fiche |

Les données d'entraînement proviennent de sources publiques documentées dans
`DATASET_CARD.md` ; chacune conserve sa propre licence.

> Ceci est une lecture de la licence, pas un avis juridique.
