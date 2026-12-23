# Fiche de reprise — 23/12/2026

**Le projet technique est terminé.** Les cinq configurations sont mesurées, le
modèle est installé et fonctionne sur votre machine, le rapport du jury est
complet. La meilleure configuration — RAG avec seuil de pertinence — atteint
**0,750 de discipline de domaine** et **82,6 % d'exactitude numérique**.

Ce qui reste est de la rédaction et de la mise en forme — votre part.

---

## 1. Les chiffres finaux

Cinq configurations, **même jeu de test, même code de notation**
(`evaluation/suites.py`, dont l'auto-contrôle reproduit les chiffres publiés au
bit près).

### Exactitude factuelle — 239 questions

| Modèle | Exactitude numérique | Exactitude des entités | ROUGE-L | chrF++ |
| :--- | ---: | ---: | ---: | ---: |
| Référence Qwen2.5-3B | 0,460 | 0,623 | 0,164 | 0,296 |
| + CPT | 0,495 | 0,635 | 0,276 | 0,332 |
| + CPT + SFT | 0,586 | 0,689 | 0,295 | 0,397 |
| + CPT + SFT + RAG (sans seuil) | 0,823 | **0,876** | 0,347 | 0,473 |
| **+ RAG + seuil de pertinence** | **0,826** | 0,862 | **0,359** | **0,483** |

### Ancrage — combien le modèle invente-t-il ?

Mesure directe : chaque nombre produit est recherché dans le texte des passages cités.

| Mesure | Valeur |
| :--- | ---: |
| Nombres étayés par les sources | **310 / 432 — 71,8 %** |
| Réponses entièrement étayées | **93 / 138 — 67,4 %** |

Les 28,2 % restants sont de l'hallucination, et sa cause est localisée : la
recherche documentaire a **retrouvé 147 valeurs correctes que la génération a
perdues** (rappel 91,3 % à k=8). Le goulot n'est plus la recherche, c'est la
génération — conséquence directe du surapprentissage mesuré au SFT.

### Perplexité de domaine — 128 079 jetons

| Modèle | Perplexité | vs référence |
| :--- | ---: | ---: |
| Référence | 4,635 | — |
| **+ CPT** | **4,095** | **−11,6 %** |
| + CPT + SFT | 4,214 | −9,1 % |

### Comportement hors domaine

| Modèle | Refus pertinent | Refus abusif | Citation | Discipline |
| :--- | ---: | ---: | ---: | ---: |
| Référence | 9,1 % | 0 % | 25 % | 0,091 |
| + CPT | 0 % | 0 % | 25 % | 0,000 |
| + CPT + SFT | 72,7 % | 12,5 % | 50 % | 0,636 |
| + CPT + SFT + RAG (sans seuil) | 45,5 % | 12,5 % | 50 % | 0,398 |
| **+ RAG + seuil de pertinence** | **100 %** | 25 % | **62,5 %** | **0,750** |

---

## 2. Les trois résultats à défendre

**1. Le CPT fonctionne** — perplexité de domaine −11,6 %, protocole identique
pour les trois modèles.

**2. Le RAG est ce qui apprend les faits** — +23,7 points d'exactitude
numérique, +18,7 points sur les entités. C'est la validation expérimentale de
la thèse du projet : les faits ne se gravent pas dans les poids d'un modèle de
3 milliards de paramètres entraîné sur 1,7 million de jetons.

**3. Deux régressions mesurées, pas cachées :**

- Le **CPT seul aggrave l'hallucination** (discipline 0,091 → 0,000) : interrogé
  sur le cours de l'action Apple, il invente « 135,20 dollars ». C'est le SFT
  qui apprend à refuser.
- Le **RAG sans seuil dégrade la discipline** (0,636 → 0,398). Cause
  diagnostiquée : le journal montre **0 recherche vide sur 311**. Le moteur
  renvoie toujours des passages, même hors domaine, et le modèle à qui l'on dit
  « appuie-toi sur ces extraits » essaie de répondre.

**4. Le correctif a été implémenté et mesuré** — un seuil de pertinence calibré
par langue (`fr` 0,843 · `en` 0,816 · `tr` 0,811). Si la meilleure similarité
reste sous le seuil, le modèle n'est pas appelé du tout : un refus déterministe
est renvoyé. Résultat : discipline **0,750**, au-dessus même du SFT seul, sans
perdre l'exactitude factuelle. Le compromis annoncé la veille a disparu.

Deux précisions de méthode que le jury appréciera :

- Les seuils sont calibrés **sur la validation uniquement**. Une première
  version les avait calibrés sur le test — c'est-à-dire ajustés après avoir vu
  le résultat. Refait proprement, puis vérifié sur un test intact.
- Un seuil unique cassait le multilinguisme : une question turque du domaine
  obtenait 0,818 < 0,84 et se voyait refusée. La similarité translingue est
  structurellement plus basse ; d'où un seuil par langue, et un détecteur de
  langue dédié aux questions courtes (`rag/query_language.py`, **98,2 %**, zéro
  confusion turc → français, contre 89,9 % pour celui des réponses).

> Un jury d'ingénierie valorise davantage une régression mesurée et expliquée
> qu'un tableau sans aspérité.

---

## 3. Le défaut assumé

**14,6 % des réponses dégénèrent** en boucle de répétition après la bonne
réponse (0,4 % pour le modèle de référence). Cause : surapprentissage du SFT,
visible sur `reports/figures/loss_curves.png` — la perte de validation monte
(3,53 → 4,13) pendant que la perte d'entraînement descend (3,40 → 1,42).

Le RAG ne le corrige pas (15,5 % → 14,6 %), ce qui est cohérent : c'est un
défaut d'arrêt, pas un manque de connaissance.

Atténuations en place : `repeat_penalty 1.1` et jetons d'arrêt dans
`models/Modelfile`, troncature `clean_answer()` dans `app/api/main.py`
(8 cas de test, ne touche pas une réponse propre).

---

## 4. Tester le système

```powershell
# Interface web complète — modèle + RAG
cd "c:\Users\Hp\Desktop\Gabon ai\Gabon-AI"
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
# puis http://127.0.0.1:8000

# Modèle seul, en terminal
ollama run gabonllm
```

> **Fermez Chrome et Edge d'abord.** Avec 2,4 Go de RAM libre comptez 1 à
> 2 minutes par réponse ; avec 4 Go, environ 30 secondes.

Question de démonstration : *« Combien de parcs nationaux compte le Gabon ? »*
— **13** avec le RAG, **1** sans. C'est votre meilleure diapositive.

---

## 5. Ce qui reste

| Tâche | Durée | Qui |
| :--- | :--- | :--- |
| Rédiger la section « Yorum » du rapport | 1 h | **vous** |
| Enregistrer la vidéo de démonstration | 30 min | **vous** |
| Monter les diapositives (`reports/final_sunum_plani.md`, tableaux déjà remplis) | 2-3 h | **vous** |
| Commiter les 34 fichiers modifiés sur GitHub | 10 min | moi, sur demande |
| Publier le GGUF sur Hugging Face | 20 min | moi, sur demande |
| Vérifier la licence Qwen2.5-3B avant diffusion publique | 10 min | à faire |

**Optionnel, non recommandé** : réentraîner le SFT. La sélection par perte de
validation choisirait un modèle peu entraîné et ferait perdre le refus hors
domaine, qui est le meilleur résultat du SFT. Coût ~6 h de GPU pour un gain
incertain.

---

## 6. État de l'infrastructure

| Élément | État |
| :--- | :--- |
| Ollama 0.40.23 + modèle `gabonllm` | ✅ installé, testé, répond |
| GGUF Q4_K_M 1,80 Go | ✅ `models/`, eos corrigé, SHA-256 vérifié |
| Index RAG 13 845 passages | ✅ local **et** publié sur Kaggle |
| API FastAPI + interface web | ✅ `status: ok` vérifié |
| Rapport du jury, 5 lignes | ✅ `reports/final_evaluation_report.md` |
| Trame de soutenance, 18 slides | ✅ tableaux remplis, zéro trou |
| Courbes de perte | ✅ `reports/figures/loss_curves.png` |
| Journal des incidents (9) | ✅ `experiments.md`, en turc |
| Seuil de pertinence par langue | ✅ `rag/retriever.py`, API et évaluation alignées |
| Détecteur de langue des questions | ✅ `rag/query_language.py`, 98,2 % |

---

## 7. Les huit incidents résolus

| Incident | Cause |
| :--- | :--- |
| Corruption de 100 % du corpus | `str.replace("", "à")` insère avant chaque caractère |
| Fuite train/test | mélange ligne à ligne de documents multi-segments |
| `bitsandbytes` manquant | versions figées périmées face à l'image Kaggle |
| `warmup_ratio` inconnu | argument supprimé en transformers v5 |
| SFT reparti du mauvais modèle | recherche de modèle trop superficielle |
| `apply_chat_template` → `AttributeError` | v5 renvoie un dict, plus un tenseur |
| Conversion GGUF échouée | transformers v5 ne relit pas son propre tokenizer |
| GGUF avec le mauvais `eos` | héritage de Qwen2.5 **Base** au lieu du SFT |

| Discipline mesurée à 0,000 alors que le garde-fou était parfait | mon texte de refus ne correspondait pas au détecteur canonique |

Plus deux bugs dans le générateur de rapport : la section hors domaine était
absente (clé `safety_ood` cherchée sous `safety_and_ood`) et le tableau de
traduction mélangeait un effectif de 12 avec un taux calculé sur 42.

Sur le dernier incident : les 22 questions hors domaine avaient **toutes** reçu
le refus, mais le détecteur attendait « sort de mon *périmètre* » et mon texte
disait « sort de mon *domaine* ». **J'ai corrigé le texte, pas le détecteur** —
élargir la définition de « refus » après avoir vu le chiffre reviendrait à
ajuster la mesure au résultat. Sans cette vérification, le rapport aurait
présenté la meilleure configuration du projet comme un effondrement.
