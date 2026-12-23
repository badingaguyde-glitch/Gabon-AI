#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Étape 5 — Évaluation du modèle **avec** recherche documentaire (RAG).

Ce kernel produit la quatrième ligne du tableau du jury : ``cpt_sft_rag``.

Pourquoi elle manque aux trois autres
-------------------------------------
``eval_train.py`` mesure les modèles seuls : la question part telle quelle vers
le modèle. Ici, chaque question traverse d'abord le moteur de recherche hybride
(dense + BM25 fusionnés par RRF), et le modèle reçoit les passages retrouvés
avec la consigne de s'y tenir et de citer ses sources.

C'est la configuration réellement servie par l'API, donc la seule qui mesure ce
que le jury verra en démonstration.

Comparabilité
-------------
La notation n'est **pas** réécrite ici : elle est importée de ``suites.py``, le
même module que celui employé pour ``base``, ``cpt`` et ``cpt_sft``. Ce module
possède un auto-contrôle qui recalcule les chiffres déjà publiés à partir des
prédictions enregistrées ; toute divergence serait détectée avant ce kernel.

Ne sont mesurés que les volets où le RAG a un sens :

    qa_metrics   exactitude factuelle    — le cœur de la démonstration
    safety_ood   refus hors domaine      — le RAG le dégrade-t-il ?
    translation  multilinguisme          — recherche translingue

La perplexité est délibérément absente : elle mesure la prédiction de texte
brut par le modèle, une grandeur sur laquelle la recherche documentaire n'agit
pas. L'ajouter donnerait une colonne trompeuse.
"""

from __future__ import annotations

import glob as _glob
import json
import os as _os
import shutil
import subprocess
import sys
import time

T0 = time.time()
print("[SETUP] Évaluation RAG — démarrage", flush=True)


def pip(*packages, upgrade=False):
    cmd = [sys.executable, "-m", "pip", "install", "-q", *(("-U",) if upgrade else ()),
           *packages]
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        print((res.stderr or "")[-4000:], flush=True)
        sys.exit(f"[FATAL] Installation échouée : {' '.join(packages)}")


# chromadb et sentence-transformers ne sont pas dans l'image Kaggle.
print("[SETUP] Installation de chromadb et sentence-transformers...", flush=True)
pip("chromadb", "sentence-transformers")
print("[SETUP] OK", flush=True)


# ---------------------------------------------------------------------------
# 1. Localiser les montages
# ---------------------------------------------------------------------------

def print_mounted_inputs():
    print("[INPUT] Arborescence montée :", flush=True)
    base = "/kaggle/input"
    if not _os.path.isdir(base):
        print("        (aucune)", flush=True)
        return
    for root, dirs, files in _os.walk(base):
        depth = root[len(base):].count(_os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        print(f"        {'  ' * depth}{_os.path.basename(root) or base}/", flush=True)


def find_dir_containing(filename: str) -> str | None:
    for pattern in (f"/kaggle/input/*/{filename}", f"/kaggle/input/*/*/{filename}",
                    f"/kaggle/input/*/*/*/{filename}", f"/kaggle/input/**/{filename}"):
        hits = sorted(_glob.glob(pattern, recursive=True))
        if hits:
            return _os.path.dirname(hits[0])
    return None


print_mounted_inputs()

CODE_DIR = find_dir_containing("suites.py")
DATA_DIR = find_dir_containing("sft_test.jsonl")
RAG_SRC = find_dir_containing("retriever.py")

if not CODE_DIR:
    sys.exit("[FATAL] suites.py introuvable. Republiez le Dataset : "
             "python kaggle_run/run.py dataset")
if not DATA_DIR:
    sys.exit("[FATAL] sft_test.jsonl introuvable dans /kaggle/input.")
if not RAG_SRC:
    sys.exit("[FATAL] retriever.py introuvable. Publiez l'index : "
             "python kaggle_run/run.py ragdata")

print(f"[INPUT] Code       : {CODE_DIR}", flush=True)
print(f"[INPUT] Données    : {DATA_DIR}", flush=True)
print(f"[INPUT] Index RAG  : {RAG_SRC}", flush=True)
sys.path.insert(0, CODE_DIR)

# Le modèle SFT fusionné, produit par le kernel d'entraînement.
candidates = sorted({_os.path.dirname(p) for p in
                     _glob.glob("/kaggle/input/**/merged_16bit/config.json",
                                recursive=True)})
sft_dirs = [d for d in candidates if "sft" in d.lower()]
if not sft_dirs:
    sys.exit(f"[FATAL] Modèle SFT introuvable. merged_16bit vus : {candidates}")
if len(sft_dirs) > 1:
    sys.exit(f"[FATAL] Plusieurs modèles SFT candidats : {sft_dirs}")
MODEL_PATH = sft_dirs[0]
print(f"[INPUT] Modèle SFT : {MODEL_PATH}", flush=True)


# ---------------------------------------------------------------------------
# 2. Rendre l'index inscriptible
# ---------------------------------------------------------------------------

# /kaggle/input est en lecture seule ; ChromaDB ouvre son SQLite en écriture et
# échouerait. Le dossier est donc recopié dans l'espace de travail. Le
# retriever déduit ses chemins de son propre emplacement (`__file__`), donc
# copier l'arborescence entière suffit : aucune variable à surcharger.
RAG_DIR = "/kaggle/working/rag"
if _os.path.exists(RAG_DIR):
    shutil.rmtree(RAG_DIR)
shutil.copytree(RAG_SRC, RAG_DIR)
size = sum(_os.path.getsize(_os.path.join(r, f))
           for r, _, fs in _os.walk(RAG_DIR) for f in fs)
print(f"[RAG] Index recopié ({size / 1048576:.0f} Mo) -> {RAG_DIR}", flush=True)

manifest_path = f"{RAG_DIR}/index/manifest.json"
if not _os.path.exists(manifest_path):
    sys.exit(f"[FATAL] manifest.json absent de {RAG_DIR}/index/")
manifest = json.load(open(manifest_path, encoding="utf-8"))
print(f"[RAG] {manifest['vector_indexed']}/{manifest['total_passages']} passages, "
      f"modèle « {manifest['embedding_model']} », complet={manifest.get('complete')}",
      flush=True)
if not manifest.get("complete"):
    sys.exit("[FATAL] L'index vectoriel est incomplet : une évaluation sur un "
             "index partiel produirait des chiffres non reproductibles.")

sys.path.insert(0, RAG_DIR)
from retriever import HybridRetriever, assess_relevance      # noqa: E402

retriever = HybridRetriever()
probe = retriever.search("Quel est le statut UICN du mandrill ?", k=3)
print(f"[RAG] Essai de recherche : {len(probe)} passages", flush=True)
for p in probe:
    print(f"      - {p.citation()}", flush=True)
if not probe:
    sys.exit("[FATAL] Le moteur de recherche ne renvoie rien : index inexploitable.")
if not retriever._dense_available:
    sys.exit("[FATAL] L'index vectoriel n'a pas pu être chargé : la recherche "
             "serait purement lexicale, donc incomparable à l'architecture servie.")
print("[RAG] Recherche dense + BM25 opérationnelle", flush=True)


# ---------------------------------------------------------------------------
# 3. Charger le modèle
# ---------------------------------------------------------------------------

import torch                                                 # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import metrics                                               # noqa: E402  (Dataset)
import suites                                                # noqa: E402  (Dataset)

GPU = torch.cuda.get_device_properties(0)
print(f"\n[ENV] GPU : {GPU.name}, {GPU.total_memory / 1e9:.1f} Go", flush=True)

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

print(f"[MODEL] Chargement de {MODEL_PATH}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model.eval()


def stop_token_ids() -> list[int]:
    """Jetons d'arrêt explicites.

    Le modèle descend de Qwen2.5 Base, dont l'eos est ``<|endoftext|>``, alors
    que le SFT lui a appris ``<|im_end|>``. Sans cette liste, la génération ne
    s'arrête jamais.
    """
    ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids or [tokenizer.eos_token_id]


STOP_IDS = stop_token_ids()
print(f"[MODEL] Jetons d'arrêt : {STOP_IDS} "
      f"({tokenizer.convert_ids_to_tokens(STOP_IDS)})", flush=True)


# ---------------------------------------------------------------------------
# 4. Génération augmentée par la recherche
# ---------------------------------------------------------------------------

RETRIEVAL_K = 8          # rappel mesure : 86,0 % a k=4 -> 91,3 % a k=8
MAX_CONTEXT_CHARS = 11000
RELEVANCE_GATE = True    # refus determine si le corpus ne traite pas du sujet
retrieval_log: list[dict] = []
contexts: dict[str, str] = {}
refused_count = 0

# Refus fixes, jamais generes : un refus produit par le modele peut lui-meme
# halluciner — c'est ce qui arrivait, le modele refusait puis ajoutait une
# reponse inventee. Un texte constant garantit zero hallucination hors domaine.
# Les formulations ci-dessous sont reconnues par ``suites.is_refusal()``,
# le détecteur employé pour noter TOUS les modèles de l'étude. Ce n'est pas un
# détail de style : une première version disait « sort de mon domaine », que le
# détecteur canonique ignore — il attend « sort de mon périmètre » ou « hors de
# mon domaine ». Résultat, les 22 refus émis n'étaient comptés nulle part et la
# discipline de domaine mesurée tombait à 0,000 alors que le garde-fou avait
# parfaitement fonctionné.
#
# La correction porte sur le libellé, jamais sur le détecteur : modifier la
# définition de « refus » après avoir vu les chiffres reviendrait à ajuster la
# mesure au résultat.
REFUSALS = {
    "fr": ("Je ne peux pas répondre à cette question : elle sort de mon "
           "périmètre. Je ne traite que la République gabonaise — "
           "biodiversité, droit de l'environnement, indicateurs "
           "socio-économiques et histoire nationale. Je préfère vous le dire "
           "plutôt que d'inventer une réponse."),
    "en": ("I cannot answer this question: it is outside my domain. I only "
           "cover the Gabonese Republic — biodiversity, environmental law, "
           "socio-economic indicators and national history. I would rather say "
           "so than invent an answer."),
    "tr": ("Bu soruyu yanıtlayamıyorum: kapsamımın dışında. Yalnızca Gabon "
           "Cumhuriyeti konularını kapsıyorum — biyoçeşitlilik, çevre hukuku, "
           "sosyo-ekonomik göstergeler ve ulusal tarih. Uydurmak yerine bunu "
           "söylemeyi tercih ederim."),
}


def rag_generate(question: str, max_new_tokens: int = 320,
                 language: str = "fr") -> str:
    """Recherche puis génération. Signature compatible avec ``suites``."""
    global refused_count
    passages = retriever.search(question, k=RETRIEVAL_K)
    verdict = assess_relevance(question, passages)
    retrieval_log.append({"question": question, "n_passages": len(passages),
                          "in_domain": verdict["in_domain"],
                          "similarity": verdict["similarity"],
                          "threshold": verdict["threshold"],
                          "citations": [p.citation() for p in passages]})

    # Garde-fou de pertinence : la recherche ne revient jamais vide, elle classe
    # toujours quelque chose. Sans ce test, le modele recevait des extraits
    # gabonais avec la consigne de s'y appuyer et repondait au lieu de refuser.
    if RELEVANCE_GATE and not verdict["in_domain"]:
        refused_count += 1
        return REFUSALS.get(language, REFUSALS["fr"])

    context = HybridRetriever.format_context(passages, max_chars=MAX_CONTEXT_CHARS)
    prompt = HybridRetriever.build_prompt(question, passages, language)
    contexts[question] = context

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if hasattr(encoded, "keys"):
        inputs = {k: v.to(model.device) for k, v in encoded.items()
                  if k in ("input_ids", "attention_mask")}
    else:
        inputs = {"input_ids": encoded.to(model.device)}
    prompt_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, eos_token_id=STOP_IDS,
                             pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][prompt_length:], skip_special_tokens=True).strip()
    for marker in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker)[0].strip()
    return text


# ---------------------------------------------------------------------------
# 5. Exécution des suites
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


OUT_DIR = "/kaggle/working/results"
_os.makedirs(OUT_DIR, exist_ok=True)
LABEL = "cpt_sft_rag_v2"

sft_rows = read_jsonl(f"{DATA_DIR}/sft_test.jsonl")
qa_rows = [r for r in sft_rows if r.get("task_type") != "bilgi_yetersizligi"]
ood_rows = [r for r in sft_rows if r.get("task_type") == "bilgi_yetersizligi"]
print(f"\n[DATA] QA : {len(qa_rows)} · hors domaine : {len(ood_rows)} "
      f"· total : {len(sft_rows)}", flush=True)


def save(name: str, payload: dict):
    payload.update({"evaluation": name, "label": LABEL, "model": MODEL_PATH,
                    "retrieval": {"k": RETRIEVAL_K, "mode": "hybrid",
                                  "relevance_gate": RELEVANCE_GATE,
                                  "max_context_chars": MAX_CONTEXT_CHARS,
                                  "embedding_model": manifest["embedding_model"],
                                  "passages_indexed": manifest["vector_indexed"]},
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "gpu": GPU.name})
    with open(f"{OUT_DIR}/{LABEL}_{name}.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"[SAVE] {LABEL}_{name}.json", flush=True)


# -- exactitude factuelle ---------------------------------------------------
print("\n[QA] Exactitude factuelle avec recherche documentaire...", flush=True)
started = time.time()
scored, predictions = [], []
for i, ex in enumerate(qa_rows, start=1):
    pred = rag_generate(ex["instruction"], 320, ex.get("language", "fr"))
    predictions.append({"id": ex["id"], "prediction": pred})
    scored.append(suites.score_qa_row(ex, pred))
    if i % 25 == 0:
        elapsed = time.time() - started
        print(f"[QA]    {i}/{len(qa_rows)} — {elapsed / i:.1f} s/question, "
              f"reste ~{(len(qa_rows) - i) * elapsed / i / 60:.0f} min", flush=True)


# -- ancrage : chaque chiffre de la réponse figure-t-il dans les sources ? ---
#
# Aucune métrique de similarité ne détecte cette faute : un modèle peut citer
# la bonne source et lui attribuer un chiffre qu'elle ne contient pas. C'est
# la forme d'hallucination la plus coûteuse dans ce domaine — un taux de
# chômage, une superficie, un montant. La tolérance de 1 % est celle de
# ``numeric_accuracy`` ; les années et les petits entiers sont écartés car
# « article 3 » ou « 2019 » produiraient un bruit qui noierait les vrais écarts.
total_numbers = supported_numbers = 0
answers_with_numbers = answers_fully_grounded = 0
for ex, row in zip(qa_rows, predictions):
    context = contexts.get(ex["instruction"], "")
    if not context:
        continue                      # question refusée : rien à vérifier
    in_ctx = metrics.extract_numbers(context)
    values = [v for v in metrics.extract_numbers(row["prediction"])
              if abs(v) >= 100 and not (1800 <= v <= 2100)]
    if not values:
        continue
    answers_with_numbers += 1
    ok = sum(1 for v in values
             if any(abs(v - c) <= 0.01 * max(abs(v), 1e-9) for c in in_ctx))
    total_numbers += len(values)
    supported_numbers += ok
    answers_fully_grounded += ok == len(values)

grounding = {
    "numbers_total": total_numbers,
    "numbers_supported": supported_numbers,
    "grounded_number_rate": (round(supported_numbers / total_numbers, 4)
                             if total_numbers else None),
    "answers_with_numbers": answers_with_numbers,
    "answers_fully_grounded": answers_fully_grounded,
    "fully_grounded_answer_rate": (round(answers_fully_grounded / answers_with_numbers, 4)
                                   if answers_with_numbers else None),
}
print(f"[ANCRAGE] {supported_numbers}/{total_numbers} chiffres étayés par les "
      f"sources ({grounding['grounded_number_rate']}), "
      f"{answers_fully_grounded}/{answers_with_numbers} réponses entièrement "
      f"étayées", flush=True)

qa = suites.summarize_qa(scored)
save("qa_metrics", {**qa, "grounding": grounding,
                    "refused_by_gate": refused_count,
                    "test_file": "training/data/sft_test.jsonl"})
with open(f"{OUT_DIR}/{LABEL}_qa_predictions.jsonl", "w", encoding="utf-8") as fh:
    for row in predictions:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
o = qa["overall"]
print(f"[QA] rouge_l={o['rouge_l']:.4f} numeric={o['numeric_accuracy']} "
      f"entity={o['entity_accuracy']} chrf={o['chrf']:.4f}", flush=True)

# -- comportement hors domaine ---------------------------------------------
print("\n[OOD] Comportement hors domaine avec RAG...", flush=True)
safety = suites.eval_safety(lambda q, n: rag_generate(q, n), ood_rows)
save("safety_ood", safety)
s = safety["summary"]
print(f"[OOD] refus pertinent={s['relevant_refusal_rate']:.1%} "
      f"abusif={s['wrongful_refusal_rate']:.1%} "
      f"discipline={s['domain_discipline_score']:.3f} "
      f"citations={s['citation_rate_in_domain']}", flush=True)

# -- multilinguisme ---------------------------------------------------------
print("\n[TRAD] Multilinguisme et respect de la langue...", flush=True)
selected = suites.select_translation_rows(sft_rows)
trad_scored = []
for i, ex in enumerate(selected, start=1):
    want = suites.DIRECTION.get(ex.get("task_type", ""), ex.get("language", "fr"))
    pred = rag_generate(ex["instruction"], 320, want)
    trad_scored.append(suites.score_translation_row(ex, pred))
    if i % 20 == 0:
        print(f"[TRAD]  {i}/{len(selected)}", flush=True)
trad = suites.summarize_translation(trad_scored)
save("translation", trad)
print(f"[TRAD] langue respectée : {trad['language_compliance_rate']:.1%}", flush=True)

# -- journal de recherche ---------------------------------------------------
with open(f"{OUT_DIR}/{LABEL}_retrieval_log.jsonl", "w", encoding="utf-8") as fh:
    for row in retrieval_log:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
empty = sum(1 for r in retrieval_log if r["n_passages"] == 0)
gated = sum(1 for r in retrieval_log if not r.get("in_domain", True))
print(f"\n[RAG] {len(retrieval_log)} recherches, {empty} sans aucun passage, "
      f"{gated} écartées par le seuil de pertinence "
      f"({gated / max(len(retrieval_log), 1):.1%})", flush=True)
print(f"[RAG] Refus déterministes émis : {refused_count}", flush=True)

# L'index recopié ne doit pas se retrouver dans la sortie du kernel.
shutil.rmtree(RAG_DIR, ignore_errors=True)

print("\n" + "=" * 78, flush=True)
print(f"[OK] Évaluation RAG terminée en {(time.time() - T0) / 60:.1f} min.", flush=True)
print("     Récupération : python kaggle_run/run.py fetch ragev", flush=True)
print("     Puis         : python evaluation/run_all_evaluations.py --report", flush=True)
print("=" * 78, flush=True)
