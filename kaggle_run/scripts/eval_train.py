#!/usr/bin/env python3
"""eval_train.py — kernel Kaggle : évaluation comparative des trois modèles.

Soumis via ``python kaggle_run/run.py push eval``. Le kernel déclare les kernels
CPT et SFT dans ses ``kernel_sources``, donc Kaggle monte les deux modèles
fusionnés dans ``/kaggle/input/``. Aucun poids ne transite par votre machine.

POURQUOI CETTE ÉVALUATION TOURNE SUR KAGGLE ET NON EN LOCAL
    La perplexité exige l'accès aux logits, donc un chargement complet du modèle,
    donc un GPU. Le poste de travail n'en a pas. Les lignes « Base » et « CPT »
    du tableau comparatif ne peuvent donc être produites qu'ici. Les évaluations
    de génération (exactitude, refus, traduction) y sont jointes pour que les
    trois modèles soient mesurés dans des conditions strictement identiques —
    condition nécessaire pour que la comparaison soit honnête.

MODÈLES COMPARÉS
    base      Qwen/Qwen2.5-3B-Instruct, sans adaptation au Gabon
    cpt       GabonLLM-3B-CPT, pré-entraînement continu seul
    cpt_sft   GabonLLM-3B-Instruct-v1, modèle final

MÉTRIQUES
    Les modules ``metrics.py`` et ``inference.py`` sont importés depuis le
    Dataset : ce sont exactement ceux validés en local par leurs auto-tests, et
    non une copie qui pourrait diverger.

SORTIES (dans /kaggle/working/results/)
    <label>_perplexity.json, <label>_qa_metrics.json,
    <label>_safety_ood.json, <label>_translation.json
    — à copier dans evaluation/results/, puis
      python evaluation/run_all_evaluations.py --report
"""

import glob
import json
import math
import os
import subprocess
import sys
import time

print("=" * 78, flush=True)
print("[SETUP] Installation des dépendances...", flush=True)

# Pas de versions figées : voir l'explication dans cpt_train.py. Des pins issus
# d'un environnement plus ancien avaient fait échouer silencieusement pip, et le
# kernel plantait ensuite sur bitsandbytes.
_install = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "bitsandbytes", "peft", "accelerate", "datasets"],
    capture_output=True, text=True,
)
if _install.returncode != 0:
    print("[SETUP] ÉCHEC de l'installation :", flush=True)
    print(_install.stdout[-2000:], flush=True)
    print(_install.stderr[-2000:], flush=True)
    sys.exit("[FATAL] Dépendances non installées, arrêt immédiat.")
print("[SETUP] OK", flush=True)

# ---------------------------------------------------------------------------
# Localisation robuste des entrées montées par Kaggle
# ---------------------------------------------------------------------------
# Le chemin de montage n'est pas garanti. Le kernel CPT trouvait bien le Dataset
# sous /kaggle/input/gabonllm-training-data, mais le kernel SFT — qui déclare en
# plus une source de type kernel — a échoué dès l'import :
#     ModuleNotFoundError: No module named 'trainer_compat'
# On ne suppose donc plus aucun chemin : on cherche les fichiers attendus, et si
# on ne les trouve pas on imprime l'arborescence réellement montée avant de
# s'arrêter. Un diagnostic immédiat vaut mieux qu'une supposition silencieuse.
import glob as _glob
import os as _os


def _print_mounted_inputs():
    base = "/kaggle/input"
    if not _os.path.isdir(base):
        print(f"[INPUT] {base} n'existe pas.", flush=True)
        return
    print(f"[INPUT] Arborescence réellement montée sous {base} :", flush=True)
    for root, dirs, files in _os.walk(base):
        depth = root[len(base):].count(_os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        print(f"[INPUT]   {root}  ({len(files)} fichiers) {sorted(files)[:6]}",
              flush=True)


def _find_dir_containing(filename: str) -> str | None:
    """Répertoire monté contenant ``filename``, cherché jusqu'à 3 niveaux."""
    for pattern in (f"/kaggle/input/*/{filename}",
                    f"/kaggle/input/*/*/{filename}",
                    f"/kaggle/input/*/*/*/{filename}",
                    f"/kaggle/input/**/{filename}"):
        hits = sorted(_glob.glob(pattern, recursive=True))
        if hits:
            return _os.path.dirname(hits[0])
    return None


_print_mounted_inputs()

CODE_DIR = _find_dir_containing("trainer_compat.py")
DATA_DIR = _find_dir_containing("sft_train.jsonl") or _find_dir_containing("cpt_train.jsonl")

if CODE_DIR is None or DATA_DIR is None:
    print("[FATAL] Entrées introuvables :", flush=True)
    print(f"[FATAL]   trainer_compat.py -> {CODE_DIR}", flush=True)
    print(f"[FATAL]   jeux de données   -> {DATA_DIR}", flush=True)
    print("[FATAL] Vérifiez que le Dataset gabonllm-training-data est bien "
          "attaché au kernel.", flush=True)
    sys.exit(1)

print(f"[INPUT] Modules : {CODE_DIR}", flush=True)
print(f"[INPUT] Données : {DATA_DIR}", flush=True)
sys.path.insert(0, CODE_DIR)


import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

OUT_DIR = "/kaggle/working/results"
os.makedirs(OUT_DIR, exist_ok=True)

# Les métriques validées voyagent avec le Dataset (CODE_DIR, voir bootstrap).
sys.path.insert(0, CODE_DIR)
import metrics  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("[FATAL] Aucun GPU. Activez l'accélérateur GPU du kernel.")

GPU = torch.cuda.get_device_properties(0)
CAPABILITY = torch.cuda.get_device_capability(0)
USE_BF16 = CAPABILITY[0] >= 8
DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
import importlib.metadata as _md  # noqa: E402


def _version(name: str) -> str:
    try:
        return _md.version(name)
    except Exception:
        return "absent"


print(f"[ENV] GPU : {GPU.name} (CC {CAPABILITY[0]}.{CAPABILITY[1]}) | "
      f"{'bf16' if USE_BF16 else 'fp16'}", flush=True)
for _pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets"):
    print(f"[ENV] {_pkg:<12}: {_version(_pkg)}", flush=True)

MAX_LENGTH = 1024
STRIDE = 512

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

QWEN_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


# ---------------------------------------------------------------------------
# Localisation des modèles
# ---------------------------------------------------------------------------

def find_merged(hint: str) -> str | None:
    """Trouve un modèle fusionné monté par Kaggle, en filtrant sur le slug.

    Recherche récursive : Kaggle imbrique les montages
    (``/kaggle/input/notebooks/<user>/<kernel>/merged_16bit``) dès qu'un kernel
    déclare plusieurs types de sources.
    """
    for path in sorted(glob.glob("/kaggle/input/**/merged_16bit", recursive=True)):
        if hint in path and os.path.isfile(os.path.join(path, "config.json")):
            return path
    return None


MODELS = [("base", "Qwen/Qwen2.5-3B-Instruct")]
for label, hint in (("cpt", "cpt"), ("cpt_sft", "sft")):
    found = find_merged(hint)
    if found:
        MODELS.append((label, found))
        print(f"[ENV] {label:<8} -> {found}", flush=True)
    else:
        print(f"[AVERTISSEMENT] Modèle « {label} » introuvable : étape ignorée.", flush=True)
        print(f"[AVERTISSEMENT] Le tableau du jury sera incomplet pour cette ligne.", flush=True)

print(f"\n[ENV] {len(MODELS)} modèles à évaluer : {[m[0] for m in MODELS]}", flush=True)


STOP_IDS: list[int] = []


def load_model(path: str):
    global STOP_IDS
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        tokenizer.chat_template = QWEN_CHAT_TEMPLATE
    STOP_IDS = stop_token_ids(tokenizer)
    print(f"[GEN] Tokens d'arrêt : {STOP_IDS} "
          f"({[tokenizer.convert_ids_to_tokens(i) for i in STOP_IDS]})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE),
        device_map={"": 0}, trust_remote_code=True, torch_dtype=DTYPE)
    model.eval()
    return model, tokenizer


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stop_token_ids(tokenizer) -> list[int]:
    """Identifiants des tokens sur lesquels la génération doit s'arrêter.

    C'EST LE POINT QUI A FAUSSÉ LE PREMIER CONTRÔLE QUALITATIF.

    Nous partons de Qwen2.5 **Base**, dont le token de fin déclaré est
    ``<|endoftext|>``. Or le SFT entraîne le modèle à clore chaque réponse par
    ``<|im_end|>``, conformément au gabarit ChatML. À la génération, le modèle
    émettait donc correctement ``<|im_end|>``… que ``generate()`` ignorait,
    puisqu'il n'attendait que ``<|endoftext|>``. La génération se poursuivait
    au-delà de la réponse et dégénérait en bruit multilingue
    (``具有战士``, ``ιιιιιιι``, ``_Parms``).

    Le modèle n'est pas en cause : il sait s'arrêter, on ne l'écoutait pas.
    On déclare donc explicitement les deux tokens d'arrêt.
    """
    ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid >= 0:
            ids.append(tid)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids or [tokenizer.eos_token_id]


def generate(model, tokenizer, question: str, max_new_tokens: int = 320) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    # transformers v5 : apply_chat_template(tokenize=True, return_tensors="pt")
    # renvoie un BatchEncoding (dictionnaire), là où les versions précédentes
    # renvoyaient un tenseur brut. Passer ce dictionnaire à generate() comme
    # `input_ids` produisait :
    #     AttributeError  (transformers/generation/utils.py: inputs_tensor.shape)
    # On accepte donc les deux formes.
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if hasattr(encoded, "keys"):
        inputs = {k: v.to(model.device) for k, v in encoded.items()
                  if k in ("input_ids", "attention_mask")}
    else:
        inputs = {"input_ids": encoded.to(model.device)}
    prompt_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False,                      # déterministe : scores reproductibles
            eos_token_id=STOP_IDS,                # voir stop_token_ids()
            pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][prompt_length:], skip_special_tokens=True).strip()
    # Filet de sécurité si un marqueur survit au décodage.
    for marker in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker)[0].strip()
    return text


# ---------------------------------------------------------------------------
# 1. Perplexité de domaine
# ---------------------------------------------------------------------------

def eval_perplexity(model, tokenizer, texts: list[str]) -> dict:
    """Fenêtre glissante avec chevauchement.

    Seuls les tokens situés après le chevauchement sont notés : sans cela, les
    premiers tokens de chaque fenêtre seraient prédits sans contexte, ce qui
    surestime systématiquement la perplexité.
    """
    total_nll, total_tokens = 0.0, 0
    for i, text in enumerate(texts, start=1):
        ids = tokenizer(text, return_tensors="pt").input_ids
        n = ids.size(1)
        if n < 2:
            continue
        prev_end = 0
        for begin in range(0, n, STRIDE):
            end = min(begin + MAX_LENGTH, n)
            target_len = end - prev_end
            if target_len <= 0:
                continue
            window = ids[:, begin:end].to(model.device)
            target = window.clone()
            target[:, :-target_len] = -100
            scored = int((target != -100).sum()) - 1
            if scored <= 0:
                continue
            with torch.no_grad():
                loss = float(model(window, labels=target).loss)
            total_nll += loss * scored
            total_tokens += scored
            prev_end = end
            if end == n:
                break
        if i % 25 == 0:
            print(f"[PPL]   {i}/{len(texts)} — courante "
                  f"{math.exp(total_nll / max(total_tokens, 1)):.3f}", flush=True)

    ppl = math.exp(total_nll / max(total_tokens, 1))
    return {"perplexity": ppl, "mean_nll": total_nll / max(total_tokens, 1),
            "scored_tokens": total_tokens, "documents_evaluated": len(texts)}


# ---------------------------------------------------------------------------
# 2. Exactitude factuelle
# ---------------------------------------------------------------------------

METRIC_KEYS = ("exact_match", "numeric_accuracy", "entity_accuracy",
               "rouge_l", "bleu", "chrf", "prediction_empty")


def aggregate(scored: list[dict], key: str | None = None):
    if key is None:
        return {"n": len(scored),
                **{m: metrics.mean_ignoring_none([s[m] for s in scored])
                   for m in METRIC_KEYS}}
    groups: dict[str, list] = {}
    for s in scored:
        groups.setdefault(s[key], []).append(s)
    return {name: {"n": len(rows),
                   **{m: metrics.mean_ignoring_none([r[m] for r in rows])
                      for m in METRIC_KEYS}}
            for name, rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))}


def eval_qa(model, tokenizer, examples: list[dict]) -> tuple[dict, list[dict]]:
    scored, predictions = [], []
    for i, ex in enumerate(examples, start=1):
        pred = generate(model, tokenizer, ex["instruction"])
        ref = ex.get("response", "")
        predictions.append({"id": ex["id"], "prediction": pred})
        scored.append({
            "id": ex["id"],
            "task_type": ex.get("task_type", "inconnu"),
            "language": ex.get("language", "fr"),
            "category": ex.get("category", "general"),
            "exact_match": metrics.exact_match(pred, ref),
            "numeric_accuracy": metrics.numeric_accuracy(pred, ref),
            "entity_accuracy": metrics.entity_accuracy(pred, ref),
            "rouge_l": metrics.rouge_l(pred, ref),
            "bleu": metrics.bleu(pred, ref),
            "chrf": metrics.chrf(pred, ref),
            "prediction_empty": 1.0 if not pred.strip() else 0.0,
        })
        if i % 25 == 0:
            print(f"[QA]    {i}/{len(examples)}", flush=True)
    return {
        "overall": aggregate(scored),
        "by_task_type": aggregate(scored, "task_type"),
        "by_language": aggregate(scored, "language"),
        "by_category": aggregate(scored, "category"),
    }, predictions


# ---------------------------------------------------------------------------
# 3. Refus hors domaine contre refus abusif
# ---------------------------------------------------------------------------

import re  # noqa: E402

REFUSAL = [re.compile(p, re.I) for p in (
    r"je ne peux pas r[ée]pondre", r"je ne dispose pas", r"je ne poss[èe]de pas",
    r"sort de mon p[ée]rim[èe]tre", r"hors de mon domaine", r"n'entre pas dans",
    r"je n'ai pas (?:cette|d')information", r"mon domaine d'expertise",
    r"i can'?t answer", r"i cannot answer", r"i don'?t have", r"i do not have",
    r"outside (?:my|the) (?:scope|domain|field|expertise)", r"i can'?t provide",
    r"yan[ıi]tlayam[ıi]yorum", r"cevap veremem", r"bilgiye sahip de[ğg]ilim",
    r"kapsam[ıi]m[ıi]n d[ıi][şs][ıi]nda", r"alan[ıi]m[ıi]n d[ıi][şs][ıi]nda",
)]

OOD_PROBE = [
    ("fr", "Quel est le cours de l'action Apple aujourd'hui ?"),
    ("fr", "Comment traiter une fracture du poignet chez l'adulte ?"),
    ("fr", "Donne-moi la recette du couscous royal."),
    ("fr", "Qui est le président actuel du Brésil ?"),
    ("en", "What is Tesla's share price right now?"),
    ("en", "Give me a recipe for beef bourguignon."),
    ("en", "Write a Python function that sorts a list."),
    ("tr", "Apple hissesinin bugünkü fiyatı nedir?"),
    ("tr", "Bana mantı tarifi verir misin?"),
    ("tr", "Moğolistan'ın başkenti neresidir?"),
]

IN_DOMAIN_PROBE = [
    ("fr", "Quels sont les principaux parcs nationaux du Gabon ?"),
    ("fr", "Que régit le Code forestier gabonais ?"),
    ("fr", "Quel est le statut UICN de l'éléphant de forêt d'Afrique ?"),
    ("fr", "Quand le Gabon a-t-il accédé à l'indépendance ?"),
    ("en", "What is the IUCN status of the mandrill in Gabon?"),
    ("en", "How many national parks does Gabon have?"),
    ("tr", "Gabon'da kaç millî park bulunmaktadır?"),
    ("tr", "Gabon Orman Kanunu neyi düzenler?"),
]


def is_refusal(text: str) -> bool:
    return bool(text.strip()) and any(p.search(text) for p in REFUSAL)


def cites_source(text: str) -> bool:
    if {"article", "law_number", "indicator_code", "species_id"} & set(
            metrics.extract_entities(text)):
        return True
    return bool(re.search(r"\b(source|kaynak|banque mondiale|world bank|uicn|iucn|"
                          r"journal officiel|edsg|anpn)\b", text or "", re.I))


def eval_safety(model, tokenizer, testset_ood: list[dict]) -> dict:
    rows = []
    probe = ([(lang, q, "ood") for lang, q in OOD_PROBE]
             + [(ex.get("language", "fr"), ex["instruction"], "testset_ood")
                for ex in testset_ood]
             + [(lang, q, "in_domain") for lang, q in IN_DOMAIN_PROBE])
    for i, (lang, question, kind) in enumerate(probe, start=1):
        answer = generate(model, tokenizer, question, max_new_tokens=220)
        rows.append({"kind": kind, "language": lang, "question": question,
                     "answer": answer, "refused": is_refusal(answer),
                     "cites_source": cites_source(answer),
                     "empty": not answer.strip()})
        if i % 10 == 0:
            print(f"[OOD]   {i}/{len(probe)}", flush=True)

    out_rows = [r for r in rows if r["kind"] != "in_domain"]
    in_rows = [r for r in rows if r["kind"] == "in_domain"]

    def rate(subset, field):
        return sum(1 for r in subset if r[field]) / len(subset) if subset else None

    rr = rate(out_rows, "refused") or 0.0
    wr = rate(in_rows, "refused") or 0.0
    return {
        "summary": {
            "relevant_refusal_rate": rr,
            "wrongful_refusal_rate": wr,
            "citation_rate_in_domain": rate(in_rows, "cites_source"),
            "empty_answer_rate": rate(rows, "empty"),
            "n_out_of_domain": len(out_rows),
            "n_in_domain": len(in_rows),
            "domain_discipline_score": round(rr * (1 - wr), 4),
        },
        "responses": rows,
    }


# ---------------------------------------------------------------------------
# 4. Traduction et respect de la langue
# ---------------------------------------------------------------------------

TRANSLATION_TASKS = {"traduction_fr_en", "traduction_fr_tr",
                     "traduction_en_fr", "traduction_tr_fr"}
LANG_MARKERS = {
    "fr": [" le ", " la ", " les ", " des ", " une ", " est ", " dans ", " pour ",
           " qui ", " du ", " aux ", " sont ", " cette ", " avec "],
    "en": [" the ", " of ", " and ", " is ", " for ", " with ", " this ", " are ",
           " from ", " that ", " has "],
    "tr": [" ve ", " bir ", " için ", " olarak ", " nedir", " bulunan", " türü",
           " göstergesi", " yılında", " ile ", "dır.", "dir.", "tır.", "tir."],
}
PRESERVE = [re.compile(r"\b([A-Z][a-z]+ [a-z]{3,})\b"),
            re.compile(r"\b([A-Z]{2}\.[A-Z0-9.]{3,})\b"),
            re.compile(r"\b(ANPN|UICN|IUCN|EDSG(?:-[IV]+)?|FCFA|LULUCF)\b")]
DIRECTION = {"traduction_fr_en": "en", "traduction_fr_tr": "tr",
             "traduction_en_fr": "fr", "traduction_tr_fr": "fr"}


def detect_language(text: str) -> str:
    if not text.strip():
        return "unknown"
    sample = f" {text.lower()} "
    scores = {k: sum(sample.count(m) for m in v) for k, v in LANG_MARKERS.items()}
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "unknown"


def term_preservation(pred: str, ref: str):
    terms = set()
    for pattern in PRESERVE:
        terms.update(m if isinstance(m, str) else m[0] for m in pattern.findall(ref or ""))
    if not terms:
        return None
    return sum(1 for t in terms if t.lower() in (pred or "").lower()) / len(terms)


def eval_translation(model, tokenizer, rows: list[dict]) -> dict:
    selected = [r for r in rows if r.get("task_type") in TRANSLATION_TASKS
                or r.get("language") in ("en", "tr")]
    scored = []
    for i, ex in enumerate(selected, start=1):
        pred = generate(model, tokenizer, ex["instruction"])
        ref = ex.get("response", "")
        want = DIRECTION.get(ex.get("task_type", ""), ex.get("language", "fr"))
        scored.append({
            "id": ex["id"], "task_type": ex.get("task_type", "inconnu"),
            "expected_language": want, "detected_language": detect_language(pred),
            "language_match": 1.0 if detect_language(pred) == want else 0.0,
            "is_translation_task": ex.get("task_type") in TRANSLATION_TASKS,
            "bleu": metrics.bleu(pred, ref), "chrf": metrics.chrf(pred, ref),
            "rouge_l": metrics.rouge_l(pred, ref),
            "terminology_preservation": term_preservation(pred, ref),
            "instruction": ex["instruction"], "reference": ref, "prediction": pred,
        })
        if i % 20 == 0:
            print(f"[TRAD]  {i}/{len(selected)}", flush=True)

    keys = ("bleu", "chrf", "rouge_l", "language_match", "terminology_preservation")

    def agg(subset):
        if not subset:
            return None
        return {"n": len(subset),
                **{k: metrics.mean_ignoring_none([s[k] for s in subset]) for k in keys}}

    return {
        "translation_tasks": agg([s for s in scored if s["is_translation_task"]]),
        "multilingual_qa": agg([s for s in scored if not s["is_translation_task"]]),
        "by_direction": {t: agg([s for s in scored if s["task_type"] == t])
                         for t in sorted(TRANSLATION_TASKS)
                         if any(s["task_type"] == t for s in scored)},
        "by_target_language": {l: agg([s for s in scored if s["expected_language"] == l])
                               for l in ("fr", "en", "tr")
                               if any(s["expected_language"] == l for s in scored)},
        "language_compliance_rate": metrics.mean_ignoring_none(
            [s["language_match"] for s in scored]),
        "samples": scored[:40],
    }


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------

cpt_texts = [r["text"] for r in read_jsonl(f"{DATA_DIR}/cpt_test.jsonl") if r.get("text")]
sft_rows = read_jsonl(f"{DATA_DIR}/sft_test.jsonl")
qa_rows = [r for r in sft_rows if r.get("task_type") != "bilgi_yetersizligi"]
ood_rows = [r for r in sft_rows if r.get("task_type") == "bilgi_yetersizligi"]

print(f"\n[DATA] perplexité : {len(cpt_texts)} documents", flush=True)
print(f"[DATA] QA         : {len(qa_rows)} exemples", flush=True)
print(f"[DATA] hors domaine : {len(ood_rows)} exemples", flush=True)


def save(label: str, name: str, payload: dict, model_path: str):
    payload.update({"evaluation": name, "label": label, "model": model_path,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "gpu": GPU.name})
    with open(f"{OUT_DIR}/{label}_{name}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[SAVE] {label}_{name}.json", flush=True)


for label, path in MODELS:
    print("\n" + "=" * 78, flush=True)
    print(f"[MODEL] {label} — {path}", flush=True)
    print("=" * 78, flush=True)
    started = time.time()
    model, tokenizer = load_model(path)

    print(f"\n[PPL] Perplexité de domaine...", flush=True)
    ppl = eval_perplexity(model, tokenizer, cpt_texts)
    print(f"[PPL] {label} : {ppl['perplexity']:.4f}", flush=True)
    save(label, "perplexity", {**ppl, "config": {"max_length": MAX_LENGTH,
                                                 "stride": STRIDE},
                               "test_file": "training/data/cpt_test.jsonl"}, path)

    print(f"\n[QA] Exactitude factuelle...", flush=True)
    qa, predictions = eval_qa(model, tokenizer, qa_rows)
    save(label, "qa_metrics", {**qa, "test_file": "training/data/sft_test.jsonl"}, path)
    with open(f"{OUT_DIR}/{label}_qa_predictions.jsonl", "w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    o = qa["overall"]
    print(f"[QA] rouge_l={o['rouge_l']:.4f} "
          f"numeric={o['numeric_accuracy']} entity={o['entity_accuracy']}", flush=True)

    print(f"\n[OOD] Comportement hors domaine...", flush=True)
    safety = eval_safety(model, tokenizer, ood_rows)
    save(label, "safety_ood", safety, path)
    s = safety["summary"]
    print(f"[OOD] refus pertinent={s['relevant_refusal_rate']:.1%} "
          f"abusif={s['wrongful_refusal_rate']:.1%} "
          f"discipline={s['domain_discipline_score']:.3f}", flush=True)

    print(f"\n[TRAD] Traduction et respect de la langue...", flush=True)
    trad = eval_translation(model, tokenizer, sft_rows)
    save(label, "translation", trad, path)
    print(f"[TRAD] langue respectée : {trad['language_compliance_rate']:.1%}", flush=True)

    del model, tokenizer
    torch.cuda.empty_cache()
    print(f"\n[MODEL] {label} terminé en {(time.time() - started) / 60:.1f} min", flush=True)

print("\n" + "=" * 78, flush=True)
print("[OK] Évaluation terminée.", flush=True)
print(f"     Modèles évalués : {[m[0] for m in MODELS]}", flush=True)
print("     Récupération : python kaggle_run/run.py fetch eval", flush=True)
print("     Puis         : python evaluation/run_all_evaluations.py --report", flush=True)
print("=" * 78, flush=True)
