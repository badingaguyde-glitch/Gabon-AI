#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Étape 4 — Conversion du modèle SFT fusionné en GGUF Q4_K_M.

Pourquoi une étape séparée
--------------------------
La conversion intégrée au kernel SFT a échoué :

    AttributeError: 'list' object has no attribute 'keys'
      transformers/tokenization_utils_base.py:1210
      _set_model_specific_special_tokens

Cause : `tokenizer.save_pretrained()` sous transformers v5 écrit
`extra_special_tokens` sous forme de **liste** dans `tokenizer_config.json`,
alors que le chargeur de la même version attend un **dictionnaire**. Le
rechargement par `convert_hf_to_gguf.py` casse donc sur un fichier que
transformers vient lui-même d'écrire. Le modèle fusionné est intact ; seul un
fichier de configuration de 2 Ko est malformé.

Ce kernel réparre ce fichier puis refait la conversion. **Il tourne sans GPU** :
la conversion et la quantification sont des opérations purement CPU, donc cette
étape ne consomme pas le quota GPU hebdomadaire.

Second correctif apporté ici
----------------------------
Le kernel SFT construit les chaînes ChatML à la main et n'a jamais affecté
`tokenizer.chat_template`. Le modèle fusionné est donc dépourvu de gabarit. Sans
lui, llama.cpp et Ollama ne savent pas mettre une question en forme et le modèle
répond mal. Le gabarit officiel de Qwen2.5 — identique à celui utilisé pendant
l'entraînement — est réinjecté avant conversion.

Sorties
-------
    GabonLLM-3B-Instruct-v1.Q4_K_M.gguf   (~2 Go, utilisable hors ligne)
    gguf_metrics.json                     (traçabilité : SHA llama.cpp, tailles, test)
    gguf_smoke_test.txt                   (réponse réelle produite par le GGUF)
"""

from __future__ import annotations

import glob as _glob
import hashlib
import json
import os as _os
import shutil
import subprocess
import sys
import time

T0 = time.time()
print("[SETUP] Démarrage de l'étape GGUF", flush=True)


def run(cmd, *, cwd=None, fatal=True, quiet=False):
    """Exécute une commande et s'arrête net en cas d'échec si `fatal`."""
    label = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"[CMD] {label[:160]}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str),
                         capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        print(f"[CMD] code {res.returncode}", flush=True)
        print((res.stdout or "")[-3000:], flush=True)
        print((res.stderr or "")[-6000:], flush=True)
        if fatal:
            sys.exit(f"[FATAL] Commande échouée : {label[:200]}")
    elif not quiet:
        tail = (res.stdout or "").strip().splitlines()[-4:]
        for line in tail:
            print(f"       {line[:160]}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 1. Localiser le modèle fusionné produit par le kernel SFT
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


print_mounted_inputs()

CANDIDATES = []
for pattern in ("/kaggle/input/**/merged_16bit/config.json",):
    CANDIDATES += _glob.glob(pattern, recursive=True)
CANDIDATES = sorted({_os.path.dirname(p) for p in CANDIDATES})

if not CANDIDATES:
    sys.exit("[FATAL] Aucun dossier merged_16bit trouvé dans /kaggle/input. "
             "Le kernel SFT a-t-il bien été ajouté en source ?")

# Le kernel CPT produit lui aussi un merged_16bit : on exige explicitement celui
# du SFT, sinon on quantifierait le mauvais modèle sans s'en apercevoir.
SFT_DIRS = [d for d in CANDIDATES if "sft" in d.lower()]
if not SFT_DIRS:
    sys.exit(f"[FATAL] merged_16bit trouvé(s) mais aucun issu du SFT : {CANDIDATES}")
if len(SFT_DIRS) > 1:
    sys.exit(f"[FATAL] Plusieurs modèles SFT candidats, levée d'ambiguïté requise : {SFT_DIRS}")

SRC = SFT_DIRS[0]
print(f"[MODEL] Modèle SFT fusionné : {SRC}", flush=True)
for name in sorted(_os.listdir(SRC)):
    size = _os.path.getsize(_os.path.join(SRC, name))
    print(f"        {size / 1048576:9.1f} Mo  {name}", flush=True)

WORK = "/kaggle/working"
STAGE = f"{WORK}/model_src"
GGUF_DIR = f"{WORK}/gguf"
_os.makedirs(STAGE, exist_ok=True)
_os.makedirs(GGUF_DIR, exist_ok=True)

# Les poids pèsent ~6 Go. Un lien symbolique évite de les recopier : seuls les
# petits fichiers de configuration, qui doivent être modifiés, sont dupliqués.
weight_bytes = 0
for name in _os.listdir(SRC):
    src_path = _os.path.join(SRC, name)
    dst_path = _os.path.join(STAGE, name)
    if _os.path.exists(dst_path) or _os.path.islink(dst_path):
        continue
    if name.endswith(".safetensors") or name.endswith(".bin"):
        _os.symlink(src_path, dst_path)
        weight_bytes += _os.path.getsize(src_path)
    elif _os.path.isfile(src_path):
        shutil.copy2(src_path, dst_path)
print(f"[MODEL] {weight_bytes / 1073741824:.2f} Go de poids liés, configs copiées",
      flush=True)


# ---------------------------------------------------------------------------
# 2. Réparer tokenizer_config.json et réinjecter le gabarit ChatML
# ---------------------------------------------------------------------------

QWEN_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

CFG_PATH = f"{STAGE}/tokenizer_config.json"
if not _os.path.exists(CFG_PATH):
    sys.exit(f"[FATAL] tokenizer_config.json absent de {SRC}")

with open(CFG_PATH, encoding="utf-8") as fh:
    cfg = json.load(fh)

repairs = []

# Correctif 1 — la cause exacte de l'échec du kernel SFT.
est = cfg.get("extra_special_tokens")
if isinstance(est, list):
    cfg["extra_special_tokens"] = {}
    repairs.append(f"extra_special_tokens : liste({len(est)}) -> dict vide")
elif est is None:
    repairs.append("extra_special_tokens : absent (rien à corriger)")
else:
    repairs.append(f"extra_special_tokens : déjà un {type(est).__name__}")

# Correctif 2 — gabarit de conversation, jamais enregistré par le kernel SFT.
tpl_file = f"{STAGE}/chat_template.jinja"
has_tpl = bool(cfg.get("chat_template")) or _os.path.exists(tpl_file)
if not has_tpl:
    cfg["chat_template"] = QWEN_CHAT_TEMPLATE
    repairs.append("chat_template : absent -> gabarit ChatML Qwen2.5 injecté")
else:
    repairs.append("chat_template : déjà présent")

with open(CFG_PATH, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, ensure_ascii=False, indent=2)

# Correctif 3 — token de fin. Le modèle descend de Qwen2.5-3B **Base**, dont
# l'eos est `<|endoftext|>` (151643). Le SFT lui a appris à terminer par
# `<|im_end|>` (151645). Sans cette correction, le GGUF déclare le mauvais token
# et llama.cpp ne s'arrête jamais de lui-même : le modèle écrit jusqu'à la
# limite puis boucle. Ollama s'en sort grâce au `PARAMETER stop` du Modelfile,
# mais tout autre moteur verrait le défaut.
IM_END_ID = 151645
for fname in ("config.json", "generation_config.json"):
    fpath = f"{STAGE}/{fname}"
    if not _os.path.exists(fpath):
        continue
    with open(fpath, encoding="utf-8") as fh:
        blob = json.load(fh)
    if blob.get("eos_token_id") != IM_END_ID:
        before = blob.get("eos_token_id")
        blob["eos_token_id"] = IM_END_ID
        with open(fpath, "w", encoding="utf-8") as fh:
            json.dump(blob, fh, ensure_ascii=False, indent=2)
        repairs.append(f"{fname} : eos_token_id {before} -> {IM_END_ID} (<|im_end|>)")

for line in repairs:
    print(f"[FIX] {line}", flush=True)


# ---------------------------------------------------------------------------
# 3. Vérifier que le tokenizer se recharge — avant de lancer 20 minutes de calcul
# ---------------------------------------------------------------------------

print("\n[CHECK] Rechargement du tokenizer réparé...", flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"],
    fatal=False, quiet=True)

from transformers import AutoTokenizer  # noqa: E402

try:
    tok = AutoTokenizer.from_pretrained(STAGE, trust_remote_code=True)
except Exception as exc:                                    # pragma: no cover
    sys.exit(f"[FATAL] Le tokenizer ne se recharge toujours pas : {exc!r}")

probe = tok.apply_chat_template(
    [{"role": "system", "content": "Tu es GabonLLM."},
     {"role": "user", "content": "Quel est le statut UICN du mandrill ?"}],
    tokenize=False, add_generation_prompt=True)
print(f"[CHECK] Tokenizer OK — {len(tok)} tokens de vocabulaire", flush=True)
print(f"[CHECK] Gabarit rendu :\n{probe}", flush=True)
if "<|im_start|>assistant" not in probe:
    sys.exit("[FATAL] Le gabarit ChatML ne produit pas l'amorce assistant attendue.")


# ---------------------------------------------------------------------------
# 4. llama.cpp : récupération et compilation (CPU uniquement)
# ---------------------------------------------------------------------------

LCPP = "/tmp/llama.cpp"
if not _os.path.isdir(LCPP):
    run(["git", "clone", "--depth", "1",
         "https://github.com/ggml-org/llama.cpp", LCPP])

sha = run(["git", "rev-parse", "HEAD"], cwd=LCPP, quiet=True).stdout.strip()
print(f"[LCPP] commit {sha}", flush=True)

req = f"{LCPP}/requirements/requirements-convert_hf_to_gguf.txt"
if _os.path.exists(req):
    run([sys.executable, "-m", "pip", "install", "-q", "-r", req], fatal=False)

print("\n[LCPP] Compilation de llama-quantize et llama-cli (CPU)...", flush=True)
run(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF",
     "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF"], cwd=LCPP)
run(["cmake", "--build", "build", "--config", "Release", "-j", "4",
     "--target", "llama-quantize", "llama-cli"], cwd=LCPP)


def find_binary(name):
    hits = _glob.glob(f"{LCPP}/build/**/{name}", recursive=True)
    hits = [h for h in hits if _os.path.isfile(h) and _os.access(h, _os.X_OK)]
    if not hits:
        sys.exit(f"[FATAL] Binaire {name} introuvable après compilation.")
    return hits[0]


QUANTIZE = find_binary("llama-quantize")
CLI = find_binary("llama-cli")
print(f"[LCPP] quantize : {QUANTIZE}", flush=True)
print(f"[LCPP] cli      : {CLI}", flush=True)


# ---------------------------------------------------------------------------
# 5. Conversion F16 puis quantification Q4_K_M
# ---------------------------------------------------------------------------

F16 = f"{GGUF_DIR}/GabonLLM-3B-Instruct-v1.F16.gguf"
Q4 = f"{GGUF_DIR}/GabonLLM-3B-Instruct-v1.Q4_K_M.gguf"

print("\n[GGUF] Conversion HF -> GGUF F16...", flush=True)
run([sys.executable, f"{LCPP}/convert_hf_to_gguf.py", STAGE,
     "--outfile", F16, "--outtype", "f16"])
if not _os.path.exists(F16):
    sys.exit("[FATAL] Le fichier F16 n'a pas été produit.")
print(f"[GGUF] F16 : {_os.path.getsize(F16) / 1073741824:.2f} Go", flush=True)

print("\n[GGUF] Quantification Q4_K_M...", flush=True)
run([QUANTIZE, F16, Q4, "Q4_K_M"])
if not _os.path.exists(Q4):
    sys.exit("[FATAL] Le fichier Q4_K_M n'a pas été produit.")
q4_bytes = _os.path.getsize(Q4)
print(f"[GGUF] Q4_K_M : {q4_bytes / 1073741824:.2f} Go", flush=True)


# ---------------------------------------------------------------------------
# 6. Test de fumée : le GGUF répond-il vraiment ?
# ---------------------------------------------------------------------------

print("\n[TEST] Génération réelle depuis le GGUF quantifié...", flush=True)

# Les options de llama-cli changent d'une version à l'autre : `-no-cnv` a été
# accepté puis retiré. Coder un drapeau en dur fait échouer la vérification sur
# un détail de syntaxe, alors que le modèle, lui, est valide. On interroge donc
# l'aide du binaire compilé et on n'emploie que ce qu'il déclare comprendre.
help_text = subprocess.run([CLI, "--help"], capture_output=True, text=True,
                           errors="replace").stdout or ""
extra_flags = []
for flag in ("--single-turn", "-no-cnv", "--no-display-prompt"):
    if flag in help_text:
        extra_flags.append(flag)
print(f"[TEST] Options retenues pour llama-cli : {extra_flags or '(aucune)'}", flush=True)

QUESTIONS = [
    "Quel est le statut de conservation UICN du mandrill (Mandrillus sphinx) ?",
    "Combien de parcs nationaux compte le Gabon ?",
    "What is the main environmental law of Gabon?",
]
transcript = []
for question in QUESTIONS:
    prompt = (f"<|im_start|>system\nTu es GabonLLM, un assistant spécialisé sur "
              f"la République Gabonaise.<|im_end|>\n"
              f"<|im_start|>user\n{question}<|im_end|>\n"
              f"<|im_start|>assistant\n")
    res = run([CLI, "-m", Q4, "-p", prompt, "-n", "160", "--temp", "0.3",
               "--top-p", "0.9", "--repeat-penalty", "1.1", "-c", "2048",
               "-t", "4", "--no-warmup", *extra_flags], fatal=False, quiet=True)
    answer = (res.stdout or "").replace(prompt, "").strip()
    transcript.append({"question": question, "answer": answer[:1200]})
    print(f"\n[TEST] Q: {question}", flush=True)
    print(f"[TEST] R: {answer[:600]}", flush=True)

with open(f"{WORK}/gguf_smoke_test.txt", "w", encoding="utf-8") as fh:
    for item in transcript:
        fh.write(f"Q: {item['question']}\nR: {item['answer']}\n\n{'-' * 70}\n\n")

non_empty = sum(1 for item in transcript if len(item["answer"]) > 20)
print(f"\n[TEST] {non_empty}/{len(QUESTIONS)} réponses non vides", flush=True)
if non_empty == 0:
    # Volontairement non bloquant. Un premier essai a détruit un GGUF valide de
    # 1,8 Go parce que llama-cli refusait une option : l'échec du harnais de test
    # n'est pas l'échec du modèle. Le fichier est conservé et le défaut signalé.
    print("[TEST] AVERTISSEMENT — aucune réponse produite. Le GGUF est conservé ;",
          flush=True)
    print("[TEST] vérifiez-le localement avec Ollama avant de le diffuser.",
          flush=True)


# ---------------------------------------------------------------------------
# 7. Nettoyage et traçabilité
# ---------------------------------------------------------------------------

sha256 = hashlib.sha256()
with open(Q4, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 20), b""):
        sha256.update(block)

metrics = {
    "source_model": SRC,
    "llama_cpp_commit": sha,
    "gguf_file": _os.path.basename(Q4),
    "gguf_bytes": q4_bytes,
    "gguf_gib": round(q4_bytes / 1073741824, 3),
    "gguf_sha256": sha256.hexdigest(),
    "quantization": "Q4_K_M",
    "repairs": repairs,
    "smoke_test_answers_non_empty": non_empty,
    "smoke_test_total": len(QUESTIONS),
    "duration_minutes": round((time.time() - T0) / 60, 1),
}
with open(f"{WORK}/gguf_metrics.json", "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, ensure_ascii=False, indent=2)
print("\n[SAVE] gguf_metrics.json :", flush=True)
print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)

# Le F16 (~6 Go) a rempli son rôle ; seul le Q4_K_M doit figurer dans la sortie.
_os.remove(F16)
shutil.rmtree(STAGE, ignore_errors=True)

print(f"\n[DONE] Étape GGUF terminée en {metrics['duration_minutes']} min.", flush=True)
