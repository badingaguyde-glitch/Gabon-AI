#!/usr/bin/env python3
"""cpt_train.py — kernel Kaggle : pré-entraînement continu (CPT / DAPT) de GabonLLM.

Exécuté automatiquement par Kaggle, soumis via ``python kaggle_run/run.py push cpt``.

MODÈLE : Qwen2.5-3B (version Base, pas Instruct)
    Le 3B est retenu plutôt que le 7B pour une raison matérielle précise : le
    poste de soutenance dispose de 7,9 Go de RAM sans GPU. Un 7B quantifié en
    Q4_K_M pèse environ 4,4 Go et saturerait la machine ; un 3B pèse environ
    2 Go et tourne confortablement. Comme l'objet du projet est de démontrer
    l'apport du CPT puis du SFT puis du RAG, la taille du modèle de base ne
    change rien à la validité de la démonstration.

POURQUOI PAS UNSLOTH ICI
    Les notebooks Colab du dépôt utilisent Unsloth, qui exige une compute
    capability ≥ 7.0. Or Kaggle attribue soit un P100 (CC 6.0), soit deux T4
    (CC 7.5), et le type de GPU n'est pas sélectionnable depuis les métadonnées
    du kernel. Ce script utilise donc transformers + peft, compatibles avec
    les deux. Sur un 3B avec des sessions de 12 h, la vitesse n'est pas un
    facteur limitant.

SORTIES (dans /kaggle/working/)
    lora_adapters/        adaptateurs LoRA, légers
    merged_16bit/         modèle fusionné — consommé par le kernel SFT
    cpt_metrics.json      perte et perplexité de validation, à reporter au jury
"""

import json
import os
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# 1. Dépendances
# ---------------------------------------------------------------------------
# L'image Kaggle fournit déjà torch ; on n'installe que ce qui manque et on fige
# les versions pour que le kernel reste reproductible.

print("=" * 78, flush=True)
print("[SETUP] Installation des dépendances...", flush=True)

# IMPORTANT — ne pas figer les versions ici.
#
# Une première version de ce script épinglait transformers==4.44.2,
# bitsandbytes==0.43.3 et consorts. Ces pins, issus d'un environnement plus
# ancien, étaient incompatibles avec l'image Kaggle (Python 3.13, transformers
# récent) : pip échouait, l'échec était avalé par check=False, et le kernel
# plantait cinq minutes plus tard sur
#     ImportError: Using `bitsandbytes` 4-bit quantization requires
#     bitsandbytes >= 0.46.1
# On laisse donc le transformers de l'image en place et on se contente de
# mettre à niveau ce dont on a besoin, en affichant le résultat.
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
from datasets import load_dataset  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402

from trainer_compat import build_training_arguments  # noqa: E402

# ---------------------------------------------------------------------------
# 2. Environnement
# ---------------------------------------------------------------------------

if not torch.cuda.is_available():
    sys.exit("[FATAL] Aucun GPU. Activez l'accélérateur GPU dans les réglages du kernel.")

GPU = torch.cuda.get_device_properties(0)
CAPABILITY = torch.cuda.get_device_capability(0)
# Le bfloat16 exige Ampere (CC >= 8.0). Le P100 et le T4 retombent sur float16.
USE_BF16 = CAPABILITY[0] >= 8

import importlib.metadata as _md  # noqa: E402


def _version(name: str) -> str:
    try:
        return _md.version(name)
    except Exception:
        return "absent"


print(f"[ENV] GPU        : {GPU.name} (CC {CAPABILITY[0]}.{CAPABILITY[1]})", flush=True)
print(f"[ENV] VRAM       : {GPU.total_memory / 1024**3:.1f} Go", flush=True)
print(f"[ENV] Précision  : {'bfloat16' if USE_BF16 else 'float16'}", flush=True)
print(f"[ENV] python     : {sys.version.split()[0]}", flush=True)
# Les versions effectivement chargées sont affichées : c'est ce qui manquait
# pour diagnostiquer l'échec précédent sans relire tout le journal.
for _pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets"):
    print(f"[ENV] {_pkg:<10} : {_version(_pkg)}", flush=True)

MODEL_NAME = "Qwen/Qwen2.5-3B"          # version Base, indispensable pour le CPT
MAX_SEQ_LENGTH = 1024
OUT_DIR = "/kaggle/working"
CKPT_DIR = f"{OUT_DIR}/checkpoints"

if not os.path.isdir(DATA_DIR):
    candidates = os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else []
    sys.exit(f"[FATAL] Dataset absent : {DATA_DIR}\n"
             f"        Entrées disponibles : {candidates}\n"
             f"        Lancez : python kaggle_run/run.py dataset")

# ---------------------------------------------------------------------------
# 3. Modèle de base en 4 bits (QLoRA)
# ---------------------------------------------------------------------------

print("\n[MODEL] Chargement de", MODEL_NAME, flush=True)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if USE_BF16 else torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb,
    device_map={"": 0},
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if USE_BF16 else torch.float16,
)
model.config.use_cache = False           # incompatible avec le gradient checkpointing
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# LoRA sur les modules linéaires, SANS modules_to_save.
#
# La littérature du CPT/DAPT recommande d'entraîner aussi `embed_tokens` et
# `lm_head`, le corpus contenant un vocabulaire de domaine mal représenté
# (toponymes gabonais, binômes latins, intitulés juridiques). Un premier essai
# l'a fait — et PEFT a émis cet avertissement :
#
#   Model has `tie_word_embeddings=True` and a tied layer is part of the
#   adapter [...] This can lead to complications, for example when merging the
#   adapter or converting your model to formats other than safetensors.
#
# Or Qwen2.5-3B a bien des embeddings liés, et toute la chaîne repose sur la
# fusion de l'adaptateur puis sa conversion en GGUF. Le risque porte donc
# exactement sur les deux opérations critiques du projet.
#
# Accessoirement, `modules_to_save` faisait passer les paramètres entraînables
# de ~60 M à 682 M (18 % du modèle), ce qui alourdit la VRAM sur un P100 16 Go
# et ralentit l'entraînement d'autant.
#
# Décision : s'en tenir aux modules linéaires. L'adaptation au domaine se fait
# par les couches d'attention et les MLP, ce qui reste la contribution
# principale du CPT.
lora = LoraConfig(
    r=32,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# ---------------------------------------------------------------------------
# 4. Corpus de domaine
# ---------------------------------------------------------------------------

print("\n[DATA] Chargement du corpus...", flush=True)
train_ds = load_dataset("json", data_files=f"{DATA_DIR}/cpt_train.jsonl", split="train")
val_ds = load_dataset("json", data_files=f"{DATA_DIR}/cpt_validation.jsonl", split="train")
print(f"[DATA] train={len(train_ds)} segments | validation={len(val_ds)} segments", flush=True)


def tokenize(batch):
    # Le token de fin est ajouté explicitement : sans frontière, le modèle
    # apprendrait à enchaîner des documents sans rapport entre eux.
    texts = [t + tokenizer.eos_token for t in batch["text"]]
    return tokenizer(texts, truncation=True, max_length=MAX_SEQ_LENGTH)


train_tok = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names,
                         desc="tokenisation train")
val_tok = val_ds.map(tokenize, batched=True, remove_columns=val_ds.column_names,
                     desc="tokenisation validation")

total_tokens = sum(len(x) for x in train_tok["input_ids"])
print(f"[DATA] Volume réel : {total_tokens / 1e6:.2f} M tokens "
      f"(tokenizer Qwen2.5, tronqué à {MAX_SEQ_LENGTH})", flush=True)

# ---------------------------------------------------------------------------
# 5. Entraînement
# ---------------------------------------------------------------------------

# Le nombre de pas sert à convertir warmup_ratio si la version de transformers
# ne l'accepte plus (voir trainer_compat).
_steps_hint = max(1, len(train_tok) // (2 * 8))

args = build_training_arguments(
    TrainingArguments,
    total_steps_hint=_steps_hint,
    output_dir=CKPT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,            # batch effectif = 16
    per_device_eval_batch_size=2,
    num_train_epochs=1,                       # corpus petit : au-delà, surapprentissage
    learning_rate=5e-5,                       # standard en CPT ; plus haut dégrade le modèle
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,
    optim="paged_adamw_8bit",
    fp16=not USE_BF16,
    bf16=USE_BF16,
    gradient_checkpointing=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=1,                       # l'espace de /kaggle/working est limité
    report_to="none",                         # pas de W&B : le kernel est non interactif
    seed=42,
    dataloader_num_workers=2,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

print("\n" + "=" * 78, flush=True)
print("[TRAIN] Démarrage du pré-entraînement continu", flush=True)
print("=" * 78, flush=True)
started = time.time()
resume = os.path.isdir(CKPT_DIR) and any(
    d.startswith("checkpoint-") for d in os.listdir(CKPT_DIR)
)
result = trainer.train(resume_from_checkpoint=resume)
elapsed = (time.time() - started) / 60

print(f"\n[TRAIN] Durée        : {elapsed:.1f} min", flush=True)
print(f"[TRAIN] Perte finale : {result.metrics['train_loss']:.4f}", flush=True)
print(f"[TRAIN] VRAM max     : {torch.cuda.max_memory_reserved() / 1024**3:.2f} Go", flush=True)

# ---------------------------------------------------------------------------
# 6. Perplexité de validation
# ---------------------------------------------------------------------------

import math  # noqa: E402

metrics = trainer.evaluate()
val_loss = metrics["eval_loss"]
perplexity = math.exp(val_loss)
print(f"\n[EVAL] eval_loss  : {val_loss:.4f}", flush=True)
print(f"[EVAL] perplexité : {perplexity:.3f}", flush=True)

with open(f"{OUT_DIR}/cpt_metrics.json", "w", encoding="utf-8") as f:
    json.dump({
        "stage": "cpt",
        "base_model": MODEL_NAME,
        "gpu": GPU.name,
        "compute_capability": f"{CAPABILITY[0]}.{CAPABILITY[1]}",
        "precision": "bfloat16" if USE_BF16 else "float16",
        "max_seq_length": MAX_SEQ_LENGTH,
        "lora_r": 32,
        "epochs": 1,
        "learning_rate": 5e-5,
        "train_tokens": total_tokens,
        "train_loss": result.metrics["train_loss"],
        "eval_loss": val_loss,
        "perplexity": perplexity,
        "runtime_minutes": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
    }, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# 7. Export
# ---------------------------------------------------------------------------

print("\n[SAVE] Adaptateurs LoRA...", flush=True)
model.save_pretrained(f"{OUT_DIR}/lora_adapters")
tokenizer.save_pretrained(f"{OUT_DIR}/lora_adapters")

# Le kernel SFT consomme ce modèle fusionné via kernel_sources. La fusion se
# fait sur CPU en float16 : fusionner des poids quantifiés en 4 bits dégraderait
# la précision, il faut donc recharger le modèle de base en 16 bits.
print("[SAVE] Fusion des poids en 16 bits (quelques minutes)...", flush=True)
del model, trainer
torch.cuda.empty_cache()

from peft import PeftModel  # noqa: E402

base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True,
)
merged = PeftModel.from_pretrained(base, f"{OUT_DIR}/lora_adapters")
merged = merged.merge_and_unload()
merged.save_pretrained(f"{OUT_DIR}/merged_16bit", safe_serialization=True,
                       max_shard_size="2GB")
tokenizer.save_pretrained(f"{OUT_DIR}/merged_16bit")

# Les checkpoints intermédiaires ne servent plus et occupent plusieurs Go de la
# sortie du kernel ; on les supprime pour laisser la place au modèle fusionné.
import shutil  # noqa: E402
shutil.rmtree(CKPT_DIR, ignore_errors=True)

print("\n" + "=" * 78, flush=True)
print("[OK] GabonLLM-3B-CPT terminé.", flush=True)
print(f"     Perplexité de validation : {perplexity:.3f}", flush=True)
print("     Sorties : lora_adapters/, merged_16bit/, cpt_metrics.json", flush=True)
print("     Étape suivante : python kaggle_run/run.py push sft", flush=True)
print("=" * 78, flush=True)
