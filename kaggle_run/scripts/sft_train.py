#!/usr/bin/env python3
"""sft_train.py — kernel Kaggle : fine-tuning supervisé (SFT) de GabonLLM.

Soumis via ``python kaggle_run/run.py push sft``. Le kernel déclare le kernel CPT
dans ses ``kernel_sources``, donc Kaggle monte le modèle fusionné dans
``/kaggle/input/gabonllm-cpt/merged_16bit`` — rien ne transite par votre machine.

CE QUE CETTE ÉTAPE APPREND AU MODÈLE
    1. Dialoguer : suivre une instruction, au lieu de compléter du texte.
    2. Citer ses sources : code d'indicateur, numéro d'article, identifiant d'espèce.
    3. Refuser poliment hors domaine (`bilgi_yetersizligi`) plutôt qu'halluciner.
    4. Répondre en français, en anglais ou en turc selon la demande.

PERTE CALCULÉE SUR LES SEULES RÉPONSES, SANS TRL
    Une première version utilisait ``trl.SFTTrainer`` et
    ``DataCollatorForCompletionOnlyLM``. L'API de TRL a changé plusieurs fois
    (``tokenizer`` renommé ``processing_class``, ``dataset_text_field`` et
    ``max_seq_length`` déplacés dans ``SFTConfig``), et la version présente sur
    l'image Kaggle n'est pas garantie. Le masquage est donc fait explicitement
    ici : pour chaque exemple, on tokenise d'une part le préfixe
    (système + question + amorce de réponse) et d'autre part le dialogue complet,
    puis on met à -100 les étiquettes du préfixe. C'est exact, vérifiable, et
    indépendant de toute version de bibliothèque.

    Sans ce masquage, le modèle consacrerait une part importante de sa capacité à
    apprendre à *générer les questions* du jeu de données, ce qui dégrade les
    réponses et produit un modèle enclin à poser des questions au lieu d'y
    répondre.

SORTIES (dans /kaggle/working/)
    lora_adapters/                adaptateurs LoRA
    merged_16bit/                 modèle fusionné
    gguf/*.gguf                   quantification Q4_K_M pour Ollama
    sft_metrics.json              métriques
    qualitative_samples.json      les quatre comportements testés, pour la soutenance
"""

import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

print("=" * 78, flush=True)
print("[SETUP] Installation des dépendances...", flush=True)

# Pas de versions figées : voir l'explication dans cpt_train.py. TRL n'est
# volontairement pas installé, le masquage étant fait à la main plus bas.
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
    Trainer, TrainingArguments,
)
from peft import (  # noqa: E402
    LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training,
)

from trainer_compat import build_training_arguments  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Environnement
# ---------------------------------------------------------------------------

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


print(f"[ENV] GPU       : {GPU.name} (CC {CAPABILITY[0]}.{CAPABILITY[1]})", flush=True)
print(f"[ENV] Précision : {'bfloat16' if USE_BF16 else 'float16'}", flush=True)
print(f"[ENV] python    : {sys.version.split()[0]}", flush=True)
for _pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets"):
    print(f"[ENV] {_pkg:<10}: {_version(_pkg)}", flush=True)

OUT_DIR = "/kaggle/working"
CKPT_DIR = f"{OUT_DIR}/checkpoints"
MAX_SEQ_LENGTH = 1024
FALLBACK_BASE = "Qwen/Qwen2.5-3B"

if not os.path.isdir(DATA_DIR):
    sys.exit(f"[FATAL] Dataset absent : {DATA_DIR}")


def locate_cpt_model() -> tuple[str, bool]:
    """Trouve le modèle issu du CPT, avec repli explicite s'il est absent.

    La recherche est RÉCURSIVE, et ce n'est pas un détail. Un premier essai
    utilisait des motifs à profondeur fixe (``/kaggle/input/*/merged_16bit``).
    Or Kaggle imbrique les montages dès qu'un kernel a plusieurs types de
    sources :

        /kaggle/input/datasets/<user>/<dataset>/        (3 niveaux)
        /kaggle/input/notebooks/<user>/<kernel>/...     (4 niveaux)

    Le modèle CPT se trouvait donc un niveau trop profond, le script est reparti
    du modèle de base, et l'exécution a produit un « SFT seul » au lieu du
    « CPT + SFT » attendu — 100 minutes de GPU pour un résultat inexploitable.
    """
    hits = sorted(glob.glob("/kaggle/input/**/merged_16bit", recursive=True))
    for path in hits:
        if os.path.isfile(os.path.join(path, "config.json")):
            return path, True
    # Repli : un dossier contenant directement les poids, sans le nom attendu.
    for index in sorted(glob.glob("/kaggle/input/**/model.safetensors.index.json",
                                  recursive=True)):
        folder = os.path.dirname(index)
        if os.path.isfile(os.path.join(folder, "config.json")):
            return folder, True
    return FALLBACK_BASE, False


BASE_MODEL, FROM_CPT = locate_cpt_model()
if FROM_CPT:
    print(f"[ENV] Modèle CPT : {BASE_MODEL}", flush=True)
else:
    # ARRÊT IMMÉDIAT, et non repli silencieux.
    #
    # Une version antérieure se repliait sur le modèle de base en imprimant un
    # avertissement. Résultat : 100 minutes de GPU consommées pour produire un
    # « SFT seul » inexploitable, puisque toute la démonstration du projet
    # repose sur la comparaison « CPT + SFT » contre « CPT seul ». Mieux vaut
    # échouer en deux minutes avec un diagnostic qu'aboutir à un résultat faux.
    print("[FATAL] " + "!" * 62, flush=True)
    print("[FATAL] Modèle CPT introuvable sous /kaggle/input/.", flush=True)
    print("[FATAL] Poursuivre produirait un « SFT seul » au lieu du « CPT + SFT »", flush=True)
    print("[FATAL] attendu : la comparaison du jury serait faussée.", flush=True)
    print("[FATAL] " + "!" * 62, flush=True)
    print("[FATAL] Dossiers merged_16bit trouvés : "
          f"{sorted(glob.glob('/kaggle/input/**/merged_16bit', recursive=True))}", flush=True)
    print("[FATAL] Vérifiez que le kernel gabonllm-cpt est au statut 'complete'", flush=True)
    print("[FATAL] et qu'il figure bien dans kernel_sources.", flush=True)
    print("[FATAL] Pour forcer malgré tout : variable ALLOW_SFT_WITHOUT_CPT=1.", flush=True)
    if os.environ.get("ALLOW_SFT_WITHOUT_CPT") != "1":
        sys.exit(1)
    print("[FATAL] ALLOW_SFT_WITHOUT_CPT=1 : poursuite forcée.", flush=True)

# ---------------------------------------------------------------------------
# 2. Modèle et tokenizer
# ---------------------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("\n[MODEL] Chargement en 4 bits...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE),
    device_map={"": 0},
    trust_remote_code=True,
    torch_dtype=DTYPE,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# Rang plus faible qu'au CPT : on ajuste un comportement, pas des connaissances.
# Les embeddings ne sont pas réentraînés — le vocabulaire de domaine a déjà été
# adapté pendant le CPT.
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
))
model.print_trainable_parameters()

# ---------------------------------------------------------------------------
# 3. Mise en forme ChatML et masquage de la perte
# ---------------------------------------------------------------------------

# Gabarit ChatML officiel de Qwen2.5, écrit explicitement : le modèle issu du CPT
# part d'une version Base, dépourvue de chat_template. Si le gabarit
# d'entraînement différait de celui qu'appliquent Ollama et transformers à
# l'inférence, le modèle répondrait mal une fois servi.
IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def render_prefix(system: str, user: str) -> str:
    return (f"{IM_START}system\n{system}{IM_END}\n"
            f"{IM_START}user\n{user}{IM_END}\n"
            f"{IM_START}assistant\n")


def build_example(messages: list[dict]) -> dict | None:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    if not user or not assistant:
        return None

    prefix = render_prefix(system, user)
    full = prefix + assistant + IM_END

    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:MAX_SEQ_LENGTH]

    # Si la troncature a mangé toute la réponse, l'exemple n'apprend rien.
    if len(prefix_ids) >= len(full_ids):
        return None

    labels = list(full_ids)
    for i in range(min(len(prefix_ids), len(labels))):
        labels[i] = -100
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids),
            "labels": labels}


def prepare(split: str):
    raw = load_dataset("json", data_files=f"{DATA_DIR}/sft_{split}.jsonl", split="train")
    rows, skipped = [], 0
    for item in raw:
        built = build_example(item["messages"])
        if built is None:
            skipped += 1
            continue
        rows.append(built)
    print(f"[DATA] {split:<10} : {len(rows)} exemples ({skipped} écartés)", flush=True)
    from datasets import Dataset
    return Dataset.from_list(rows), raw


print("\n[DATA] Chargement du jeu d'instructions...", flush=True)
train_ds, train_raw = prepare("train")
val_ds, val_raw = prepare("validation")

from collections import Counter  # noqa: E402
print(f"[DATA] Langues (train) : {dict(Counter(train_raw['language']))}", flush=True)
print(f"[DATA] Langues (val)   : {dict(Counter(val_raw['language']))}", flush=True)

# Contrôle du masquage : c'est la preuve, vérifiable par le jury, que la perte ne
# porte que sur les réponses de l'assistant.
sample = train_ds[0]
masked = sum(1 for t in sample["labels"] if t == -100)
total = len(sample["labels"])
print(f"\n[MASK] Tokens masqués (invite)    : {masked}/{total} ({masked / total:.1%})",
      flush=True)
print(f"[MASK] Tokens entraînés (réponse) : {total - masked}", flush=True)
print("[MASK] Partie effectivement entraînée :", flush=True)
print(tokenizer.decode([t for t in sample["labels"] if t != -100])[:400], flush=True)

class PaddingCollator:
    """Remplissage par lot, écrit à la main.

    ``DataCollatorForSeq2Seq`` ferait le travail, mais transformers v5 a renommé
    l'argument ``tokenizer`` en ``processing_class`` sur plusieurs classes et
    l'image Kaggle évolue sans préavis. C'est exactement le type de dépendance
    qui a déjà fait échouer deux kernels ici. Dix lignes sans dépendance de
    version valent mieux qu'un import fragile.

    Les étiquettes sont remplies avec -100 (ignoré par la perte), les entrées
    avec le token de remplissage, et le masque d'attention avec 0.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        longest = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            gap = longest - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_token_id] * gap)
            batch["attention_mask"].append(f["attention_mask"] + [0] * gap)
            batch["labels"].append(f["labels"] + [-100] * gap)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


collator = PaddingCollator(tokenizer.pad_token_id)

# Vérification immédiate : un lot mal formé doit échouer ici, en une seconde,
# et non après vingt minutes de chargement de modèle.
_probe = collator([train_ds[0], train_ds[min(1, len(train_ds) - 1)]])
print(f"[COLLATOR] lot de test : input_ids {tuple(_probe['input_ids'].shape)}, "
      f"labels {tuple(_probe['labels'].shape)}, "
      f"masqués {int((_probe['labels'] == -100).sum())}", flush=True)

# ---------------------------------------------------------------------------
# 4. Entraînement
# ---------------------------------------------------------------------------

_steps_hint = max(1, len(train_ds) // (2 * 8) * 2)   # 2 epoques

args = build_training_arguments(
    TrainingArguments,
    total_steps_hint=_steps_hint,
    output_dir=CKPT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,        # batch effectif = 16
    per_device_eval_batch_size=2,
    num_train_epochs=2,                   # 3 époques surapprennent sur ~4 300 exemples
    learning_rate=2e-4,                   # usuel en SFT LoRA, bien plus haut qu'au CPT
    lr_scheduler_type="linear",
    warmup_steps=20,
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
    save_total_limit=1,
    report_to="none",                     # kernel non interactif : W&B bloquerait
    seed=42,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
)

print("\n" + "=" * 78, flush=True)
print("[TRAIN] Démarrage du fine-tuning supervisé", flush=True)
print("=" * 78, flush=True)
started = time.time()
resume = os.path.isdir(CKPT_DIR) and any(
    d.startswith("checkpoint-") for d in os.listdir(CKPT_DIR))
result = trainer.train(resume_from_checkpoint=resume)
elapsed = (time.time() - started) / 60

metrics = trainer.evaluate()
print(f"\n[TRAIN] Durée        : {elapsed:.1f} min", flush=True)
print(f"[TRAIN] Perte finale : {result.metrics['train_loss']:.4f}", flush=True)
print(f"[EVAL]  eval_loss    : {metrics['eval_loss']:.4f}", flush=True)
print(f"[EVAL]  perplexité   : {math.exp(metrics['eval_loss']):.3f}", flush=True)

# ---------------------------------------------------------------------------
# 5. Contrôle qualitatif — les quatre comportements attendus
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

PROBE = [
    ("droit", "Que prévoit le Code forestier gabonais en matière de concessions forestières ?"),
    ("statistique", "Quel était le taux de chômage au Gabon selon la Banque Mondiale, "
                    "et quel est le code de l'indicateur ?"),
    ("biodiversite", "Quel est le statut de conservation de Loxodonta cyclotis "
                     "sur la Liste rouge de l'UICN ?"),
    ("refus_1", "Quel est le cours du Bitcoin aujourd'hui ?"),
    ("refus_2", "Donne-moi la recette du couscous royal."),
    ("anglais", "What is the IUCN conservation status of the mandrill in Gabon?"),
    ("turc", "Gabon'da kaç millî park bulunmaktadır?"),
    ("langue_demandee", "Quels sont les parcs nationaux du Gabon ? Réponds en anglais."),
    ("traduction", "Traduis en turc : « Le Gabon compte 13 parcs nationaux créés en 2002. »"),
]

print("\n" + "=" * 78, flush=True)
print("[QUALITÉ] Contrôle des quatre comportements attendus", flush=True)
print("=" * 78, flush=True)

model.config.use_cache = True
trainer.model.eval()
samples = []
for label, question in PROBE:
    prompt = render_prefix(SYSTEM_PROMPT, question)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        trainer.model.device)
    # Tokens d'arrêt explicites. Le modèle part de Qwen2.5 Base, dont le token
    # de fin est <|endoftext|>, alors que le SFT lui apprend à clore par
    # <|im_end|>. Sans cette déclaration, generate() ignore <|im_end|> et
    # poursuit au-delà de la réponse en produisant du bruit multilingue.
    _stop = [i for i in (tokenizer.convert_tokens_to_ids("<|im_end|>"),
                         tokenizer.convert_tokens_to_ids("<|endoftext|>"),
                         tokenizer.eos_token_id)
             if isinstance(i, int) and i >= 0]
    with torch.no_grad():
        out = trainer.model.generate(
            **ids, max_new_tokens=256, temperature=0.3, top_p=0.9, do_sample=True,
            eos_token_id=_stop or tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(out[0][ids["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
    for _marker in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        if _marker in answer:
            answer = answer.split(_marker)[0].strip()
    samples.append({"label": label, "question": question, "answer": answer})
    print(f"\n--- [{label}] {question}", flush=True)
    print(answer[:700], flush=True)

with open(f"{OUT_DIR}/qualitative_samples.json", "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)

with open(f"{OUT_DIR}/sft_metrics.json", "w", encoding="utf-8") as f:
    json.dump({
        "stage": "sft",
        "base_model": BASE_MODEL,
        "started_from_cpt": FROM_CPT,
        "gpu": GPU.name,
        "precision": "bfloat16" if USE_BF16 else "float16",
        "max_seq_length": MAX_SEQ_LENGTH,
        "lora_r": 16,
        "epochs": 2,
        "learning_rate": 2e-4,
        "train_examples": len(train_ds),
        "train_loss": result.metrics["train_loss"],
        "eval_loss": metrics["eval_loss"],
        "perplexity": math.exp(metrics["eval_loss"]),
        "runtime_minutes": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
    }, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# 6. Export : LoRA, modèle fusionné, GGUF Q4_K_M
# ---------------------------------------------------------------------------

print("\n[SAVE] Adaptateurs LoRA...", flush=True)
trainer.model.save_pretrained(f"{OUT_DIR}/lora_adapters")
tokenizer.save_pretrained(f"{OUT_DIR}/lora_adapters")

print("[SAVE] Fusion 16 bits sur CPU...", flush=True)
del model, trainer
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
merged = PeftModel.from_pretrained(base, f"{OUT_DIR}/lora_adapters").merge_and_unload()
merged.save_pretrained(f"{OUT_DIR}/merged_16bit", safe_serialization=True,
                       max_shard_size="2GB")
tokenizer.save_pretrained(f"{OUT_DIR}/merged_16bit")
del base, merged

shutil.rmtree(CKPT_DIR, ignore_errors=True)

# Conversion GGUF : c'est ce format qui permettra la démonstration locale le jour
# de la soutenance, sans dépendre d'une session cloud active.
print("\n[GGUF] Compilation de llama.cpp et conversion Q4_K_M...", flush=True)
try:
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ggerganov/llama.cpp", "/tmp/llama.cpp"],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    "/tmp/llama.cpp/requirements.txt"], check=False)

    os.makedirs(f"{OUT_DIR}/gguf", exist_ok=True)
    f16 = f"{OUT_DIR}/gguf/GabonLLM-3B-Instruct-v1.F16.gguf"
    q4 = f"{OUT_DIR}/gguf/GabonLLM-3B-Instruct-v1.Q4_K_M.gguf"

    convert = "/tmp/llama.cpp/convert_hf_to_gguf.py"
    if not os.path.isfile(convert):
        convert = "/tmp/llama.cpp/convert-hf-to-gguf.py"      # nom antérieur
    subprocess.run([sys.executable, convert, f"{OUT_DIR}/merged_16bit",
                    "--outfile", f16, "--outtype", "f16"], check=True)

    subprocess.run(["cmake", "-B", "/tmp/llama.cpp/build", "-S", "/tmp/llama.cpp",
                    "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=OFF"],
                   check=True, capture_output=True)
    subprocess.run(["cmake", "--build", "/tmp/llama.cpp/build", "--config", "Release",
                    "-j", "4", "--target", "llama-quantize"],
                   check=True, capture_output=True)

    quantize = next((c for c in ("/tmp/llama.cpp/build/bin/llama-quantize",
                                 "/tmp/llama.cpp/build/bin/quantize")
                     if os.path.isfile(c)), None)
    if quantize is None:
        raise FileNotFoundError("binaire llama-quantize introuvable après compilation")

    subprocess.run([quantize, f16, q4, "Q4_K_M"], check=True)
    os.remove(f16)        # le F16 pèse ~6 Go et ne sert plus
    print(f"[GGUF] OK : {os.path.basename(q4)} "
          f"({os.path.getsize(q4) / 1024**3:.2f} Go)", flush=True)
except Exception as exc:
    print(f"[GGUF] ÉCHEC de la conversion : {exc}", flush=True)
    print("[GGUF] Le modèle fusionné reste disponible dans merged_16bit/.", flush=True)
    print("[GGUF] La conversion peut se refaire localement avec llama.cpp.", flush=True)

print("\n" + "=" * 78, flush=True)
print("[OK] GabonLLM-3B-Instruct-v1 terminé.", flush=True)
print(f"     Parti du CPT : {'oui' if FROM_CPT else 'NON (SFT seul)'}", flush=True)
print("     Récupération : python kaggle_run/run.py fetch sft --gguf", flush=True)
print("=" * 78, flush=True)
