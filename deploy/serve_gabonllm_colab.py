# ==============================================================================
# serve_gabonllm_colab.py — Servir GabonLLM-7B (CPT + SFT v1.2 LoRA) depuis Google Colab (GPU T4)
# et l'exposer au portail local via un tunnel HTTPS Cloudflare (aucun compte requis).
#
# Utilisation dans Colab (Exécution > Modifier le type d'exécution > GPU T4) :
#   Cellule 1 : !pip install -q unsloth fastapi uvicorn nest_asyncio
#   Cellule 2 : from google.colab import drive; drive.mount('/content/drive')
#   Cellule 3 : collez ce fichier entier et exécutez-le.
# Copiez ensuite l'URL affichée « https://xxxx.trycloudflare.com/generate » dans le
# portail GabonLLM > bouton « Moteur IA & GPU ».
# ==============================================================================

import gc
import re
import subprocess
import threading
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from unsloth import FastLanguageModel

# --- 1. Localisation insensible à la casse du dossier Drive (GabonLLm / gabonllm) ---
MYDRIVE = Path("/content/drive/MyDrive")
gabon_root = next(p for p in MYDRIVE.iterdir() if p.name.strip().lower() == "gabonllm")
MODELS_DIR = gabon_root / "models"
CPT_LORA_DIR = MODELS_DIR / "GabonLLM-7B-CPT-LoRA"
SFT_LORA_DIR = MODELS_DIR / "GabonLLM-7B-Instruct-v1.2-LoRA"
LOCAL_CPT_MERGED = Path("/content/local_cpt_merged_16bit")

assert (CPT_LORA_DIR / "adapter_config.json").exists(), f"Adaptateur CPT introuvable : {CPT_LORA_DIR}"
assert (SFT_LORA_DIR / "adapter_config.json").exists(), f"Adaptateur SFT v1.2 introuvable : {SFT_LORA_DIR}"

# --- 2. Reconstitution du socle CPT fusionné sur le SSD local (nécessaire car SFT v1.2 s'appuie dessus) ---
if not (LOCAL_CPT_MERGED / "config.json").exists():
    print(f"Préparation du socle CPT fusionné dans {LOCAL_CPT_MERGED} (une seule fois par session Colab)...")
    cpt_model, cpt_tok = FastLanguageModel.from_pretrained(
        model_name=str(CPT_LORA_DIR),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    cpt_model.save_pretrained_merged(str(LOCAL_CPT_MERGED), cpt_tok, save_method="merged_16bit")
    del cpt_model, cpt_tok
    gc.collect()
    torch.cuda.empty_cache()

# --- 3. Chargement de GabonLLM-7B (CPT fusionné 4-bit + Adaptateur SFT v1.2) ---
print(f"Chargement de GabonLLM-7B-Instruct-v1.2 depuis {SFT_LORA_DIR}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(LOCAL_CPT_MERGED),
    max_seq_length=4096,
    dtype=None,
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, str(SFT_LORA_DIR))
FastLanguageModel.for_inference(model)
model.generation_config.max_length = None
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

EOS_ID = tokenizer.eos_token_id  # 151643 <|endoftext|>
STOP_MARKERS = [tokenizer.eos_token or "<|endoftext|>", "### Utilisateur:", "### Système:", "### Assistant:"]

# --- 4. API minimale compatible avec app/api/llm_connector.py (POST /generate) ---
app = FastAPI(title="GabonLLM-7B Colab GPU")


class GenRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 340


@app.get("/health")
def health():
    return {"status": "ok", "model": "GabonLLM-7B-Instruct-v1.2", "gpu": torch.cuda.get_device_name(0)}


@app.post("/generate")
def generate(req: GenRequest):
    inputs = tokenizer(req.prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=min(req.max_new_tokens, 320),
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            eos_token_id=EOS_ID,
            pad_token_id=EOS_ID,
            use_cache=True,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    for marker in STOP_MARKERS:
        if marker in text:
            text = text.split(marker)[0]
    return {"response": text.strip()}


threading.Thread(
    target=lambda: uvicorn.run(app, host="0.0.0.0", port=8001, log_level="warning"),
    daemon=True,
).start()
time.sleep(3)

# --- 5. Tunnel HTTPS public Cloudflare (sans compte) ---
subprocess.run(
    "wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
    "-O /content/cloudflared && chmod +x /content/cloudflared",
    shell=True,
    check=True,
)
proc = subprocess.Popen(
    ["/content/cloudflared", "tunnel", "--url", "http://localhost:8001"],
    stdout=open("/content/cloudflared.log", "w"),
    stderr=subprocess.STDOUT,
)

public_url = None
for _ in range(60):
    time.sleep(1)
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", Path("/content/cloudflared.log").read_text())
    if match:
        public_url = match.group(0)
        break

if public_url:
    print("=" * 70)
    print(f"  ENDPOINT GabonLLM-7B PRÊT : {public_url}/generate")
    print(f"  Vérification rapide       : {public_url}/health")
    print("  -> Collez l'URL /generate dans le portail : « Moteur IA & GPU »")
    print("=" * 70)
else:
    print("Tunnel non obtenu : consultez /content/cloudflared.log puis relancez la cellule.")
