#!/usr/bin/env python3
"""
01_cpt_train.py — Script modulaire de Continued Pretraining (CPT / DAPT) pour GabonLLM.
Supporte `--dry-run` sur CPU local (validation config + intégrité JSONL) et l'exécution GPU complète via Unsloth/TRL.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import yaml


def load_cpt_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("text", "").strip():
                rows.append(row)
    return rows


def format_cpt_document(row: dict, eos_token: str = "<|endoftext|>") -> str:
    title = row.get("title", "").strip()
    subtopic = row.get("subtopic", "general").strip()
    text = row.get("text", "").strip()
    header = f"[Domaine : République Gabonaise | Catégorie : {subtopic}]\n"
    if title and not text.startswith(title[:40]):
        return f"{header}Titre : {title}\n\n{text}{eos_token}"
    return f"{header}{text}{eos_token}"


def main():
    parser = argparse.ArgumentParser(description="GabonLLM — Étape 1 : Continued Pretraining (CPT)")
    parser.add_argument("--config", type=str, default="training/config_cpt.yaml", help="Chemin du fichier YAML")
    parser.add_argument("--dry-run", action="store_true", help="Valider les données et la config sans GPU")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = root / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_rows = load_cpt_rows(root / cfg["data"]["train_file"])
    val_rows = load_cpt_rows(root / cfg["data"]["validation_file"])
    test_rows = load_cpt_rows(root / cfg["data"]["test_file"])

    train_ids = {r["entity_id"] for r in train_rows}
    val_ids = {r["entity_id"] for r in val_rows}
    test_ids = {r["entity_id"] for r in test_rows}
    assert not (train_ids & val_ids) and not (train_ids & test_ids), "Fuite d'entités détectée !"

    total_train_tokens = sum(r.get("token_count", 0) for r in train_rows)
    eff_batch_tokens = (
        cfg["training"]["per_device_train_batch_size"]
        * cfg["training"]["gradient_accumulation_steps"]
        * cfg["model"]["max_seq_length"]
    )
    est_steps_per_epoch = max(1, math.ceil(total_train_tokens / eff_batch_tokens))

    print(f"[CPT] Modèle cible       : {cfg['model']['base_model_name']}")
    print(f"[CPT] Corpus chargé      : Train={len(train_rows):,} | Val={len(val_rows):,} | Test={len(test_rows):,}")
    print(f"[CPT] Volume Train       : ~{total_train_tokens:,} tokens")
    print(f"[CPT] Pas estimés/époque : ~{est_steps_per_epoch} steps (total ~{est_steps_per_epoch * cfg['training']['num_train_epochs']} steps)")
    print(f"[CPT] Étanchéité splits  : VÉRIFIÉE (0 chevauchement)")

    if args.dry_run:
        sample_fmt = format_cpt_document(train_rows[0])
        print(f"[CPT] Aperçu formaté     : {sample_fmt[:220]!r}...")
        print("[CPT] DRY-RUN RÉUSSI — Prêt pour exécution GPU sur Google Colab.")
        return

    import torch
    from datasets import Dataset
    from transformers import TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from trl import SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["base_model_name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg["model"]["load_in_4bit"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        target_modules=cfg["lora"]["target_modules"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        use_gradient_checkpointing=cfg["lora"]["use_gradient_checkpointing"],
        random_state=cfg["project"]["random_seed"],
        use_rslora=cfg["lora"]["use_rslora"],
    )

    eos = tokenizer.eos_token or "<|endoftext|>"
    train_ds = Dataset.from_list([{"text": format_cpt_document(r, eos)} for r in train_rows])
    val_ds = Dataset.from_list([{"text": format_cpt_document(r, eos)} for r in val_rows])

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = get_last_checkpoint(str(ckpt_dir)) if any(ckpt_dir.iterdir()) else None

    t_cfg = cfg["training"]
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=cfg["model"]["max_seq_length"],
        packing=cfg["data"]["packing"],
        args=TrainingArguments(
            output_dir=str(ckpt_dir),
            num_train_epochs=t_cfg["num_train_epochs"],
            per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
            gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
            learning_rate=float(t_cfg["learning_rate"]),
            weight_decay=t_cfg["weight_decay"],
            warmup_steps=int(t_cfg.get("warmup_steps", 6)),
            lr_scheduler_type=t_cfg["lr_scheduler_type"],
            optim=t_cfg["optim"],
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=t_cfg["logging_steps"],
            eval_strategy=t_cfg["eval_strategy"],
            eval_steps=t_cfg["eval_steps"],
            save_strategy=t_cfg["save_strategy"],
            save_steps=t_cfg["save_steps"],
            save_total_limit=t_cfg["save_total_limit"],
            report_to="wandb",
            run_name=cfg["project"]["wandb_run_name"],
            seed=cfg["project"]["random_seed"],
        ),
    )

    trainer.train(resume_from_checkpoint=last_ckpt)
    model.save_pretrained(t_cfg["adapter_output_dir"])
    tokenizer.save_pretrained(t_cfg["adapter_output_dir"])
    model.save_pretrained_merged(t_cfg["merged_output_dir"], tokenizer, save_method="merged_16bit")


if __name__ == "__main__":
    main()
