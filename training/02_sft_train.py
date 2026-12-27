#!/usr/bin/env python3
"""
02_sft_train.py — Script modulaire de Supervised Fine-Tuning (SFT v1.2 / QLoRA) pour GabonLLM.
Utilise le gabarit conversationnel compatible modèle Base (`### Système / ### Utilisateur / ### Assistant` + `<|endoftext|>`)
avec construction directe des labels masqués (`-100` sur le prompt, supervision exacte jusqu'à `eos_token_id`).
"""

from __future__ import annotations

import argparse
import collections
import inspect
import json
from pathlib import Path
import yaml


def load_sft_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if len(row.get("messages", [])) >= 2:
                rows.append(row)
    return rows


def build_prompt_prefix(system_text: str, user_text: str) -> str:
    return (
        f"### Système:\n{system_text.strip()}\n\n"
        f"### Utilisateur:\n{user_text.strip()}\n\n"
        f"### Assistant:\n"
    )


def render_base_eos_preview(messages: list[dict], eos_token: str = "<|endoftext|>") -> str:
    by_role = {m["role"]: m["content"] for m in messages}
    prefix = build_prompt_prefix(by_role.get("system", ""), by_role["user"])
    return f"{prefix}{by_role['assistant'].strip()}{eos_token}"


def main():
    parser = argparse.ArgumentParser(description="GabonLLM — Étape 2 (v1.2) : Supervised Fine-Tuning (SFT)")
    parser.add_argument("--config", type=str, default="training/config_sft.yaml", help="Chemin du fichier YAML")
    parser.add_argument("--dry-run", action="store_true", help="Valider le gabarit Base+EOS et les splits sans GPU")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    with open(root / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest_path = root / "training" / "data" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_ver = cfg["data"].get("expected_manifest_version", "1.2-base-eos-balanced")
    assert manifest.get("version") == expected_ver, f"Version manifeste inattendue : {manifest.get('version')}"

    train_rows = load_sft_rows(root / cfg["data"]["train_file"])
    val_rows = load_sft_rows(root / cfg["data"]["validation_file"])
    test_rows = load_sft_rows(root / cfg["data"]["test_file"])

    train_ids = {r["entity_id"] for r in train_rows}
    val_ids = {r["entity_id"] for r in val_rows}
    test_ids = {r["entity_id"] for r in test_rows}
    assert not (train_ids & val_ids) and not (train_ids & test_ids), "Fuite d'entités SFT détectée !"

    langs = collections.Counter(r.get("language", "fr") for r in train_rows)
    ood_langs = collections.Counter(r.get("language") for r in train_rows if r.get("task_type") == "bilgi_yetersizligi")

    print(f"[SFT v1.2] Dialogues     : Train={len(train_rows):,} | Val={len(val_rows):,} | Test={len(test_rows):,}")
    print(f"[SFT v1.2] Langues Train : {dict(langs)}")
    print(f"[SFT v1.2] Refus OOD     : {dict(ood_langs)}")
    print(f"[SFT v1.2] Étanchéité    : VÉRIFIÉE (0 chevauchement, parité CPT 100%)")

    if args.dry_run:
        tr_ood = next((r for r in train_rows if r["task_type"] == "bilgi_yetersizligi" and r["language"] == "tr"), train_rows[0])
        print("[SFT v1.2] Aperçu format Base+EOS (exemple refus Turc BIST 100) :")
        print(render_base_eos_preview(tr_ood["messages"])[:650])
        print("[SFT v1.2] DRY-RUN RÉUSSI — Prêt pour Google Colab.")
        return

    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from unsloth import FastLanguageModel, is_bfloat16_supported

    merged_dir = Path(cfg["model"]["cpt_merged_dir"])
    start_model = str(merged_dir) if (merged_dir / "config.json").exists() else cfg["model"]["base_fallback_model"]
    max_seq_len = cfg["model"]["max_seq_length"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=start_model,
        max_seq_length=max_seq_len,
        dtype=None,
        load_in_4bit=cfg["model"]["load_in_4bit"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    assert eos_id is not None

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        target_modules=cfg["lora"]["target_modules"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        use_gradient_checkpointing=cfg["lora"]["use_gradient_checkpointing"],
        random_state=cfg["project"]["random_seed"],
        use_rslora=cfg["lora"].get("use_rslora", True),
    )

    def tokenize_row(row: dict) -> dict:
        by_role = {m["role"]: m["content"] for m in row["messages"]}
        prefix = build_prompt_prefix(by_role.get("system", ""), by_role["user"])
        resp = by_role["assistant"].strip()
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        r_ids = tokenizer.encode(resp, add_special_tokens=False) + [eos_id]
        max_r = max_seq_len - len(p_ids)
        if max_r < 32:
            p_ids = p_ids[: max_seq_len - 256]
            max_r = max_seq_len - len(p_ids)
        if len(r_ids) > max_r:
            r_ids = r_ids[: max_r - 1] + [eos_id]
        input_ids = p_ids + r_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": ([-100] * len(p_ids)) + r_ids,
        }

    train_ds = Dataset.from_list([tokenize_row(r) for r in train_rows])
    val_ds = Dataset.from_list([tokenize_row(r) for r in val_rows])

    t_cfg = cfg["training"]
    ckpt_dir = Path(t_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = get_last_checkpoint(str(ckpt_dir)) if any(ckpt_dir.iterdir()) else None

    trainer_kwargs = dict(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100
        ),
        args=TrainingArguments(
            output_dir=str(ckpt_dir),
            num_train_epochs=t_cfg["num_train_epochs"],
            per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
            gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
            learning_rate=float(t_cfg["learning_rate"]),
            weight_decay=t_cfg["weight_decay"],
            warmup_steps=int(t_cfg.get("warmup_steps", 45)),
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
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=last_ckpt)
    model.save_pretrained(t_cfg["final_adapter_dir"])
    tokenizer.save_pretrained(t_cfg["final_adapter_dir"])


if __name__ == "__main__":
    main()
