#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extrait les courbes de perte des journaux de kernels Kaggle et trace les figures.

Pourquoi ce script existe : les kernels Kaggle sont non interactifs, donc
`report_to="none"` — aucune courbe Weights & Biases n'est disponible. Les
valeurs de perte ne subsistent que dans la sortie texte du Trainer, capturée
dans les journaux téléchargés. Ce script les récupère, les écrit en JSON
(traçable, vérifiable) puis produit les figures du rapport.

Usage :
    python reports/make_figures.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"

LOGS = {
    "cpt": ROOT / "kaggle_run" / "build" / "cpt_output" / "gabonllm-cpt.log",
    "sft": ROOT / "kaggle_run" / "build" / "sft_output" / "gabonllm-sft.log",
}

# Le Trainer imprime des dictionnaires Python ; Kaggle les enveloppe dans un
# tableau JSON d'événements. On gère les deux formes.
_TRAIN_RE = re.compile(r"\{'loss':\s*'?([\d.]+)'?.*?'epoch':\s*'?([\d.]+)'?\}")
_EVAL_RE = re.compile(r"\{'eval_loss':\s*'?([\d.]+)'?.*?'epoch':\s*'?([\d.]+)'?\}")


def decode_log(path: Path) -> str:
    """Rend le texte brut du journal, que Kaggle l'ait encodé en JSON ou non."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    start = raw.find("[")
    if start >= 0:
        try:
            events = json.loads(raw[start:])
            return "".join(str(e.get("data", "")) for e in events)
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
    return raw


def extract(path: Path) -> dict:
    text = decode_log(path)
    train = [{"epoch": float(e), "loss": float(l)} for l, e in _TRAIN_RE.findall(text)]
    evals = [{"epoch": float(e), "loss": float(l)} for l, e in _EVAL_RE.findall(text)]
    for point in train + evals:
        point["perplexity"] = round(math.exp(point["loss"]), 4)
    return {"train": train, "eval": evals}


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    curves = {}
    for stage, path in LOGS.items():
        if not path.exists():
            print(f"[FIGURES] journal absent, étape ignorée : {path}")
            continue
        curves[stage] = extract(path)
        n_t = len(curves[stage]["train"])
        n_e = len(curves[stage]["eval"])
        print(f"[FIGURES] {stage.upper()} : {n_t} points d'entraînement, {n_e} d'évaluation")

    if not curves:
        print("[FIGURES] ÉCHEC — aucun journal exploitable.")
        return 1

    out_json = FIG_DIR / "loss_curves.json"
    out_json.write_text(json.dumps(curves, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FIGURES] valeurs écrites -> {out_json}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {
        "cpt": "Aşama 1 — Sürekli Ön Eğitim (CPT)",
        "sft": "Aşama 2 — Denetimli İnce Ayar (SFT)",
    }
    stages = [s for s in ("cpt", "sft") if s in curves]
    fig, axes = plt.subplots(1, len(stages), figsize=(6.2 * len(stages), 4.2))
    if len(stages) == 1:
        axes = [axes]

    for ax, stage in zip(axes, stages):
        data = curves[stage]
        tx = [p["epoch"] for p in data["train"]]
        ty = [p["loss"] for p in data["train"]]
        ax.plot(tx, ty, marker="o", linewidth=1.8, color="#1b6ca8",
                label="Eğitim kaybı")
        if data["eval"]:
            ex = [p["epoch"] for p in data["eval"]]
            ey = [p["loss"] for p in data["eval"]]
            ax.plot(ex, ey, marker="s", linestyle="--", linewidth=1.8,
                    color="#c1440e", label="Doğrulama kaybı")
        ax.set_title(titles[stage], fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Çapraz entropi kaybı")
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=9)

    fig.suptitle("GabonLLM — eğitim kayıp eğrileri (Kaggle P100, QLoRA 4-bit)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_png = FIG_DIR / "loss_curves.png"
    fig.savefig(out_png, dpi=160)
    print(f"[FIGURES] figure écrite -> {out_png}")

    # Lecture honnête : surapprentissage visible si la perte de validation remonte.
    for stage, data in curves.items():
        ev = data["eval"]
        if len(ev) >= 2 and ev[-1]["loss"] > ev[0]["loss"]:
            print(f"[FIGURES] AVERTISSEMENT — {stage.upper()} : la perte de "
                  f"validation monte ({ev[0]['loss']:.3f} -> {ev[-1]['loss']:.3f}) "
                  f"alors que la perte d'entraînement baisse : surapprentissage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
