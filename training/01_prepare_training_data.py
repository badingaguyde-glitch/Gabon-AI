#!/usr/bin/env python3
"""01_prepare_training_data.py — prépare les jeux prêts à l'entraînement (CPT et SFT).

CE QUE FAIT CE SCRIPT
    1. Vérifie l'étanchéité du corpus CPT (``data/final/{train,validation,test}.jsonl``)
       et exporte des fichiers minimaux ``{"text": ...}`` directement consommables
       par ``datasets.load_dataset("json", ...)`` dans le notebook Colab.
    2. Fusionne l'Instruction Dataset francophone (``instruction_v1.0.jsonl``) et
       l'extension multilingue (``instruction_multilingual_v1.1.jsonl``) pour
       produire l'Instruction Dataset v1.1.
    3. Découpe le jeu SFT en train / validation / test en respectant DEUX
       contraintes d'étanchéité simultanées :

         (a) Étanchéité interne : tous les exemples partageant la même
             ``group_key`` (``DOC:<doc_id>``, ``IND:<code_indicateur>`` ou
             ``SPC:<species_id>``) vont dans le même split. Sans cela, le modèle
             verrait en entraînement une autre question portant sur exactement
             le même article de loi ou le même indicateur que celle du test.

         (b) Étanchéité CROISÉE avec le CPT : aucun exemple SFT dont le document
             source appartient au test ou à la validation du corpus CPT ne peut
             entrer dans ``sft_train``. C'est la contrainte la plus importante et
             celle qui manquait : 483 exemples SFT dérivent de documents que
             l'évaluation de perplexité utilise comme jeu de test. Les
             entraîner reviendrait à mesurer la perplexité sur du texte déjà vu.

    4. Applique le gabarit de messages avec invite système et écrit un rapport
       d'étanchéité vérifiable (``training/data/leakage_report.json``).

SORTIES (dans ``training/data/``)
    cpt_train.jsonl, cpt_validation.jsonl, cpt_test.jsonl
    sft_train.jsonl, sft_validation.jsonl, sft_test.jsonl
    instruction_v1.1.jsonl   (jeu fusionné complet, avant découpage)
    leakage_report.json      (preuve d'étanchéité pour le rapport académique)

Usage :
    python training/00_build_multilingual_sft.py     # d'abord
    python training/01_prepare_training_data.py
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import random
import sys

RANDOM_SEED = 42
ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "final"
OUT = Path(__file__).resolve().parent / "data"

SFT_RATIOS = {"train": 0.90, "validation": 0.05, "test": 0.05}

SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[PREP] FICHIER MANQUANT : {path}")
        sys.exit(1)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. Corpus CPT
# ---------------------------------------------------------------------------

def prepare_cpt() -> dict:
    print("\n[PREP] === Corpus de Continued Pretraining ===")
    splits = {name: read_jsonl(FINAL / f"{name}.jsonl")
              for name in ("train", "validation", "test")}
    ids = {name: {r["document_id"] for r in rows} for name, rows in splits.items()}

    leaks = {
        "train_test": sorted(ids["train"] & ids["test"]),
        "train_validation": sorted(ids["train"] & ids["validation"]),
        "validation_test": sorted(ids["validation"] & ids["test"]),
    }
    if any(leaks.values()):
        print("[PREP] ERREUR : le corpus CPT contient encore des fuites.")
        for k, v in leaks.items():
            if v:
                print(f"         {k} : {len(v)} document_id partagés")
        print("[PREP] Régénérez-le : python build_vize_artifacts.py")
        sys.exit(1)

    for name, rows in splits.items():
        # Format minimal attendu par le notebook Colab : une clé "text".
        write_jsonl(OUT / f"cpt_{name}.jsonl", [{"text": r["text"]} for r in rows])
        tokens = sum(r.get("token_count", 0) for r in rows)
        print(f"[PREP] cpt_{name}.jsonl : {len(rows)} segments, {tokens:,} tokens estimés")

    return {
        "documents": {name: len(ids[name]) for name in splits},
        "segments": {name: len(rows) for name, rows in splits.items()},
        "tokens": {name: sum(r.get("token_count", 0) for r in rows)
                   for name, rows in splits.items()},
        "held_out_document_ids": sorted(ids["validation"] | ids["test"]),
        "leaks": {k: len(v) for k, v in leaks.items()},
    }


# ---------------------------------------------------------------------------
# 2. Jeu SFT fusionné et découpé
# ---------------------------------------------------------------------------

def normalize_messages(ex: dict) -> list[dict]:
    """Garantit le gabarit system / user / assistant."""
    msgs = ex.get("messages") or []
    user = next((m["content"] for m in msgs if m["role"] == "user"), ex.get("instruction", ""))
    asst = next((m["content"] for m in msgs if m["role"] == "assistant"), ex.get("response", ""))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": asst},
    ]


def prepare_sft(cpt_info: dict) -> dict:
    print("\n[PREP] === Jeu d'instructions (SFT) ===")
    base = read_jsonl(FINAL / "instruction_v1.0.jsonl")
    multi_path = FINAL / "instruction_multilingual_v1.1.jsonl"
    if not multi_path.exists():
        print("[PREP] ERREUR : extension multilingue absente.")
        print("[PREP] Lancez d'abord : python training/00_build_multilingual_sft.py")
        sys.exit(1)
    multi = read_jsonl(multi_path)
    print(f"[PREP] {len(base)} exemples francophones + {len(multi)} exemples multilingues")

    merged, seen = [], set()
    for ex in base + multi:
        instruction = ex.get("instruction", "").strip()
        if not instruction or instruction in seen:
            continue
        seen.add(instruction)
        ex = dict(ex)
        ex.setdefault("language", "fr")
        ex.setdefault("group_key", f"DOC:{ex.get('source_document', 'DOC_GABON_ARCHIVE')}")
        ex["messages"] = normalize_messages(ex)
        merged.append(ex)

    for idx, ex in enumerate(merged, start=1):
        ex["id"] = f"INS_{idx:06d}"
    write_jsonl(FINAL / "instruction_v1.1.jsonl", merged)
    write_jsonl(OUT / "instruction_v1.1.jsonl", merged)
    print(f"[PREP] Instruction Dataset v1.1 : {len(merged)} exemples uniques")

    # --- Contrainte (b) : documents réservés par le corpus CPT ---
    held_out = set(cpt_info["held_out_document_ids"])
    forced_eval_keys = {
        ex["group_key"] for ex in merged
        if ex["group_key"].startswith("DOC:")
        and ex["group_key"].split(":", 1)[1] in held_out
    }
    n_forced = sum(1 for ex in merged if ex["group_key"] in forced_eval_keys)
    print(f"[PREP] {n_forced} exemples dérivent de documents réservés au CPT "
          f"({len(forced_eval_keys)} clés) : exclus d'office de sft_train")

    # --- Regroupement par group_key ---
    groups: dict[str, list[dict]] = {}
    for ex in merged:
        groups.setdefault(ex["group_key"], []).append(ex)

    # Les refus hors domaine doivent être présents dans les trois splits : ils
    # mesurent un comportement, pas une connaissance factuelle. On les répartit
    # donc par exemple et non par groupe.
    ood_key = "OOD:refus_hors_domaine"
    ood_examples = groups.pop(ood_key, [])

    rng = random.Random(RANDOM_SEED)
    buckets: dict[str, list[str]] = {"train": [], "validation": [], "test": []}

    # --- Allocation STRATIFIÉE PAR LANGUE ---
    #
    # Une allocation gloutonne globale concentre les exemples anglais et turcs
    # dans train (ils forment de petits groupes, donc traités en dernier) : une
    # première version donnait 1 seul exemple anglais et aucun turc en
    # validation. Impossible dans ces conditions d'évaluer le comportement
    # multilingue, qui est pourtant un objectif du projet. On alloue donc
    # indépendamment à l'intérieur de chaque strate linguistique, en prenant la
    # langue dominante de chaque groupe.
    def dominant_language(gid: str) -> str:
        langs = _count(ex["language"] for ex in groups[gid])
        return next(iter(langs))

    strata: dict[str, list[str]] = {}
    for gid in sorted(groups):
        strata.setdefault(dominant_language(gid), []).append(gid)

    for lang, gids in sorted(strata.items()):
        rng.shuffle(gids)
        constrained = [g for g in gids if g in forced_eval_keys]
        free = [g for g in gids if g not in forced_eval_keys]

        # Les groupes contraints par le CPT sont répartis entre validation et test.
        filled = {"train": 0, "validation": 0, "test": 0}
        for i, gid in enumerate(sorted(constrained, key=lambda g: -len(groups[g]))):
            target = "validation" if i % 2 == 0 else "test"
            buckets[target].append(gid)
            filled[target] += len(groups[gid])

        stratum_size = sum(len(groups[g]) for g in gids)
        targets = {name: max(1.0, stratum_size * ratio) for name, ratio in SFT_RATIOS.items()}

        for gid in sorted(free, key=lambda g: -len(groups[g])):
            deficit = {name: (targets[name] - filled[name]) / targets[name] for name in targets}
            chosen = max(deficit, key=lambda name: deficit[name])
            buckets[chosen].append(gid)
            filled[chosen] += len(groups[gid])

        print(f"[PREP]   strate « {lang} » : {len(gids)} groupes, {stratum_size} exemples")

    out_rows: dict[str, list[dict]] = {}
    for name, gids in buckets.items():
        rows = []
        for gid in gids:
            rows.extend(groups[gid])
        out_rows[name] = rows

    # Répartition des refus : 80 / 10 / 10 par exemple.
    rng.shuffle(ood_examples)
    n_ood = len(ood_examples)
    cut_v = int(n_ood * 0.10)
    cut_t = int(n_ood * 0.20)
    out_rows["validation"].extend(ood_examples[:cut_v])
    out_rows["test"].extend(ood_examples[cut_v:cut_t])
    out_rows["train"].extend(ood_examples[cut_t:])

    for name in out_rows:
        rng.shuffle(out_rows[name])
        write_jsonl(OUT / f"sft_{name}.jsonl", out_rows[name])

    # --- Vérifications d'étanchéité ---
    key_sets = {name: {ex["group_key"] for ex in rows if ex["group_key"] != ood_key}
                for name, rows in out_rows.items()}
    internal = {
        "train_test": sorted(key_sets["train"] & key_sets["test"]),
        "train_validation": sorted(key_sets["train"] & key_sets["validation"]),
        "validation_test": sorted(key_sets["validation"] & key_sets["test"]),
    }
    cross = sorted(
        k for k in key_sets["train"]
        if k.startswith("DOC:") and k.split(":", 1)[1] in held_out
    )

    total = sum(len(v) for v in out_rows.values())
    print()
    for name in ("train", "validation", "test"):
        rows = out_rows[name]
        langs: dict[str, int] = {}
        for ex in rows:
            langs[ex["language"]] = langs.get(ex["language"], 0) + 1
        print(f"[PREP] sft_{name}.jsonl : {len(rows):>5} exemples "
              f"({len(rows) / total:>5.1%}) langues={langs}")

    print("\n[PREP] Audit d'étanchéité SFT :")
    for pair, shared in internal.items():
        print(f"         {pair:<18} : {'OK' if not shared else f'FUITE ({len(shared)} clés)'}")
    print(f"         croisée CPT        : "
          f"{'OK' if not cross else f'FUITE ({len(cross)} clés)'}")

    if any(internal.values()) or cross:
        print("[PREP] ÉCHEC : fuite résiduelle, découpage non exploitable.")
        sys.exit(1)

    return {
        "total_examples": total,
        "splits": {name: len(rows) for name, rows in out_rows.items()},
        "languages": {
            name: _count(ex["language"] for ex in rows) for name, rows in out_rows.items()
        },
        "task_types": {
            name: _count(ex["task_type"] for ex in rows) for name, rows in out_rows.items()
        },
        "internal_leaks": {k: len(v) for k, v in internal.items()},
        "cross_cpt_leaks": len(cross),
        "examples_forced_to_eval": n_forced,
    }


def _count(values) -> dict:
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def main() -> int:
    print("[PREP] Préparation des jeux d'entraînement GabonLLM")
    OUT.mkdir(parents=True, exist_ok=True)

    cpt_info = prepare_cpt()
    sft_info = prepare_sft(cpt_info)

    report = {
        "generated_at": datetime.date.today().isoformat(),
        "random_seed": RANDOM_SEED,
        "cpt": {k: v for k, v in cpt_info.items() if k != "held_out_document_ids"},
        "cpt_held_out_documents": len(cpt_info["held_out_document_ids"]),
        "sft": sft_info,
        "guarantees": [
            "Aucun document_id partagé entre les splits du corpus CPT.",
            "Aucune group_key partagée entre les splits du jeu SFT.",
            "Aucun exemple SFT de sft_train ne dérive d'un document réservé "
            "à la validation ou au test du corpus CPT.",
            "Les exemples de refus hors domaine sont répartis 80/10/10 par "
            "exemple, car ils évaluent un comportement et non une connaissance.",
        ],
    }
    (OUT / "leakage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[PREP] Rapport d'étanchéité : {OUT / 'leakage_report.json'}")
    print("[PREP] Terminé. Les fichiers de training/data/ sont prêts pour Colab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
