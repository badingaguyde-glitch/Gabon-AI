#!/usr/bin/env python3
"""06_split.py : vérification de l'étanchéité du découpage train / validation / test.

ATTENTION — CORRECTION DU 2026-12-17
    L'ancienne version de ce script ne découpait rien et ne vérifiait rien : elle
    comptait les lignes des trois fichiers puis imprimait sans condition
        « Guaranteed zero data leakage ».
    Cette affirmation était fausse. Un audit a relevé 19 ``document_id``
    partagés entre train et test, 19 entre train et validation et 12 entre
    validation et test, car le découpage se faisait ligne à ligne alors que
    plusieurs lignes du corpus amont partagent le même ``document_id``.

Le découpage lui-même est réalisé par ``build_vize_artifacts.py``
(``build_domain_corpus()``), qui regroupe les segments par ``document_id`` avant
de répartir les groupes. Ce script est l'étape de CONTRÔLE : il recalcule les
intersections et sort en code 1 si la moindre fuite subsiste, afin que le
pipeline échoue au lieu d'annoncer un faux succès.
"""

import json
from pathlib import Path
import sys

FINAL_DIR = Path("data/final")
SPLITS = ("train", "validation", "test")
EXPECTED_RATIOS = {"train": 0.90, "validation": 0.05, "test": 0.05}
RATIO_TOLERANCE = 0.015  # +/- 1,5 point de pourcentage


def load_split(name):
    path = FINAL_DIR / f"{name}.jsonl"
    if not path.exists():
        print(f"[06_SPLIT] FICHIER MANQUANT : {path}")
        print("[06_SPLIT] Lancez d'abord : python build_vize_artifacts.py")
        sys.exit(1)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    print("[06_SPLIT] Vérification de l'étanchéité du découpage (niveau document_id)...")

    data = {name: load_split(name) for name in SPLITS}
    ids = {name: {r["document_id"] for r in rows} for name, rows in data.items()}
    total_segments = sum(len(rows) for rows in data.values())

    print("\n  Répartition :")
    ratio_errors = []
    for name in SPLITS:
        rows = data[name]
        ratio = len(rows) / max(1, total_segments)
        expected = EXPECTED_RATIOS[name]
        flag = "OK" if abs(ratio - expected) <= RATIO_TOLERANCE else "HORS TOLERANCE"
        if flag != "OK":
            ratio_errors.append(f"{name} : {ratio:.1%} au lieu de {expected:.0%}")
        print(f"    - {name:<11} : {len(rows):>5} segments / {len(ids[name]):>5} documents "
              f"({ratio:>5.1%}) [{flag}]")
    print(f"    - {'TOTAL':<11} : {total_segments:>5} segments / "
          f"{len(set().union(*ids.values())):>5} documents")

    print("\n  Audit de fuite (intersections de document_id) :")
    pairs = (("train", "test"), ("train", "validation"), ("validation", "test"))
    leaks = {}
    for a, b in pairs:
        shared = ids[a] & ids[b]
        leaks[f"{a}/{b}"] = shared
        status = "OK" if not shared else f"FUITE : {len(shared)} document_id partagés"
        print(f"    - {a:<11} x {b:<11} : {status}")
        if shared:
            for doc_id in sorted(shared)[:10]:
                print(f"        {doc_id}")
            if len(shared) > 10:
                print(f"        ... et {len(shared) - 10} autres")

    # Contrôle de qualité d'encodage : détecte le bug historique du "à" inséré.
    print("\n  Contrôle d'encodage :")
    corrupted = 0
    for name, rows in data.items():
        for r in rows:
            text = r.get("text", "")
            if text and text[0::2] and set(text[0::2]) == {"à"}:
                corrupted += 1
    if corrupted:
        print(f"    - CORRUPTION : {corrupted} documents présentent le motif "
              f"« à inséré devant chaque caractère »")
    else:
        print("    - OK : aucun document ne présente le motif de corruption historique")

    failed = bool(any(leaks.values())) or corrupted or ratio_errors
    print()
    if failed:
        if ratio_errors:
            print("[06_SPLIT] ÉCHEC — proportions hors tolérance : " + " ; ".join(ratio_errors))
        if any(leaks.values()):
            print("[06_SPLIT] ÉCHEC — fuite de données entre les splits.")
        if corrupted:
            print("[06_SPLIT] ÉCHEC — corruption d'encodage détectée.")
        print("[06_SPLIT] Régénérez les artefacts : python build_vize_artifacts.py")
        sys.exit(1)

    print("[06_SPLIT] SUCCÈS — étanchéité vérifiée : aucun document_id partagé entre "
          "train, validation et test ; encodage sain ; proportions conformes.")


if __name__ == "__main__":
    main()
