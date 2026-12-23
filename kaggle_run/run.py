#!/usr/bin/env python3
"""run.py — pilote l'entraînement de GabonLLM sur Kaggle Notebooks, sans interface web.

POURQUOI KAGGLE PLUTÔT QUE COLAB
    Kaggle expose une véritable API : téléversement des données, soumission du
    kernel, suivi de l'exécution et récupération des poids se font tous en ligne
    de commande. Colab n'a pas d'équivalent — il faut cliquer dans un navigateur.
    Kaggle offre en outre des sessions de 12 h (contre environ 4 h sur Colab
    gratuit) et 30 h de GPU par semaine, ce qui couvre largement les deux
    entraînements de ce projet.

ENCHAÎNEMENT DES KERNELS
    Kaggle permet à un kernel de consommer la sortie d'un autre kernel. Le kernel
    SFT déclare donc le kernel CPT dans ses ``kernel_sources`` et lit directement
    le modèle fusionné dans ``/kaggle/input/<slug-cpt>/``. Aucun téléchargement
    intermédiaire sur votre machine n'est nécessaire — ce qui compte, puisque le
    modèle fusionné pèse environ 6 Go.

COMMANDES
    python kaggle_run/run.py check                 # authentification, quota, identité
    python kaggle_run/run.py dataset               # publie training/data/ comme Dataset
    python kaggle_run/run.py push cpt              # soumet le kernel de pré-entraînement
    python kaggle_run/run.py watch cpt             # suit l'exécution jusqu'à la fin
    python kaggle_run/run.py logs cpt              # affiche le journal d'exécution
    python kaggle_run/run.py fetch cpt             # récupère les sorties
    python kaggle_run/run.py push sft              # soumet le kernel de fine-tuning
    python kaggle_run/run.py fetch sft --gguf      # récupère le GGUF pour Ollama
    python kaggle_run/run.py all                   # chaîne complète, avec attente

Le nom d'utilisateur Kaggle est lu depuis ``kaggle_run/.username``, la variable
d'environnement ``KAGGLE_USERNAME`` ou l'option ``--username``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN_DATA = ROOT / "training" / "data"
BUILD = HERE / "build"
USERNAME_FILE = HERE / ".username"

DATASET_SLUG = "gabonllm-training-data"
KERNEL_SLUGS = {
    "cpt": "gabonllm-cpt",
    "sft": "gabonllm-sft",
    "eval": "gabonllm-eval",
    "gguf": "gabonllm-gguf",
    "ragev": "gabonllm-ragev",
}

#: Dataset distinct pour l'index RAG (158 Mo) : il change beaucoup moins
#: souvent que les jeux d'entraînement, et les séparer évite de renvoyer
#: 158 Mo à chaque correction d'un fichier de données.
RAG_DATASET_SLUG = "gabonllm-rag-index"

#: Chaque étage attend que le précédent soit terminé avant d'être soumis.
STAGE_DEPENDS_ON = {"sft": "cpt", "eval": "sft", "gguf": "sft", "ragev": "sft"}

#: Fichiers nécessaires à l'entraînement, copiés dans le Dataset Kaggle.
DATA_FILES = [
    "cpt_train.jsonl", "cpt_validation.jsonl", "cpt_test.jsonl",
    "sft_train.jsonl", "sft_validation.jsonl", "sft_test.jsonl",
    "leakage_report.json",
]

#: Modules d'évaluation embarqués dans le Dataset.
#:
#: Un kernel Kaggle de type « script » n'emporte qu'un seul fichier de code. Pour
#: que le kernel d'évaluation réutilise exactement les métriques validées en local
#: — plutôt qu'une copie divergente — ces modules voyagent avec les données et
#: sont importés depuis /kaggle/input/.
CODE_FILES = [
    (ROOT / "evaluation" / "metrics.py", "metrics.py"),
    (ROOT / "evaluation" / "inference.py", "inference.py"),
    (ROOT / "evaluation" / "suites.py", "suites.py"),
    (HERE / "scripts" / "trainer_compat.py", "trainer_compat.py"),
]

#: Statuts terminaux renvoyés par ``kaggle kernels status``.
TERMINAL = ("complete", "error", "cancelled", "cancelAcknowledged")


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def kaggle(*args: str, capture: bool = True, check: bool = False) -> subprocess.CompletedProcess:
    """Appelle le CLI Kaggle via le module Python, pour rester dans le même interpréteur."""
    cmd = [sys.executable, "-m", "kaggle", *args]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(cmd, capture_output=capture, text=True, encoding="utf-8",
                          errors="replace", env=env, check=check)


def fail(message: str, code: int = 1):
    print(f"\n[ERREUR] {message}")
    sys.exit(code)


def resolve_username(cli_value: str | None) -> str:
    if cli_value:
        USERNAME_FILE.write_text(cli_value.strip(), encoding="utf-8")
        return cli_value.strip()
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()
    if USERNAME_FILE.exists():
        name = USERNAME_FILE.read_text(encoding="utf-8").strip()
        if name:
            return name
    # Dernier recours : le fichier de token contient parfois le nom d'utilisateur.
    token = Path.home() / ".kaggle" / "kaggle.json"
    if token.exists():
        try:
            data = json.loads(token.read_text(encoding="utf-8"))
            if data.get("username"):
                USERNAME_FILE.write_text(data["username"], encoding="utf-8")
                return data["username"]
        except json.JSONDecodeError:
            pass
    fail("Nom d'utilisateur Kaggle inconnu. Relancez avec --username <votre_pseudo>.")


def check_auth() -> None:
    """Vérifie que le CLI est authentifié, avec un diagnostic explicite sinon."""
    token = Path.home() / ".kaggle" / "kaggle.json"
    alt = Path.home() / ".kaggle" / "access_token"
    if not token.exists() and not alt.exists() and not os.environ.get("KAGGLE_API_TOKEN"):
        fail(
            "Aucun jeton d'API trouvé.\n"
            f"  1. Ouvrez https://www.kaggle.com/settings/api\n"
            f"  2. Cliquez « Create New Token » : un fichier kaggle.json est téléchargé\n"
            f"  3. Déplacez-le vers {token}\n"
            "  4. Vérifiez aussi votre téléphone (Settings > Phone Verification) :\n"
            "     sans cela, Kaggle refuse l'accès GPU et Internet aux kernels."
        )
    res = kaggle("datasets", "list", "--mine", "-v")
    if res.returncode != 0:
        fail(f"Le CLI Kaggle n'est pas authentifié.\n{res.stderr or res.stdout}")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def build_dataset_folder(username: str) -> Path:
    folder = BUILD / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    missing = [f for f in DATA_FILES if not (TRAIN_DATA / f).exists()]
    if missing:
        fail(f"Fichiers absents de {TRAIN_DATA} : {missing}\n"
             "Lancez d'abord : python training/01_prepare_training_data.py")

    total = 0
    for name in DATA_FILES:
        shutil.copy2(TRAIN_DATA / name, folder / name)
        total += (folder / name).stat().st_size

    for source, name in CODE_FILES:
        if not source.exists():
            fail(f"Module d'évaluation introuvable : {source}")
        shutil.copy2(source, folder / name)
        total += (folder / name).stat().st_size

    metadata = {
        "title": "GabonLLM training data",
        "id": f"{username}/{DATASET_SLUG}",
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    (folder / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[DATA] {len(DATA_FILES)} fichiers préparés ({total / 1048576:.1f} Mo)")
    return folder


def cmd_ragdata(username: str) -> int:
    """Publie l'index RAG (ChromaDB + BM25) et le code du moteur de recherche.

    Le kernel d'évaluation RAG a besoin des trois : l'index vectoriel, l'index
    lexical, et `retriever.py` avec `build_index.py` dont il importe le
    tokeniseur BM25. Sans ce dernier, la recherche lexicale divergerait entre
    l'indexation et l'interrogation — une erreur silencieuse qui dégraderait
    les résultats sans rien signaler.
    """
    index_dir = ROOT / "rag" / "index"
    manifest = index_dir / "manifest.json"
    if not manifest.exists():
        fail(f"Index RAG introuvable : {manifest}\n"
             "Construisez-le : python rag/build_index.py "
             "--embedding-model intfloat/multilingual-e5-base")

    info = json.loads(manifest.read_text(encoding="utf-8"))
    if not info.get("complete"):
        fail(f"L'index RAG est incomplet ({info.get('vector_indexed')}/"
             f"{info.get('total_passages')} passages). Terminez-le :\n"
             "  python rag/build_index.py --resume "
             f"--embedding-model {info.get('embedding_model')}")

    folder = BUILD / "ragdata"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    shutil.copytree(index_dir, folder / "index")
    for name in ("retriever.py", "build_index.py", "query_language.py"):
        source = ROOT / "rag" / name
        if not source.exists():
            fail(f"Fichier du moteur de recherche introuvable : {source}")
        shutil.copy2(source, folder / name)

    total = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    metadata = {
        "title": "GabonLLM RAG index",
        "id": f"{username}/{RAG_DATASET_SLUG}",
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    (folder / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[RAGDATA] {info['vector_indexed']} passages, "
          f"modèle « {info['embedding_model']} », {total / 1048576:.0f} Mo")

    existing = kaggle("datasets", "list", "--mine", "-s", RAG_DATASET_SLUG)
    if RAG_DATASET_SLUG in (existing.stdout or ""):
        print("[RAGDATA] Dataset existant : nouvelle version...")
        res = kaggle("datasets", "version", "-p", str(folder),
                     "-m", "mise a jour de l index RAG", "--dir-mode", "zip")
    else:
        print("[RAGDATA] Création du Dataset (téléversement de 158 Mo)...")
        res = kaggle("datasets", "create", "-p", str(folder), "--dir-mode", "zip")

    output = (res.stdout or "") + (res.stderr or "")
    print(output)
    if res.returncode != 0 or "error" in output.lower():
        fail("Échec de la publication de l'index RAG.")
    print(f"[RAGDATA] OK -> "
          f"https://www.kaggle.com/datasets/{username}/{RAG_DATASET_SLUG}")
    return 0


def cmd_dataset(username: str) -> int:
    folder = build_dataset_folder(username)
    existing = kaggle("datasets", "list", "--mine", "-s", DATASET_SLUG)
    is_update = DATASET_SLUG in (existing.stdout or "")

    if is_update:
        print("[DATA] Dataset existant : publication d'une nouvelle version...")
        res = kaggle("datasets", "version", "-p", str(folder),
                     "-m", "mise a jour des jeux d'entrainement", "--dir-mode", "zip")
    else:
        print("[DATA] Création du Dataset...")
        res = kaggle("datasets", "create", "-p", str(folder), "--dir-mode", "zip")

    print((res.stdout or "") + (res.stderr or ""))
    if res.returncode != 0:
        fail("Échec de la publication du Dataset.")
    print(f"[DATA] OK -> https://www.kaggle.com/datasets/{username}/{DATASET_SLUG}")
    return 0


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

def build_kernel_folder(stage: str, username: str) -> Path:
    slug = KERNEL_SLUGS[stage]
    folder = BUILD / stage
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    script = HERE / "scripts" / f"{stage}_train.py"
    if not script.exists():
        fail(f"Script de kernel introuvable : {script}")
    shutil.copy2(script, folder / f"{slug}.py")

    metadata = {
        "id": f"{username}/{slug}",
        # Le titre doit se réduire exactement au slug de l'identifiant, sinon
        # Kaggle avertit que le titre « ne résout pas vers l'id spécifié ».
        "title": f"gabonllm {stage}",
        "code_file": f"{slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        # L'étape GGUF est purement CPU : conversion et quantification
        # n'utilisent pas le GPU. La déclarer sans GPU évite de consommer
        # le quota hebdomadaire, réservé à l'entraînement et à l'évaluation.
        "enable_gpu": stage != "gguf",
        "enable_tpu": False,
        # Internet est indispensable : le kernel télécharge le modèle de base
        # depuis Hugging Face et installe ses dépendances.
        "enable_internet": True,
        "dataset_sources": ([f"{username}/{DATASET_SLUG}"]
                            + ([f"{username}/{RAG_DATASET_SLUG}"]
                               if stage == "ragev" else [])),
        "competition_sources": [],
        # Un kernel peut consommer la sortie d'un autre : Kaggle la monte dans
        # /kaggle/input/<slug>/. Le SFT lit ainsi le modèle du CPT, et
        # l'évaluation lit les deux — sans qu'aucun de ces modèles, qui pèsent
        # environ 6 Go chacun, ne transite par votre machine.
        "kernel_sources": {
            "cpt": [],
            "sft": [f"{username}/{KERNEL_SLUGS['cpt']}"],
            "eval": [f"{username}/{KERNEL_SLUGS['cpt']}",
                     f"{username}/{KERNEL_SLUGS['sft']}"],
            "gguf": [f"{username}/{KERNEL_SLUGS['sft']}"],
            "ragev": [f"{username}/{KERNEL_SLUGS['sft']}"],
        }[stage],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


def cmd_push(stage: str, username: str) -> int:
    required = STAGE_DEPENDS_ON.get(stage)
    if required:
        status = kernel_status(stage=required, username=username)
        if status != "complete":
            print(f"[STOP] Le kernel {required.upper()} est au statut « {status} ».")
            print(f"[STOP] L'étage {stage.upper()} a besoin de sa sortie. Lancez d'abord :")
            print(f"       python kaggle_run/run.py watch {required}")
            return 1

    folder = build_kernel_folder(stage, username)
    print(f"[{stage.upper()}] Soumission du kernel {username}/{KERNEL_SLUGS[stage]}...")
    res = kaggle("kernels", "push", "-p", str(folder))
    output = (res.stdout or "") + (res.stderr or "")
    print(output)

    # Le CLI Kaggle renvoie un code de sortie 0 même lorsque le serveur refuse la
    # soumission : il se contente d'imprimer « Kernel push error: ... ». Sans cette
    # détection, le script annoncerait un succès alors que rien n'a été soumis.
    if res.returncode != 0 or "kernel push error" in output.lower():
        reason = next((l.strip() for l in output.splitlines()
                       if "push error" in l.lower()), "cause inconnue")
        print(f"\n[{stage.upper()}] ÉCHEC DE LA SOUMISSION — {reason}")
        if "too new" in output.lower():
            print(f"[{stage.upper()}] Kaggle bloque l'exécution de notebooks sur les comptes")
            print(f"[{stage.upper()}] récents. Pour lever ce blocage :")
            print(f"[{stage.upper()}]   1. Vérifiez votre téléphone "
                  f"(Settings > Account > Phone Verification)")
            print(f"[{stage.upper()}]   2. Attendez puis relancez cette même commande")
            print(f"[{stage.upper()}] Le Dataset est déjà publié : rien d'autre à refaire.")
        return 1

    print(f"[{stage.upper()}] Soumis -> "
          f"https://www.kaggle.com/code/{username}/{KERNEL_SLUGS[stage]}")
    return 0


def kernel_status(stage: str, username: str) -> str:
    res = kaggle("kernels", "status", f"{username}/{KERNEL_SLUGS[stage]}")
    text = ((res.stdout or "") + (res.stderr or "")).lower()
    for state in ("complete", "running", "queued", "error", "cancelled"):
        if state in text:
            return state
    return "unknown"


def cmd_watch(stage: str, username: str, interval: int = 120,
              timeout_hours: float = 13.0) -> int:
    """Interroge le statut jusqu'à ce que le kernel se termine."""
    slug = f"{username}/{KERNEL_SLUGS[stage]}"
    print(f"[{stage.upper()}] Suivi de {slug} (sondage toutes les {interval} s)")
    print(f"[{stage.upper()}] Interrompez avec Ctrl+C : cela n'arrête PAS le kernel.")
    deadline = time.time() + timeout_hours * 3600
    last = None

    while time.time() < deadline:
        status = kernel_status(stage, username)
        if status != last:
            stamp = time.strftime("%H:%M:%S")
            print(f"[{stage.upper()}] {stamp} statut : {status}")
            last = status
        if status in ("complete", "error", "cancelled"):
            if status == "complete":
                print(f"[{stage.upper()}] Terminé. Récupérez les sorties :")
                print(f"                python kaggle_run/run.py fetch {stage}")
                return 0
            print(f"[{stage.upper()}] Échec. Consultez le journal :")
            print(f"                python kaggle_run/run.py logs {stage}")
            return 1
        time.sleep(interval)

    print(f"[{stage.upper()}] Délai dépassé ({timeout_hours} h).")
    return 1


def cmd_logs(stage: str, username: str, tail: int = 60) -> int:
    """Affiche le journal du kernel, en texte lisible.

    Kaggle renvoie le journal sous forme de tableau JSON d'événements
    ``{"stream_name", "time", "data"}``, pratiquement illisible tel quel. On le
    reformate, et on met en évidence la dernière exception : c'est presque
    toujours la seule chose qui intéresse.
    """
    res = kaggle("kernels", "logs", f"{username}/{KERNEL_SLUGS[stage]}")
    raw = (res.stdout or "") + (res.stderr or "")
    if res.returncode != 0 and not raw.strip().startswith("["):
        print(raw)
        return res.returncode

    start = raw.find("[")
    try:
        events = json.loads(raw[start:]) if start >= 0 else []
    except json.JSONDecodeError:
        print(raw[-8000:])
        return 0

    lines = [str(e.get("data", "")).rstrip("\n") for e in events]
    print(f"--- {KERNEL_SLUGS[stage]} : {len(lines)} lignes de journal ---")
    for line in lines[-tail:]:
        print(line)

    errors = [l for l in lines if "Error" in l or "Exception" in l or "Traceback" in l]
    if errors:
        print(f"\n--- lignes d'erreur ({len(errors)}) ---")
        for line in errors[-12:]:
            print(line)
    return 0


def cmd_fetch(stage: str, username: str, gguf_only: bool = False) -> int:
    dest = ROOT / "models" if gguf_only else BUILD / f"{stage}_output"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[{stage.upper()}] Téléchargement des sorties vers {dest}...")
    res = kaggle("kernels", "output", f"{username}/{KERNEL_SLUGS[stage]}", "-p", str(dest))
    print((res.stdout or "") + (res.stderr or ""))
    if res.returncode != 0:
        fail(f"Échec de la récupération des sorties du kernel {stage}.")

    for path in sorted(dest.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(dest)}  ({path.stat().st_size / 1048576:.1f} Mo)")

    gguf = list(dest.rglob("*.gguf"))
    if gguf:
        print("\n[OK] GGUF récupéré. Mise en service locale :")
        print(f"     copy \"{gguf[0]}\" \"{ROOT / 'models'}\"")
        print("     ollama create gabonllm -f models/Modelfile")
    return 0


def cmd_check(username: str) -> int:
    check_auth()
    print(f"[CHECK] Authentification : OK")
    print(f"[CHECK] Utilisateur      : {username}")

    res = kaggle("quota")
    print(f"[CHECK] Quota            : {(res.stdout or res.stderr or '').strip()[:200]}")

    missing = [f for f in DATA_FILES if not (TRAIN_DATA / f).exists()]
    print(f"[CHECK] Données locales  : "
          f"{'OK (' + str(len(DATA_FILES)) + ' fichiers)' if not missing else 'MANQUE ' + str(missing)}")

    for stage in KERNEL_SLUGS:
        print(f"[CHECK] Kernel {stage:<10}: {kernel_status(stage, username)}")

    print("\n[CHECK] Rappel : la vérification du téléphone sur Kaggle "
          "(Settings > Phone Verification)")
    print("        est obligatoire pour que enable_gpu et enable_internet soient acceptés.")
    return 0


def cmd_all(username: str) -> int:
    """Chaîne complète : données, CPT, attente, SFT, attente, récupération."""
    steps = [
        ("Publication du Dataset", lambda: cmd_dataset(username)),
        ("Soumission du CPT", lambda: cmd_push("cpt", username)),
        ("Attente du CPT", lambda: cmd_watch("cpt", username)),
        ("Soumission du SFT", lambda: cmd_push("sft", username)),
        ("Attente du SFT", lambda: cmd_watch("sft", username)),
        ("Récupération du GGUF", lambda: cmd_fetch("sft", username, gguf_only=True)),
        ("Soumission de l'évaluation", lambda: cmd_push("eval", username)),
        ("Attente de l'évaluation", lambda: cmd_watch("eval", username)),
        ("Récupération des résultats", lambda: cmd_fetch("eval", username)),
    ]
    for i, (label, fn) in enumerate(steps, start=1):
        print(f"\n{'=' * 78}\n[{i}/{len(steps)}] {label}\n{'=' * 78}")
        if fn() != 0:
            print(f"\n[STOP] Échec à l'étape « {label} ».")
            return 1
    print("\n[OK] Chaîne complète terminée.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "dataset", "ragdata", "push",
                                            "watch", "logs", "fetch", "all"))
    parser.add_argument("stage", nargs="?",
                        choices=("cpt", "sft", "eval", "gguf", "ragev"))
    parser.add_argument("--username", help="Nom d'utilisateur Kaggle (mémorisé ensuite)")
    parser.add_argument("--interval", type=int, default=120,
                        help="Intervalle de sondage en secondes (watch)")
    parser.add_argument("--gguf", action="store_true",
                        help="fetch : écrire directement dans models/")
    args = parser.parse_args()

    if args.command in ("push", "watch", "logs", "fetch") and not args.stage:
        parser.error(f"La commande « {args.command} » exige un étage : cpt, sft ou eval.")

    username = resolve_username(args.username)
    BUILD.mkdir(parents=True, exist_ok=True)

    if args.command != "check":
        check_auth()

    return {
        "check": lambda: cmd_check(username),
        "dataset": lambda: cmd_dataset(username),
        "ragdata": lambda: cmd_ragdata(username),
        "push": lambda: cmd_push(args.stage, username),
        "watch": lambda: cmd_watch(args.stage, username, args.interval),
        "logs": lambda: cmd_logs(args.stage, username),
        "fetch": lambda: cmd_fetch(args.stage, username, args.gguf),
        "all": lambda: cmd_all(username),
    }[args.command]()


if __name__ == "__main__":
    sys.exit(main())
