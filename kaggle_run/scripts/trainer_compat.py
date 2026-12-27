#!/usr/bin/env python3
"""trainer_compat.py — construit un TrainingArguments compatible toutes versions.

POURQUOI CE MODULE EXISTE
    L'image Kaggle évolue sans préavis. Deux kernels ont échoué à cause de cela :

      1. Des versions figées (``transformers==4.44.2``) incompatibles avec
         Python 3.13 : pip échouait silencieusement et le kernel plantait plus
         tard sur ``bitsandbytes``.
      2. Une fois les pins retirés, l'image fournit **transformers v5**, où
         plusieurs arguments de ``TrainingArguments`` ont disparu :
         ``TypeError: __init__() got an unexpected keyword argument 'warmup_ratio'``

    Découvrir ces incompatibilités une par une coûte un run raté à chaque fois —
    soit vingt minutes de file d'attente et de chargement de modèle. Ce module
    renverse l'approche : il **interroge la signature réellement disponible** et
    ne transmet que les arguments acceptés, en convertissant ce qui peut l'être
    et en signalant clairement ce qui a été écarté.

    Ce module voyage dans le Dataset Kaggle avec ``metrics.py``, car un kernel de
    type « script » n'emporte qu'un seul fichier de code.
"""

from __future__ import annotations

import dataclasses
import inspect


def accepted_fields(cls) -> set[str]:
    """Noms d'arguments réellement acceptés par ``cls``."""
    names: set[str] = set()
    try:
        names |= set(inspect.signature(cls.__init__).parameters)
    except (TypeError, ValueError):
        pass
    if dataclasses.is_dataclass(cls):
        names |= {f.name for f in dataclasses.fields(cls)}
    names.discard("self")
    names.discard("kwargs")
    return names


def build_training_arguments(cls, *, total_steps_hint: int | None = None, **wanted):
    """Instancie ``TrainingArguments`` en filtrant les arguments non supportés.

    Deux conversions sont tentées avant d'écarter un argument :

    ``warmup_ratio`` -> ``warmup_steps``
        Supprimé dans transformers v5. S'il est absent mais que
        ``warmup_steps`` existe, le ratio est converti à partir de
        ``total_steps_hint`` (ou ramené à une valeur plancher raisonnable).

    ``eval_strategy`` <-> ``evaluation_strategy``
        Le nom a changé entre les versions ; on bascule vers celui qui existe.

    Les arguments restés sans équivalent sont écartés et listés dans le journal :
    l'entraînement part avec la valeur par défaut de la bibliothèque plutôt que
    d'échouer, et le choix reste visible dans le rapport d'exécution.
    """
    available = accepted_fields(cls)

    # --- warmup_ratio -> warmup_steps ---
    if "warmup_ratio" in wanted and "warmup_ratio" not in available:
        ratio = wanted.pop("warmup_ratio")
        if "warmup_steps" in available and "warmup_steps" not in wanted:
            steps = int(total_steps_hint * ratio) if total_steps_hint else 20
            wanted["warmup_steps"] = max(steps, 10)
            print(f"[COMPAT] warmup_ratio={ratio} -> warmup_steps="
                  f"{wanted['warmup_steps']}", flush=True)

    # --- eval_strategy <-> evaluation_strategy ---
    for new, old in (("eval_strategy", "evaluation_strategy"),
                     ("evaluation_strategy", "eval_strategy")):
        if new in wanted and new not in available and old in available:
            wanted[old] = wanted.pop(new)
            print(f"[COMPAT] {new} -> {old}", flush=True)

    kept = {k: v for k, v in wanted.items() if k in available}
    dropped = sorted(set(wanted) - set(kept))
    if dropped:
        print(f"[COMPAT] Arguments non supportés par cette version, écartés : "
              f"{dropped}", flush=True)
        print(f"[COMPAT] Les valeurs par défaut de la bibliothèque s'appliquent.",
              flush=True)

    return cls(**kept)


def self_test() -> int:
    """Vérifie le filtrage sans dépendre de transformers."""

    @dataclasses.dataclass
    class FakeV5:
        output_dir: str = "out"
        warmup_steps: int = 0
        eval_strategy: str = "no"
        learning_rate: float = 1e-4

    print("Auto-test de trainer_compat :")
    ok = True

    args = build_training_arguments(
        FakeV5, total_steps_hint=1000,
        output_dir="x", warmup_ratio=0.03, evaluation_strategy="steps",
        learning_rate=5e-5, optim="paged_adamw_8bit", bf16=True,
    )
    checks = [
        ("warmup_ratio converti", args.warmup_steps == 30),
        ("evaluation_strategy renommé", args.eval_strategy == "steps"),
        ("learning_rate conservé", args.learning_rate == 5e-5),
        ("output_dir conservé", args.output_dir == "x"),
        ("arguments inconnus écartés", not hasattr(args, "optim")),
    ]
    for label, good in checks:
        ok &= good
        print(f"  {'OK  ' if good else 'ÉCHEC'} {label}")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
