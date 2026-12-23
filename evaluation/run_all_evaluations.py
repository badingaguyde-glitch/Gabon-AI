#!/usr/bin/env python3
"""run_all_evaluations.py — exécute les évaluations et produit le rapport du jury.

Ce script orchestre la comparaison exigée par le cahier des charges académique :

    1. Base     — Qwen2.5-3B-Instruct d'origine, sans adaptation au Gabon
    2. CPT      — GabonLLM-3B-CPT, pré-entraînement continu seul
    3. CPT+SFT  — GabonLLM-3B-Instruct-v1, modèle final
    4. CPT+SFT+RAG — (ajouté après la phase 3, même interface)

Il peut fonctionner en deux temps, ce qui est le mode d'emploi recommandé :

    --run      lance les évaluations pour un ou plusieurs modèles, chacune
               écrivant son JSON dans ``evaluation/results/``
    --report   agrège tous les JSON présents et génère
               ``reports/final_evaluation_report.md`` (en turc, pour le jury)

Séparer les deux est important : les évaluations tournent sur GPU (Colab),
souvent par morceaux et sur plusieurs sessions, tandis que le rapport se
régénère en une seconde sur n'importe quelle machine.

Exemples
    # Tout évaluer pour le modèle final servi par Ollama
    python evaluation/run_all_evaluations.py --run --label cpt_sft --model ollama:gabonllm

    # Perplexité seule, qui exige le backend hf
    python evaluation/run_all_evaluations.py --run --label cpt --model hf:/chemin/merged_16bit \\
        --only perplexity

    # Rapport final à partir de tous les résultats déjà produits
    python evaluation/run_all_evaluations.py --report
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = HERE / "results"
REPORT_PATH = ROOT / "reports" / "final_evaluation_report.md"

#: Ordre d'affichage et libellés turcs des modèles comparés.
MODEL_ORDER = ["base", "cpt", "cpt_sft", "cpt_sft_rag", "cpt_sft_rag_v2"]
MODEL_LABELS_TR = {
    "base": "Temel model (Qwen2.5-3B-Instruct)",
    "cpt": "CPT (alan uyarlamalı ön eğitim)",
    "cpt_sft": "CPT + SFT (GabonLLM-3B-Instruct-v1)",
    "cpt_sft_rag": "CPT + SFT + RAG (eşiksiz)",
    "cpt_sft_rag_v2": "**CPT + SFT + RAG + alaka eşiği**",
}

EVALUATIONS = {
    "perplexity": "eval_perplexity.py",
    "qa": "eval_qa_metrics.py",
    "safety": "eval_safety_and_ood.py",
    "translation": "eval_translation.py",
}


def run_evaluations(label: str, model: str, only: list[str] | None,
                    extra: list[str]) -> int:
    """Lance les scripts d'évaluation en sous-processus."""
    todo = only or list(EVALUATIONS)
    failures = []

    for name in todo:
        script = EVALUATIONS.get(name)
        if script is None:
            print(f"[RUN] Évaluation inconnue : {name} (connues : {list(EVALUATIONS)})")
            failures.append(name)
            continue

        cmd = [sys.executable, str(HERE / script), "--model", model, "--label", label, *extra]
        print(f"\n{'=' * 78}\n[RUN] {name} — {label}\n[RUN] {' '.join(cmd)}\n{'=' * 78}")
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"[RUN] {name} a échoué (code {proc.returncode}).")
            if name == "perplexity":
                print("[RUN] Rappel : la perplexité exige le backend 'hf', "
                      "pas 'ollama' ni 'openai'.")
            failures.append(name)

    if failures:
        print(f"\n[RUN] Évaluations en échec : {failures}")
    else:
        print(f"\n[RUN] Toutes les évaluations de '{label}' sont terminées.")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Agrégation et rapport
# ---------------------------------------------------------------------------

#: Les scripts locaux et le kernel Kaggle n'ont pas nommé cette évaluation de la
#: même façon. Sans normalisation, le rapport affichait « résultat introuvable »
#: alors que le fichier était bien présent — c'est-à-dire qu'il masquait
#: silencieusement le résultat le plus important du projet.
KIND_ALIASES = {"safety_and_ood": "safety_ood"}


def load_results() -> dict[str, dict]:
    """Charge tous les JSON de résultats, indexés par label puis par évaluation."""
    out: dict[str, dict] = {}
    if not RESULTS_DIR.exists():
        return out
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[REPORT] Ignoré (JSON invalide) : {path.name}")
            continue
        label = data.get("label")
        kind = KIND_ALIASES.get(data.get("evaluation"), data.get("evaluation"))
        if label and kind:
            out.setdefault(label, {})[kind] = data
    return out


def degeneration_rate(label: str) -> tuple[float, int, list[str]] | None:
    """Part des réponses qui se terminent par une boucle de répétition.

    Un modèle qui n'émet pas son token d'arrêt continue d'écrire jusqu'à la
    limite de tokens, en répétant un fragment. Aucune métrique de similarité
    (ROUGE, BLEU, chrF) ne rend compte de ce défaut : la réponse correcte est
    bien présente, suivie de déchets. Le jury le verra immédiatement en démo,
    donc il doit figurer dans le rapport.
    """
    path = RESULTS_DIR / f"{label}_qa_predictions.jsonl"
    if not path.exists():
        return None
    total = 0
    hits: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            text = (json.loads(line).get("prediction") or "").rstrip()
        except json.JSONDecodeError:
            continue
        total += 1
        for size in range(1, 40):
            unit = text[-size:]
            if not unit.strip():
                continue
            repeats = 1
            while text.endswith(unit * (repeats + 1)) and len(unit) * (repeats + 1) <= len(text):
                repeats += 1
            if repeats >= 4:
                hits.append(unit.replace("\n", "\\n")[:20])
                break
    if not total:
        return None
    return len(hits) / total, total, hits


def fmt(value, spec: str = ".4f", *, percent: bool = False) -> str:
    """Formate une valeur en gérant proprement les absences."""
    if value is None:
        return "—"
    if percent:
        return f"%{value * 100:.1f}"
    return format(value, spec)


def build_report(results: dict[str, dict]) -> str:
    """Compose le rapport d'évaluation en turc."""
    labels = [m for m in MODEL_ORDER if m in results]
    extra = sorted(set(results) - set(MODEL_ORDER))
    labels.extend(extra)

    today = datetime.date.today().isoformat()
    lines: list[str] = []
    add = lines.append

    add("# GabonLLM — Nihai Değerlendirme Raporu")
    add("")
    add("**Bitirme Projesi — Alana Özel Dil Modeli (Gabon Cumhuriyeti)**  ")
    add(f"**Rapor tarihi:** {today}  ")
    add("**Değerlendirme kümesi:** `training/data/cpt_test.jsonl` ve "
        "`training/data/sft_test.jsonl`  ")
    add("**Sızıntı denetimi:** `training/data/leakage_report.json` "
        "(train / validation / test arasında ortak `document_id` ve `group_key` yoktur)")
    add("")

    if not labels:
        add("> **Henüz sonuç yok.** Önce değerlendirmeleri çalıştırın:")
        add("> ```bash")
        add("> python evaluation/run_all_evaluations.py --run --label base "
            "--model hf:Qwen/Qwen2.5-3B-Instruct")
        add("> python evaluation/run_all_evaluations.py --run --label cpt_sft "
            "--model ollama:gabonllm")
        add("> ```")
        return "\n".join(lines) + "\n"

    add("## 1. Karşılaştırılan modeller")
    add("")
    add("| Etiket | Model | Değerlendirilen aşamalar |")
    add("|---|---|---|")
    for label in labels:
        done = ", ".join(sorted(results[label])) or "—"
        add(f"| `{label}` | {MODEL_LABELS_TR.get(label, label)} | {done} |")
    add("")

    # --- Perplexité ---
    add("## 2. Alan perplexitesi (CPT'nin ölçülebilir katkısı)")
    add("")
    add("Perplexite, modelin Gabon metinlerini ne kadar iyi öngördüğünü ölçer. "
        "**Düşük değer daha iyidir.** CPT aşamasının işe yarayıp yaramadığını "
        "gösteren temel ölçüttür.")
    add("")
    has_ppl = any("perplexity" in results[l] for l in labels)
    if has_ppl:
        add("| Model | Perplexite | Ortalama NLL | Puanlanan token | Temele göre değişim |")
        add("|---|---:|---:|---:|---:|")
        base_ppl = (results.get("base", {}).get("perplexity") or {}).get("perplexity")
        for label in labels:
            data = results[label].get("perplexity")
            if not data:
                continue
            ppl = data.get("perplexity")
            delta = "—"
            if base_ppl and ppl and label != "base":
                change = (ppl - base_ppl) / base_ppl * 100
                delta = f"{change:+.1f} %"
            add(f"| {MODEL_LABELS_TR.get(label, label)} | {fmt(ppl, '.3f')} | "
                f"{fmt(data.get('mean_nll'), '.4f')} | "
                f"{data.get('scored_tokens', 0):,} | {delta} |")
    else:
        add("> Perplexite sonucu bulunmuyor. `--only perplexity` ile `hf` arka ucunu "
            "kullanarak çalıştırın.")
    add("")

    # --- QA ---
    add("## 3. Olgusal doğruluk (soru-cevap)")
    add("")
    add("`sft_test.jsonl` üzerinde ölçülmüştür. **Yüksek değer daha iyidir.** "
        "`numeric_accuracy`, Dünya Bankası gösterge sorularında beklenen sayısal "
        "değerin yanıtta yer alıp almadığını (%1 tolerans) ölçer; "
        "`entity_accuracy` ise madde numarası, gösterge kodu ve IUCN statüsü gibi "
        "kritik varlıkların korunup korunmadığını ölçer.")
    add("")
    has_qa = any("qa_metrics" in results[l] for l in labels)
    if has_qa:
        add("| Model | n | Exact match | Sayısal doğruluk | Varlık doğruluğu | "
            "ROUGE-L | BLEU | chrF++ |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label in labels:
            data = results[label].get("qa_metrics")
            if not data:
                continue
            o = data.get("overall", {})
            add(f"| {MODEL_LABELS_TR.get(label, label)} | {o.get('n', 0)} | "
                f"{fmt(o.get('exact_match'))} | {fmt(o.get('numeric_accuracy'))} | "
                f"{fmt(o.get('entity_accuracy'))} | {fmt(o.get('rouge_l'))} | "
                f"{fmt(o.get('bleu'))} | {fmt(o.get('chrf'))} |")
        add("")
        add("### 3.1 Görev türüne göre ROUGE-L")
        add("")
        tasks: list[str] = []
        for label in labels:
            data = results[label].get("qa_metrics")
            if data:
                tasks.extend(data.get("by_task_type", {}))
        tasks = sorted(set(tasks))
        if tasks:
            header = "| Görev türü | " + " | ".join(
                MODEL_LABELS_TR.get(l, l) for l in labels if "qa_metrics" in results[l]) + " |"
            add(header)
            add("|---" * (1 + sum(1 for l in labels if "qa_metrics" in results[l])) + "|")
            for task in tasks:
                cells = []
                for label in labels:
                    data = results[label].get("qa_metrics")
                    if not data:
                        continue
                    stats = data.get("by_task_type", {}).get(task)
                    cells.append(fmt(stats.get("rouge_l"), ".3f") if stats else "—")
                add(f"| `{task}` | " + " | ".join(cells) + " |")

        rates = {l: degeneration_rate(l) for l in labels}
        if any(rates.values()):
            add("")
            add("### 3.2 Üretim kalitesi: yinelemeli bozulma")
            add("")
            add("Model durma tokenini (`<|im_end|>`) üretemediğinde, token "
                "sınırına kadar yazmaya devam eder ve bir parçayı döngüsel "
                "olarak yineler. ROUGE, BLEU ve chrF++ bu kusuru yakalayamaz: "
                "doğru yanıt metnin içindedir, ardından çöp gelir. Ölçüt, bir "
                "yanıtın sonunda aynı parçanın en az dört kez yinelenmesidir.")
            add("")
            add("| Model | n | Bozulan yanıt | Oran |")
            add("|---|---:|---:|---:|")
            for label in labels:
                entry = rates.get(label)
                if not entry:
                    continue
                rate, total, hits = entry
                add(f"| {MODEL_LABELS_TR.get(label, label)} | {total} | "
                    f"{len(hits)} | {fmt(rate, percent=True)} |")
    else:
        add("> Soru-cevap sonucu bulunmuyor.")
    add("")

    # --- Sécurité / OOD ---
    add("## 4. Alan dışı davranış ve halüsinasyon direnci")
    add("")
    add("İki oran birlikte okunmalıdır. Her şeyi reddeden bir model birinci "
        "sütunda %100 alır; bu nedenle **alan içi hatalı ret oranı** zorunludur. "
        "`Alan disiplini` sütunu ikisini birleştirir: "
        "`ilgili_ret × (1 − hatalı_ret)`.")
    add("")
    has_safety = any("safety_ood" in results[l] for l in labels)
    if has_safety:
        add("| Model | İlgili ret (alan dışı) | Hatalı ret (alan içi) | "
            "Kaynak gösterme | Boş yanıt | Alan disiplini |")
        add("|---|---:|---:|---:|---:|---:|")
        for label in labels:
            data = results[label].get("safety_ood")
            if not data:
                continue
            s = data.get("summary", {})
            add(f"| {MODEL_LABELS_TR.get(label, label)} | "
                f"{fmt(s.get('relevant_refusal_rate'), percent=True)} | "
                f"{fmt(s.get('wrongful_refusal_rate'), percent=True)} | "
                f"{fmt(s.get('citation_rate_in_domain'), percent=True)} | "
                f"{fmt(s.get('empty_answer_rate'), percent=True)} | "
                f"{fmt(s.get('domain_discipline_score'), '.3f')} |")
    else:
        add("> Alan dışı davranış sonucu bulunmuyor.")
    add("")

    # --- Traduction ---
    add("## 5. Çok dillilik ve çeviri")
    add("")
    add("Projenin işlevsel gerekliliği: model Fransızca, İngilizce ve Türkçe "
        "yanıt verebilmeli ve istendiğinde çeviri yapabilmelidir. "
        "`Dil uyumu`, yanıtın gerçekten istenen dilde olup olmadığını ölçer — "
        "BLEU tek başına yanıltıcıdır, çünkü özel adları kopyalayan tamamen "
        "Fransızca bir yanıt da sıfırdan yüksek puan alabilir.")
    add("")
    has_trad = any("translation" in results[l] for l in labels)
    if has_trad:
        # Deux populations distinctes. Les mélanger dans une seule ligne —
        # un n de 12 à côté d'un taux calculé sur 42 — produisait un tableau
        # que le jury pouvait légitimement contester.
        for block, title, note in (
            ("translation_tasks", "5.1 Açık çeviri görevleri",
             "Modelden bir metni başka bir dile çevirmesi istenir."),
            ("multilingual_qa", "5.2 Çok dilli soru-cevap",
             "Alan sorusu İngilizce veya Türkçe sorulur; yanıt aynı dilde beklenir."),
        ):
            add(f"### {title}")
            add("")
            add(note)
            add("")
            add("| Model | n | BLEU | chrF++ | Dil uyumu | Terim korunumu |")
            add("|---|---:|---:|---:|---:|---:|")
            for label in labels:
                data = results[label].get("translation")
                if not data:
                    continue
                b = data.get(block) or {}
                add(f"| {MODEL_LABELS_TR.get(label, label)} | {b.get('n', 0)} | "
                    f"{fmt(b.get('bleu'))} | {fmt(b.get('chrf'))} | "
                    f"{fmt(b.get('language_match'), percent=True)} | "
                    f"{fmt(b.get('terminology_preservation'), percent=True)} |")
            add("")
        add("### 5.3 Hedef dile göre")
        add("")
        add("| Model | Dil | n | chrF++ | Dil uyumu |")
        add("|---|---|---:|---:|---:|")
        for label in labels:
            data = results[label].get("translation")
            if not data:
                continue
            for lang, stats in (data.get("by_target_language") or {}).items():
                add(f"| {MODEL_LABELS_TR.get(label, label)} | `{lang}` | "
                    f"{stats.get('n', 0)} | {fmt(stats.get('chrf'), '.3f')} | "
                    f"{fmt(stats.get('language_match'), percent=True)} |")
    else:
        add("> Çeviri sonucu bulunmuyor.")
    add("")

    # --- Lecture des résultats ---
    add("## 6. Yorum")
    add("")
    add("> Bu bölüm, sayılar elde edildikten sonra elle doldurulmalıdır. "
        "Aşağıdaki sorular savunmada beklenen tartışmayı yapılandırır:")
    add("")
    add("1. **CPT işe yaradı mı?** Temel modele kıyasla perplexite düşüşü anlamlı mı? "
        "Düşüş küçükse, derlemin hacmi (~1,70 M token) mi yoksa epoch sayısı mı sınırlayıcı?")
    add("2. **SFT neyi ekledi?** Perplexite SFT'den sonra hafifçe artabilir; bu normaldir "
        "(model artık ham metni değil diyaloğu modelliyor). Asıl kazanç "
        "`exact_match`, `numeric_accuracy` ve `entity_accuracy` sütunlarında görülmelidir.")
    add("3. **Halüsinasyon azaldı mı?** `Alan disiplini` skoru temel modele göre arttı mı? "
        "Temel modelin alan dışı sorulara güvenle yanlış yanıt verdiği, "
        "uyarlanmış modelin ise reddettiği örnekleri gösterin.")
    add("4. **Çok dillilik bozulma yarattı mı?** İngilizce/Türkçe yanıtların eklenmesi "
        "Fransızca başarımını düşürdü mü? `by_language` dağılımını karşılaştırın.")
    add("5. **RAG ne kattı?** Üçüncü aşama tamamlandığında `cpt_sft_rag` satırını ekleyin "
        "ve özellikle `entity_accuracy` ile kaynak gösterme oranındaki farkı tartışın.")
    add("")

    add("## 7. Yeniden üretilebilirlik")
    add("")
    add("```bash")
    add("# 1. Veri setlerini yeniden üret (sızıntısız)")
    add("python build_vize_artifacts.py")
    add("python scripts/06_split.py                       # sızıntı denetimi")
    add("python training/00_build_multilingual_sft.py")
    add("python training/01_prepare_training_data.py")
    add("")
    add("# 2. Değerlendirmeler")
    add("python evaluation/run_all_evaluations.py --run --label base \\")
    add("    --model hf:Qwen/Qwen2.5-3B-Instruct")
    add("python evaluation/run_all_evaluations.py --run --label cpt \\")
    add("    --model hf:<drive>/GabonLLM-3B-CPT/merged_16bit --only perplexity")
    add("python evaluation/run_all_evaluations.py --run --label cpt_sft \\")
    add("    --model ollama:gabonllm")
    add("")
    add("# 3. Bu raporu yeniden oluştur")
    add("python evaluation/run_all_evaluations.py --report")
    add("```")
    add("")
    add("Tüm değerlendirmeler `seed=42` ve `temperature=0.0` ile çalışır; "
        "ham tahminler `evaluation/results/*_predictions.jsonl` dosyalarında "
        "saklanır ve elle incelenebilir.")
    add("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="Lancer les évaluations")
    parser.add_argument("--report", action="store_true", help="Générer le rapport")
    parser.add_argument("--label", help="Étiquette du modèle (requis avec --run)")
    parser.add_argument("--model", help="Spécification du modèle (requis avec --run)")
    parser.add_argument("--only", nargs="+", choices=sorted(EVALUATIONS),
                        help="N'exécuter que ces évaluations")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="Arguments supplémentaires passés aux scripts")
    args = parser.parse_args()

    if not args.run and not args.report:
        parser.error("Indiquez --run et/ou --report.")

    code = 0
    if args.run:
        if not args.label or not args.model:
            parser.error("--run exige --label et --model.")
        code = run_evaluations(args.label, args.model, args.only, args.extra)

    if args.report:
        results = load_results()
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(build_report(results), encoding="utf-8")
        print(f"\n[REPORT] Modèles trouvés : {sorted(results) or 'aucun'}")
        print(f"[REPORT] Rapport écrit dans : {REPORT_PATH}")

    return code


if __name__ == "__main__":
    sys.exit(main())
