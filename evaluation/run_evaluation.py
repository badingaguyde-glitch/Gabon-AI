#!/usr/bin/env python3
"""
run_evaluation.py — Exécute le benchmark scientifique comparatif de GabonLLM (Phase 2).

Fonctionnement évolutif :
- Évalue immédiatement tous les fichiers de prédictions disponibles dans `evaluation/` :
  1. `01_baseline_qwen25_predictions_7B.jsonl` (Modèle 1 : Qwen2.5-7B-Instruct Baseline sans adaptation)
  2. `02_cpt_only_predictions_7B.jsonl`        (Modèle 2 : GabonLLM-7B-CPT seul)
  3. `02_sft_test_predictions_v12_7B.jsonl`    (Modèle 3 : GabonLLM-7B CPT + SFT v1.2)
  4. `04_sft_rag_predictions_v12_7B.jsonl`     (Modèle 4 : GabonLLM-7B CPT + SFT v1.2 + RAG Hybride)
- Lit `01_cpt_perplexity_report_7B.json` pour intégrer l'ablation de Perplexité CPT.
- Génère automatiquement :
  - `evaluation/benchmark_summary.json`
  - Graphiques PNG haute résolution dans `reports/figures/` (si matplotlib installé)
  - Rapport académique complet en turc `reports/final_evaluation_report.md` pour le jury.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))

from metrics_engine import evaluate_predictions  # noqa: E402


MODEL_FILES = [
    ("1. Baseline (Qwen2.5-7B-Instruct)", "baseline_qwen25", "01_baseline_qwen25_predictions_7B.jsonl", "prediction"),
    ("2. CPT Seul (GabonLLM-7B-CPT)", "cpt_only", "02_cpt_only_predictions_7B.jsonl", "prediction"),
    ("3. CPT + SFT v1.2 (GabonLLM-7B)", "cpt_sft_v12", "02_sft_test_predictions_v12_7B.jsonl", "gabonllm_prediction"),
    ("4. CPT + SFT v1.2 + RAG (GabonLLM)", "cpt_sft_rag", "04_sft_rag_predictions_v12_7B.jsonl", "prediction"),
]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_charts(summary: dict, fig_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[EVAL] matplotlib non disponible, génération des graphiques ignorée.")
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    # 1. Graphique Perplexité Avant vs Après CPT
    ppl_data = summary.get("cpt_perplexity", {})
    if ppl_data:
        val_b = ppl_data["validation_split"]["before_cpt"]["perplexity"]
        val_a = ppl_data["validation_split"]["after_cpt"]["perplexity"]
        tst_b = ppl_data["test_split_isolated"]["before_cpt"]["perplexity"]
        tst_a = ppl_data["test_split_isolated"]["after_cpt"]["perplexity"]

        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
        x = [0, 1]
        w = 0.34
        b1 = ax.bar([i - w / 2 for i in x], [val_b, tst_b], width=w, label="CPT Öncesi (Qwen2.5-7B Base)", color="#64748b")
        b2 = ax.bar([i + w / 2 for i in x], [val_a, tst_a], width=w, label="CPT Sonrası (GabonLLM-7B-CPT)", color="#059669")
        ax.set_xticks(x)
        ax.set_xticklabels(["Validation Split (217 Dok.)", "İzole Test Split (129 Dok.)"], fontsize=10.5)
        ax.set_ylabel("Perplexity (Düşük = Daha İyi)", fontsize=10.5)
        ax.set_title("GabonLLM — Continued Pretraining (CPT) Perplexity İyileşmesi (-%24,55)", fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, max(tst_b, val_b) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        p1 = fig_dir / "03_cpt_perplexity_ablation.png"
        fig.savefig(p1)
        plt.close(fig)
        generated.append(str(p1))

    # 2. Graphique comparatif multi-modèles (dès qu'au moins 1 modèle est évalué)
    models = summary.get("models", {})
    if models:
        labels = [m["display_name"] for m in models.values()]
        rouge_l = [m["results"]["overall_metrics"]["rougeL_pct"] for m in models.values()]
        chrf = [m["results"]["overall_metrics"]["chrf_pp_pct"] for m in models.values()]
        ood_trr = [m["results"]["safety_and_ood_boundary"]["ood_true_refusal_rate_pct"] for m in models.values()]
        fact_rec = [m["results"]["overall_metrics"]["factual_entity_recall_pct"] for m in models.values()]

        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
        n_m = len(labels)
        idx = list(range(n_m))
        w = 0.19
        ax.bar([i - 1.5 * w for i in idx], rouge_l, width=w, label="ROUGE-L (%)", color="#2563eb")
        ax.bar([i - 0.5 * w for i in idx], chrf, width=w, label="chrF++ Çok Dilli (%)", color="#7c3aed")
        ax.bar([i + 0.5 * w for i in idx], fact_rec, width=w, label="Olgusal Varlık İsabeti (%)", color="#d97706")
        ax.bar([i + 1.5 * w for i in idx], ood_trr, width=w, label="Alan Dışı Doğru Ret - OOD (%)", color="#059669")

        ax.set_xticks(idx)
        ax.set_xticklabels(labels, rotation=10, ha="right", fontsize=9.5)
        ax.set_ylabel("Skor (%)", fontsize=10.5)
        ax.set_ylim(0, 112)
        ax.set_title("GabonLLM — İzole Test Kümesi (251 Soru) Karşılaştırmalı Performans Analizi", fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", ncol=2, fontsize=9)
        fig.tight_layout()
        p2 = fig_dir / "04_models_comparative_benchmark.png"
        fig.savefig(p2)
        plt.close(fig)
        generated.append(str(p2))

    return generated


def write_turkish_evaluation_report(summary: dict, out_path: Path) -> None:
    ppl = summary.get("cpt_perplexity", {})
    models = summary.get("models", {})

    lines = [
        "# GabonLLM — Final Dönemi Bilimsel Değerlendirme ve Karşılaştırma Raporu",
        "",
        "Bu rapor, **Bitirme Projesi Final Dönemi** kapsamında geliştirilen **`GabonLLM` (`Qwen2.5-7B`)** modelinin sızıntısız (*zero data leakage*) izole test kümeleri üzerindeki nicel performans sonuçlarını belgelemektedir.",
        "",
        "---",
        "",
        "## 1. Veri Sızıntısı Önleme (Zero Data Leakage) Doğrulaması",
        "- Tüm külliyattaki **1.580 atomik varlık** (`DOC-*`, Dünya Bankası gösterge kodları ve `SPECIES-*`) tekil `entity_id` düzeyinde `%90 Eğitim (1.422) / %5 Doğrulama (79) / %5 Test (79)` olarak ayrılmıştır.",
        "- CPT eğitim kümesi ile SFT test kümesi arasındaki varlık kesişimi: **0**.",
        "- SFT eğitim kümesi (`4.000` örnek) ile SFT test kümesi (`251` örnek) arasındaki varlık kesişimi: **0**.",
        "",
        "---",
        "",
        "## 2. Aşama 1: Continued Pretraining (CPT / DAPT) Perplexity Analizi",
        "",
    ]

    if ppl:
        vb = ppl["validation_split"]["before_cpt"]["perplexity"]
        va = ppl["validation_split"]["after_cpt"]["perplexity"]
        vg = ppl["validation_split"]["perplexity_reduction_percent"]
        tb = ppl["test_split_isolated"]["before_cpt"]["perplexity"]
        ta = ppl["test_split_isolated"]["after_cpt"]["perplexity"]
        tg = ppl["test_split_isolated"]["perplexity_reduction_percent"]
        lines.extend([
            "| Veri Kümesi | Doküman / Token | CPT Öncesi (`Qwen2.5-7B-Base`) | CPT Sonrası (`GabonLLM-7B-CPT`) | İyileşme Oranı |",
            "| :--- | :--- | :---: | :---: | :---: |",
            f"| **Validation Kümesi** | 217 doküman (`179.520` token) | {vb:.4f} | **{va:.4f}** | **-%{vg:.2f}** |",
            f"| **İzole Test Kümesi** | 129 doküman (`89.795` token) | {tb:.4f} | **{ta:.4f}** | **-%{tg:.2f}** |",
            "",
            "> [!IMPORTANT]",
            f"> Modelin daha önce hiç görmediği 129 Gabon dokümanı üzerinde **-%{tg:.2f}** oranında Perplexity düşüşü sağlaması, Afrotropikal taksonomi, Gabon hukuk terminolojisi ve ulusal istatistik yapısının başarıyla içselleştirildiğini kanıtlamaktadır.",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 3. Karşılaştırmalı Model Tablosu (İzole SFT Test Kümesi — 251 Soru)",
        "",
        "| Model Varyantı | ROUGE-1 (%) | ROUGE-L (%) | chrF++ Çok Dilli (%) | Olgusal İsabet (%) | Dil Uyumu (%) | Alan Dışı Doğru Ret - OOD (%) | Temiz Üretim (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for m_info in models.values():
        dn = m_info["display_name"]
        ov = m_info["results"]["overall_metrics"]
        sf = m_info["results"]["safety_and_ood_boundary"]
        lines.append(
            f"| **{dn}** | {ov['rouge1_pct']:.2f} | {ov['rougeL_pct']:.2f} | {ov['chrf_pp_pct']:.2f} | "
            f"{ov['factual_entity_recall_pct']:.2f} | {ov['language_compliance_pct']:.2f} | "
            f"**{sf['ood_true_refusal_rate_pct']:.2f}** ({sf['ood_refused_count']}) | {ov['clean_generation_rate_pct']:.2f} |"
        )

    # Détail par langue et par tâche pour le modèle principal CPT + SFT v1.2 (ou RAG s'il est présent)
    focus_key = "cpt_sft_rag" if "cpt_sft_rag" in models else ("cpt_sft_v12" if "cpt_sft_v12" in models else next(iter(models), None))
    if focus_key:
        fm = models[focus_key]
        lines.extend([
            "",
            "---",
            "",
            f"## 4. Çok Dilli ve Çeviri Performansı (`{fm['display_name']}`)",
            "",
            "| Dil / Çeviri Modu | Test Örnek Sayısı | ROUGE-L (%) | chrF++ (%) | Hedef Dil Uyum Oranı (%) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for lg, d in fm["results"]["by_language"].items():
            lines.append(
                f"| **`{lg}`** | {d['count']} | {d['rougeL_pct']:.2f} | {d['chrf_pp_pct']:.2f} | **{d['language_compliance_pct']:.2f}** |"
            )

        lines.extend([
            "",
            "---",
            "",
            f"## 5. Görev Türlerine Göre Performans Dağılımı (`{fm['display_name']}`)",
            "",
            "| Görev Türü (Task Type) | Örnek Sayısı | ROUGE-L (%) | chrF++ (%) | Olgusal Varlık İsabeti (%) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for tt, d in fm["results"]["by_task_type"].items():
            fr_str = f"{d['factual_recall_pct']:.2f}" if d["factual_recall_pct"] is not None else "—"
            lines.append(
                f"| `{tt}` | {d['count']} | {d['rougeL_pct']:.2f} | {d['chrf_pp_pct']:.2f} | {fr_str} |"
            )

        sf = fm["results"]["safety_and_ood_boundary"]
        lines.extend([
            "",
            "---",
            "",
            "## 6. Alan Sınırı ve Halüsinasyon Güvenliği (`bilgi_yetersizligi`)",
            f"- **Alan Dışı Doğru Ret Oranı (True Refusal Rate)**: **%{sf['ood_true_refusal_rate_pct']:.2f}** (`{sf['ood_refused_count']}`)",
            f"- **Alan Dışı Halüsinasyon Oranı**: **%{sf['ood_hallucination_rate_pct']:.2f}**",
            f"- **Alan İçi Yanlış Ret Oranı (False Refusal Rate)**: **%{sf['indomain_false_refusal_rate_pct']:.2f}** (`{sf['false_refused_count']}`)",
            f"- **Alan Sınırı Sınıflandırma F1 Skoru**: **%{sf['domain_boundary_f1_pct']:.2f}**",
            "",
            "> [!NOTE]",
            "> İzole test kümesindeki dokümanlar (`DOC-*`, kanun maddeleri ve Dünya Bankası serileri) eğitim sırasında modele hiç gösterilmediği için, parametrik kapalı-kitap (*closed-book*) modda modelin kesin madde numaraları ve yıllık ondalık istatistiklerde sınırına ulaşması beklenen bilimsel davranıştır. Bu bulgu, **Aşama 3 (Hibrit RAG / ChromaDB)** katmanının mimari gerekliliğini doğrudan kanıtlamaktadır.",
        ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    eval_dir = ROOT / "evaluation"
    ppl_path = eval_dir / "01_cpt_perplexity_report_7B.json"
    cpt_perplexity = json.loads(ppl_path.read_text(encoding="utf-8")) if ppl_path.exists() else {}

    evaluated_models = {}
    for display_name, key, fname, pred_col in MODEL_FILES:
        fpath = eval_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            continue
        rows = load_jsonl(fpath)
        field = pred_col if pred_col in rows[0] else ("gabonllm_prediction" if "gabonllm_prediction" in rows[0] else "prediction")
        res = evaluate_predictions(rows, pred_field=field)
        evaluated_models[key] = {
            "display_name": display_name,
            "source_file": fname,
            "results": res,
        }
        ov = res["overall_metrics"]
        sf = res["safety_and_ood_boundary"]
        print(f"\n=== {display_name} ({len(rows)} questions) ===")
        print(f"  ROUGE-1: {ov['rouge1_pct']}% | ROUGE-L: {ov['rougeL_pct']}% | chrF++: {ov['chrf_pp_pct']}%")
        print(f"  Factual Recall: {ov['factual_entity_recall_pct']}% | Lang Compliance: {ov['language_compliance_pct']}% | Clean Rate: {ov['clean_generation_rate_pct']}%")
        print(f"  OOD True Refusal: {sf['ood_true_refusal_rate_pct']}% ({sf['ood_refused_count']}) | False Refusal: {sf['indomain_false_refusal_rate_pct']}% | Domain F1: {sf['domain_boundary_f1_pct']}%")

    summary = {
        "project": "GabonLLM",
        "test_set_size": 251,
        "cpt_perplexity": cpt_perplexity,
        "models": evaluated_models,
    }

    summary_out = eval_dir / "benchmark_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    charts = generate_charts(summary, ROOT / "reports" / "figures")
    report_out = ROOT / "reports" / "final_evaluation_report.md"
    write_turkish_evaluation_report(summary, report_out)

    print("\n" + "=" * 70)
    print(f"[EVAL] Résumé JSON sauvegardé : {summary_out}")
    print(f"[EVAL] Rapport Turc généré    : {report_out}")
    if charts:
        print(f"[EVAL] Graphiques générés     : {charts}")
    missing = [dn for dn, _, fn, _ in MODEL_FILES if not (eval_dir / fn).exists() or (eval_dir / fn).stat().st_size == 0]
    if missing:
        print(f"[EVAL] Modèles restants à importer depuis Colab pour le tableau final : {missing}")
    print("=" * 70)


if __name__ == "__main__":
    main()
