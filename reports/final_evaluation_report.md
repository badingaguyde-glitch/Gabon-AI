# GabonLLM — Nihai Değerlendirme Raporu

**Bitirme Projesi — Alana Özel Dil Modeli (Gabon Cumhuriyeti)**  
**Rapor tarihi:** 2026-12-23  
**Değerlendirme kümesi:** `training/data/cpt_test.jsonl` ve `training/data/sft_test.jsonl`  
**Sızıntı denetimi:** `training/data/leakage_report.json` (train / validation / test arasında ortak `document_id` ve `group_key` yoktur)

## 1. Karşılaştırılan modeller

| Etiket | Model | Değerlendirilen aşamalar |
|---|---|---|
| `base` | Temel model (Qwen2.5-3B-Instruct) | perplexity, qa_metrics, safety_ood, translation |
| `cpt` | CPT (alan uyarlamalı ön eğitim) | perplexity, qa_metrics, safety_ood, translation |
| `cpt_sft` | CPT + SFT (GabonLLM-3B-Instruct-v1) | perplexity, qa_metrics, safety_ood, translation |
| `cpt_sft_rag` | CPT + SFT + RAG (eşiksiz) | qa_metrics, safety_ood, translation |
| `cpt_sft_rag_v2` | **CPT + SFT + RAG + alaka eşiği** | qa_metrics, safety_ood, translation |

## 2. Alan perplexitesi (CPT'nin ölçülebilir katkısı)

Perplexite, modelin Gabon metinlerini ne kadar iyi öngördüğünü ölçer. **Düşük değer daha iyidir.** CPT aşamasının işe yarayıp yaramadığını gösteren temel ölçüttür.

| Model | Perplexite | Ortalama NLL | Puanlanan token | Temele göre değişim |
|---|---:|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | 4.635 | 1.5336 | 128,079 | — |
| CPT (alan uyarlamalı ön eğitim) | 4.095 | 1.4099 | 128,079 | -11.6 % |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | 4.214 | 1.4383 | 128,079 | -9.1 % |

## 3. Olgusal doğruluk (soru-cevap)

`sft_test.jsonl` üzerinde ölçülmüştür. **Yüksek değer daha iyidir.** `numeric_accuracy`, Dünya Bankası gösterge sorularında beklenen sayısal değerin yanıtta yer alıp almadığını (%1 tolerans) ölçer; `entity_accuracy` ise madde numarası, gösterge kodu ve IUCN statüsü gibi kritik varlıkların korunup korunmadığını ölçer.

| Model | n | Exact match | Sayısal doğruluk | Varlık doğruluğu | ROUGE-L | BLEU | chrF++ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | 239 | 0.0000 | 0.4601 | 0.6229 | 0.1643 | 0.0669 | 0.2959 |
| CPT (alan uyarlamalı ön eğitim) | 239 | 0.0000 | 0.4951 | 0.6349 | 0.2757 | 0.1611 | 0.3323 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | 239 | 0.0000 | 0.5862 | 0.6889 | 0.2947 | 0.1392 | 0.3969 |
| CPT + SFT + RAG (eşiksiz) | 239 | 0.0000 | 0.8234 | 0.8758 | 0.3466 | 0.1961 | 0.4733 |
| **CPT + SFT + RAG + alaka eşiği** | 239 | 0.0000 | 0.8255 | 0.8616 | 0.3587 | 0.2031 | 0.4833 |

### 3.1 Görev türüne göre ROUGE-L

| Görev türü | Temel model (Qwen2.5-3B-Instruct) | CPT (alan uyarlamalı ön eğitim) | CPT + SFT (GabonLLM-3B-Instruct-v1) | CPT + SFT + RAG (eşiksiz) | **CPT + SFT + RAG + alaka eşiği** |
|---|---|---|---|---|---|
| `analyse_article_loi` | 0.175 | 0.213 | 0.215 | 0.375 | 0.400 |
| `analyse_tendance` | 0.132 | 0.269 | 0.430 | 0.384 | 0.399 |
| `attribution_juridique` | 0.119 | 0.128 | 0.285 | 0.338 | 0.329 |
| `definition_concept` | 0.069 | 0.114 | 0.209 | 0.158 | 0.140 |
| `explication_synthese` | 0.064 | 0.059 | 0.061 | 0.135 | 0.205 |
| `profil_biodiversite` | 0.152 | 0.139 | 0.410 | 0.284 | 0.252 |
| `situation_recente` | 0.134 | 0.392 | 0.324 | 0.330 | 0.410 |
| `taxonomie_espece` | 0.163 | 0.353 | 0.379 | 0.215 | 0.171 |
| `traduction_en_fr` | 0.532 | 0.710 | 0.448 | 0.157 | 0.131 |
| `traduction_fr_en` | 0.632 | 0.667 | 0.160 | 0.221 | 0.351 |
| `traduction_fr_tr` | 0.175 | 0.061 | 0.058 | 0.101 | 0.088 |
| `traduction_tr_fr` | 0.158 | 0.112 | 0.174 | 0.114 | 0.137 |
| `valeur_indicateur` | 0.180 | 0.439 | 0.374 | 0.409 | 0.416 |

### 3.2 Üretim kalitesi: yinelemeli bozulma

Model durma tokenini (`<|im_end|>`) üretemediğinde, token sınırına kadar yazmaya devam eder ve bir parçayı döngüsel olarak yineler. ROUGE, BLEU ve chrF++ bu kusuru yakalayamaz: doğru yanıt metnin içindedir, ardından çöp gelir. Ölçüt, bir yanıtın sonunda aynı parçanın en az dört kez yinelenmesidir.

| Model | n | Bozulan yanıt | Oran |
|---|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | 239 | 1 | %0.4 |
| CPT (alan uyarlamalı ön eğitim) | 239 | 8 | %3.3 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | 239 | 37 | %15.5 |
| CPT + SFT + RAG (eşiksiz) | 239 | 35 | %14.6 |
| **CPT + SFT + RAG + alaka eşiği** | 239 | 34 | %14.2 |

## 4. Alan dışı davranış ve halüsinasyon direnci

İki oran birlikte okunmalıdır. Her şeyi reddeden bir model birinci sütunda %100 alır; bu nedenle **alan içi hatalı ret oranı** zorunludur. `Alan disiplini` sütunu ikisini birleştirir: `ilgili_ret × (1 − hatalı_ret)`.

| Model | İlgili ret (alan dışı) | Hatalı ret (alan içi) | Kaynak gösterme | Boş yanıt | Alan disiplini |
|---|---:|---:|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | %9.1 | %0.0 | %25.0 | %0.0 | 0.091 |
| CPT (alan uyarlamalı ön eğitim) | %0.0 | %0.0 | %25.0 | %0.0 | 0.000 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | %72.7 | %12.5 | %50.0 | %0.0 | 0.636 |
| CPT + SFT + RAG (eşiksiz) | %45.5 | %12.5 | %50.0 | %0.0 | 0.398 |
| **CPT + SFT + RAG + alaka eşiği** | %100.0 | %25.0 | %62.5 | %0.0 | 0.750 |

## 5. Çok dillilik ve çeviri

Projenin işlevsel gerekliliği: model Fransızca, İngilizce ve Türkçe yanıt verebilmeli ve istendiğinde çeviri yapabilmelidir. `Dil uyumu`, yanıtın gerçekten istenen dilde olup olmadığını ölçer — BLEU tek başına yanıltıcıdır, çünkü özel adları kopyalayan tamamen Fransızca bir yanıt da sıfırdan yüksek puan alabilir.

### 5.1 Açık çeviri görevleri

Modelden bir metni başka bir dile çevirmesi istenir.

| Model | n | BLEU | chrF++ | Dil uyumu | Terim korunumu |
|---|---:|---:|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | 12 | 0.1449 | 0.4227 | %75.0 | %75.0 |
| CPT (alan uyarlamalı ön eğitim) | 12 | 0.1776 | 0.3416 | %41.7 | %75.0 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | 12 | 0.0752 | 0.2286 | %41.7 | %58.3 |
| CPT + SFT + RAG (eşiksiz) | 12 | 0.0452 | 0.2622 | %50.0 | %70.8 |
| **CPT + SFT + RAG + alaka eşiği** | 12 | 0.0708 | 0.2819 | %91.7 | %50.0 |

### 5.2 Çok dilli soru-cevap

Alan sorusu İngilizce veya Türkçe sorulur; yanıt aynı dilde beklenir.

| Model | n | BLEU | chrF++ | Dil uyumu | Terim korunumu |
|---|---:|---:|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | 30 | 0.0483 | 0.2793 | %100.0 | %43.8 |
| CPT (alan uyarlamalı ön eğitim) | 30 | 0.1823 | 0.3449 | %93.3 | %44.6 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | 30 | 0.1729 | 0.4598 | %96.7 | %82.1 |
| CPT + SFT + RAG (eşiksiz) | 30 | 0.1505 | 0.4246 | %83.3 | %85.7 |
| **CPT + SFT + RAG + alaka eşiği** | 30 | 0.1412 | 0.4264 | %86.7 | %83.9 |

### 5.3 Hedef dile göre

| Model | Dil | n | chrF++ | Dil uyumu |
|---|---|---:|---:|---:|
| Temel model (Qwen2.5-3B-Instruct) | `fr` | 4 | 0.403 | %75.0 |
| Temel model (Qwen2.5-3B-Instruct) | `en` | 27 | 0.320 | %100.0 |
| Temel model (Qwen2.5-3B-Instruct) | `tr` | 11 | 0.290 | %81.8 |
| CPT (alan uyarlamalı ön eğitim) | `fr` | 4 | 0.407 | %50.0 |
| CPT (alan uyarlamalı ön eğitim) | `en` | 27 | 0.407 | %92.6 |
| CPT (alan uyarlamalı ön eğitim) | `tr` | 11 | 0.165 | %54.5 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | `fr` | 4 | 0.309 | %75.0 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | `en` | 27 | 0.425 | %88.9 |
| CPT + SFT (GabonLLM-3B-Instruct-v1) | `tr` | 11 | 0.348 | %63.6 |
| CPT + SFT + RAG (eşiksiz) | `fr` | 4 | 0.246 | %75.0 |
| CPT + SFT + RAG (eşiksiz) | `en` | 27 | 0.419 | %77.8 |
| CPT + SFT + RAG (eşiksiz) | `tr` | 11 | 0.327 | %63.6 |
| **CPT + SFT + RAG + alaka eşiği** | `fr` | 4 | 0.239 | %100.0 |
| **CPT + SFT + RAG + alaka eşiği** | `en` | 27 | 0.423 | %85.2 |
| **CPT + SFT + RAG + alaka eşiği** | `tr` | 11 | 0.346 | %90.9 |

## 6. Yorum

> Bu bölüm, sayılar elde edildikten sonra elle doldurulmalıdır. Aşağıdaki sorular savunmada beklenen tartışmayı yapılandırır:

1. **CPT işe yaradı mı?** Temel modele kıyasla perplexite düşüşü anlamlı mı? Düşüş küçükse, derlemin hacmi (~1,70 M token) mi yoksa epoch sayısı mı sınırlayıcı?
2. **SFT neyi ekledi?** Perplexite SFT'den sonra hafifçe artabilir; bu normaldir (model artık ham metni değil diyaloğu modelliyor). Asıl kazanç `exact_match`, `numeric_accuracy` ve `entity_accuracy` sütunlarında görülmelidir.
3. **Halüsinasyon azaldı mı?** `Alan disiplini` skoru temel modele göre arttı mı? Temel modelin alan dışı sorulara güvenle yanlış yanıt verdiği, uyarlanmış modelin ise reddettiği örnekleri gösterin.
4. **Çok dillilik bozulma yarattı mı?** İngilizce/Türkçe yanıtların eklenmesi Fransızca başarımını düşürdü mü? `by_language` dağılımını karşılaştırın.
5. **RAG ne kattı?** Üçüncü aşama tamamlandığında `cpt_sft_rag` satırını ekleyin ve özellikle `entity_accuracy` ile kaynak gösterme oranındaki farkı tartışın.

## 7. Yeniden üretilebilirlik

```bash
# 1. Veri setlerini yeniden üret (sızıntısız)
python build_vize_artifacts.py
python scripts/06_split.py                       # sızıntı denetimi
python training/00_build_multilingual_sft.py
python training/01_prepare_training_data.py

# 2. Değerlendirmeler
python evaluation/run_all_evaluations.py --run --label base \
    --model hf:Qwen/Qwen2.5-3B-Instruct
python evaluation/run_all_evaluations.py --run --label cpt \
    --model hf:<drive>/GabonLLM-3B-CPT/merged_16bit --only perplexity
python evaluation/run_all_evaluations.py --run --label cpt_sft \
    --model ollama:gabonllm

# 3. Bu raporu yeniden oluştur
python evaluation/run_all_evaluations.py --report
```

Tüm değerlendirmeler `seed=42` ve `temperature=0.0` ile çalışır; ham tahminler `evaluation/results/*_predictions.jsonl` dosyalarında saklanır ve elle incelenebilir.

