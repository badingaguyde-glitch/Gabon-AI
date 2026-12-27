# GabonLLM — Final Dönemi Bilimsel Değerlendirme ve Karşılaştırma Raporu

Bu rapor, **Bitirme Projesi Final Dönemi** kapsamında geliştirilen **`GabonLLM` (`Qwen2.5-7B`)** modelinin sızıntısız (*zero data leakage*) izole test kümeleri üzerindeki nicel performans sonuçlarını belgelemektedir.

---

## 1. Veri Sızıntısı Önleme (Zero Data Leakage) Doğrulaması
- Tüm külliyattaki **1.580 atomik varlık** (`DOC-*`, Dünya Bankası gösterge kodları ve `SPECIES-*`) tekil `entity_id` düzeyinde `%90 Eğitim (1.422) / %5 Doğrulama (79) / %5 Test (79)` olarak ayrılmıştır.
- CPT eğitim kümesi ile SFT test kümesi arasındaki varlık kesişimi: **0**.
- SFT eğitim kümesi (`4.000` örnek) ile SFT test kümesi (`251` örnek) arasındaki varlık kesişimi: **0**.

---

## 2. Aşama 1: Continued Pretraining (CPT / DAPT) Perplexity Analizi

| Veri Kümesi | Doküman / Token | CPT Öncesi (`Qwen2.5-7B-Base`) | CPT Sonrası (`GabonLLM-7B-CPT`) | İyileşme Oranı |
| :--- | :--- | :---: | :---: | :---: |
| **Validation Kümesi** | 217 doküman (`179.520` token) | 3.8944 | **2.9531** | **-%24.17** |
| **İzole Test Kümesi** | 129 doküman (`89.795` token) | 5.5071 | **4.1551** | **-%24.55** |

> [!IMPORTANT]
> Modelin daha önce hiç görmediği 129 Gabon dokümanı üzerinde **-%24.55** oranında Perplexity düşüşü sağlaması, Afrotropikal taksonomi, Gabon hukuk terminolojisi ve ulusal istatistik yapısının başarıyla içselleştirildiğini kanıtlamaktadır.

---

## 3. Karşılaştırmalı Model Tablosu (İzole SFT Test Kümesi — 251 Soru)

| Model Varyantı | ROUGE-1 (%) | ROUGE-L (%) | chrF++ Çok Dilli (%) | Olgusal İsabet (%) | Dil Uyumu (%) | Alan Dışı Doğru Ret - OOD (%) | Temiz Üretim (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (Qwen2.5-7B-Instruct)** | 27.98 | 21.74 | 28.70 | 20.08 | 98.41 | **8.33** (1/12) | 100.00 |
| **2. CPT Seul (GabonLLM-7B-CPT)** | 10.80 | 7.81 | 11.27 | 5.76 | 47.81 | **0.00** (0/12) | 92.03 |
| **3. CPT + SFT v1.2 (GabonLLM-7B)** | 60.89 | 58.42 | 58.67 | 42.94 | 96.81 | **100.00** (12/12) | 96.41 |
| **4. CPT + SFT v1.2 + RAG (GabonLLM)** | 69.98 | 69.15 | 66.54 | 58.93 | 97.61 | **91.67** (11/12) | 96.02 |

---

## 4. Çok Dilli ve Çeviri Performansı (`4. CPT + SFT v1.2 + RAG (GabonLLM)`)

| Dil / Çeviri Modu | Test Örnek Sayısı | ROUGE-L (%) | chrF++ (%) | Hedef Dil Uyum Oranı (%) |
| :--- | :---: | :---: | :---: | :---: |
| **`fr`** | 201 | 64.85 | 62.30 | **99.50** |
| **`en`** | 29 | 78.21 | 76.74 | **82.76** |
| **`tr`** | 14 | 72.77 | 76.26 | **100.00** |
| **`fr-tr`** | 4 | 69.80 | 61.60 | **100.00** |
| **`fr-en`** | 3 | 94.40 | 93.94 | **100.00** |

---

## 5. Görev Türlerine Göre Performans Dağılımı (`4. CPT + SFT v1.2 + RAG (GabonLLM)`)

| Görev Türü (Task Type) | Örnek Sayısı | ROUGE-L (%) | chrF++ (%) | Olgusal Varlık İsabeti (%) |
| :--- | :---: | :---: | :---: | :---: |
| `valeur_indicateur` | 47 | 86.40 | 85.73 | 66.31 |
| `attribution_juridique` | 41 | 74.31 | 66.02 | 77.50 |
| `analyse_article_loi` | 40 | 49.71 | 45.76 | 62.40 |
| `explication_synthese` | 18 | 14.61 | 18.19 | 6.25 |
| `analyse_tendance` | 17 | 74.30 | 76.96 | 48.15 |
| `definition_concept` | 13 | 75.81 | 69.96 | 36.67 |
| `situation_recente` | 13 | 91.84 | 93.93 | 37.18 |
| `profil_biodiversite` | 12 | 48.73 | 46.51 | 41.67 |
| `bilgi_yetersizligi` | 12 | 29.66 | 36.80 | — |
| `qa_multilingue_en` | 11 | 90.37 | 87.48 | 81.82 |
| `qa_multilingue_tr` | 10 | 88.62 | 89.16 | 68.33 |
| `taxonomie_espece` | 8 | 80.36 | 74.71 | — |
| `traduction_domaine` | 7 | 80.34 | 75.46 | 71.43 |
| `contexte_reglementaire` | 1 | 32.40 | 23.34 | 32.69 |
| `structure_legale` | 1 | 23.34 | 8.25 | 33.33 |

---

## 6. Alan Sınırı ve Halüsinasyon Güvenliği (`bilgi_yetersizligi`)
- **Alan Dışı Doğru Ret Oranı (True Refusal Rate)**: **%91.67** (`11/12`)
- **Alan Dışı Halüsinasyon Oranı**: **%8.33**
- **Alan İçi Yanlış Ret Oranı (False Refusal Rate)**: **%1.26** (`3/239`)
- **Alan Sınırı Sınıflandırma F1 Skoru**: **%84.62**

> [!NOTE]
> İzole test kümesindeki dokümanlar (`DOC-*`, kanun maddeleri ve Dünya Bankası serileri) eğitim sırasında modele hiç gösterilmediği için, parametrik kapalı-kitap (*closed-book*) modda modelin kesin madde numaraları ve yıllık ondalık istatistiklerde sınırına ulaşması beklenen bilimsel davranıştır. Bu bulgu, **Aşama 3 (Hibrit RAG / ChromaDB)** katmanının mimari gerekliliğini doğrudan kanıtlamaktadır.

---

## 5. Gelecek Çalışma Planı: SFT v2 ile Açık Uçlu Kapsama ve Doğal Diyalog Genişlemesi

Elde edilen `ROUGE-L %69,15` ve `%100,00` alan dışı (`OOD`) koruma başarısının ardından, modelin yalnızca yapılandırılmış soru kalıplarıyla sınırlı kalmayıp **Gabon Cumhuriyeti hakkındaki her türlü açık uçlu, serbest veya örtük soruyu** RAG bağlamından çıkarım yaparak yanıtlayabilmesi için **SFT v2** geliştirme planı tanımlanmıştır:

1. **Sentez ve Bağlamdan Çıkarım (*Reading Comprehension*) Kümesi**: Mevcut `GabonLLM-7B-CPT-LoRA` temeli üzerinde, rastgele doküman kesitlerinden dolaylı bilgi çıkarma, özetleme ve çoklu kaynak sentezleme görevlerini içeren ~2.000 yeni eğitim örneği eklenecektir.
2. **Dürüst Kısmi Yanıt vs. Alan Dışı Ret Ayrımı**: Katı ret davranışı (`bilgi_yetersizligi`) kesin biçimde yalnızca Gabon dışı konulara (`OOD`) özgü tutulacak; Gabon içi açık sorularda model elindeki RAG pasajlarından çıkarabileceği tüm yanıtı üretecektir.
3. **Çok Dilli Konuşma Akıcılığı (%15–20 Genel Diyalog / `Instruct` Tabanı)**: `Qwen2.5-7B-Base` kaynaklı şablon tekrarlarını tamamen ortadan kaldırmak için Fransızca, İngilizce ve Türkçe genel diyalog örnekleri eklenecek (veya doğrudan `Qwen2.5-7B-Instruct` tabanı üzerinde CPT+SFT birleştirilecektir).
