# Bitirme Projesi (Vize Teslimi) — Alana Özel LLM İçin Veri Seti Hazırlama
## Gabon Ulusal Bilgi Tabanı, Biyoçeşitlilik ve Çevre Hukuku Dil Modeli (Domain Corpus & Instruction Dataset v1.0)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: CC-BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Dataset Status: Vize Ready](https://img.shields.io/badge/Dataset_Status-Vize_v1.0_Ready-green.svg)](data/final/)
[![Code Style: Black / Flake8](https://img.shields.io/badge/code%20style-pep8-orange.svg)](https://www.python.org/dev/peps/pep-0008/)

> ## 🏁 Final teslim — 23.12.2026
>
> **Bu README vize dönemini anlatır. Proje o aşamayı geçti: model eğitildi,
> değerlendirildi ve yayımlandı.** Aşağıdaki metin veri seti hazırlığını
> belgelemek için olduğu gibi bırakılmıştır.
>
> | Ne | Nerede |
> | :--- | :--- |
> | **Model (GGUF Q4_K_M, 1,8 GB)** | <https://huggingface.co/dajospin/GabonLLM-3B-Instruct-v1> |
> | Jüri değerlendirme raporu | [`reports/final_evaluation_report.md`](reports/final_evaluation_report.md) |
> | Sunum planı | [`reports/final_sunum_plani.md`](reports/final_sunum_plani.md) |
> | Deney günlüğü (9 olay) | [`experiments.md`](experiments.md) |
> | Durum fişi | [`REPRISE.md`](REPRISE.md) |
> | Kurulum ve lisans | [`models/README.md`](models/README.md) |
>
> Ölçülen sonuç — beş yapılandırma, **aynı test kümesi ve aynı puanlama kodu**
> ([`evaluation/suites.py`](evaluation/suites.py)):
>
> | | Temel | CPT | +SFT | +RAG | **+RAG + eşik** |
> | :--- | ---: | ---: | ---: | ---: | ---: |
> | Alan perplexitesi | 4.635 | **4.095** | 4.214 | — | — |
> | Sayısal doğruluk | 0.460 | 0.495 | 0.586 | 0.823 | **0.826** |
> | Alan disiplini | 0.091 | 0.000 | 0.636 | 0.398 | **0.750** |
>
> Dayanaklandırma: üretilen 432 sayıdan **310'u (%71,8)** alıntılanan pasajlarda
> gerçekten mevcut. Ölçülen kusurlar — SFT'de aşırı öğrenme, %15,5 yinelemeli
> bozulma — gizlenmemiş, raporlanmıştır.

---

Bu depo, Bilgisayar Mühendisliği Bölümü **Bitirme Projesi Vize Dönemi** kapsamında gerçekleştirilen tüm mühendislik çalışmalarını ve veri setlerini içermektedir.

**Vize Rehberi** (*Alana Özel Bir Dil Modeli İçin Veri Seti Hazırlama*) ilkelerine tam uyumlu olarak, bu aşamada bir model eğitimi yapılmamış; bunun yerine alana özel bir dil modelinin eğitiminde doğrudan kullanılabilecek, kaynağı doğrulanmış, temizlenmiş, tekrarsız ve belgelenmiş iki temel veri seti hazırlanmıştır:
1. **Domain Corpus v1.0** : Modelin alana uyarlanmasında ve continued pretraining (**CPT / DAPT — Domain-Adaptive Pretraining**) aşamasında kullanılacak temiz metin koleksiyonu.
2. **Instruction Dataset v1.0** : Modelin talimat takip etme ve soru-cevap davranışı kazanması için supervised fine-tuning (**SFT**) aşamasında kullanılacak tamamlanmış talimat-cevap veri seti.

---

## 📌 1. Problemin ve Alanın Tanımı

### Problem
Genel amaçlı büyük dil modelleri (ChatGPT, Llama, Qwen vb.), Afrotropikal ekosistemler, ekvatoral yağmur ormanlarının biyoçeşitliliği, endemik türlerin koruma statüleri ve Gabon Cumhuriyeti'nin ulusal çevre ve ormancılık mevzuatı söz konusu olduğunda yetersiz kalmakta ve ciddi bilgi uydurma (hallucination) sorunları yaşamaktadır.

### Hedef
Gabon Cumhuriyeti'nin biyoçeşitliliği, koruma hukuku ve temel sosyo-ekonomik göstergeleri konusunda doğru, güncel ve kaynakları doğrulanabilir yanıtlar üretebilen alana özel bir dil modeli geliştirmek için yüksek kaliteli bir veri altyapısı kurmak.

### Kapsam İçi
- **Biyoçeşitlilik ve Korunan Türler**: Gabon'un simge türleri (*Gorilla gorilla*, *Loxodonta cyclotis*, *Pan troglodytes*, mandriller, deniz memelileri, sürüngenler), orman kanopisi, biyoakustik izleme verileri ve IUCN kırmızı liste statüleri.
- **Çevre Hukuku ve Mevzuat**: Gabon Orman Kanunu, Çevre Kanunu, Balıkçılık Kanunu, Ulusal Parklar Ajansı (ANPN) kuruluş kararnameleri, Anayasa ve onaylanmış uluslararası çevre sözleşmeleri.
- **Ulusal Göstergeler ve Demografi**: Dünya Bankası Gabon tarihsel serileri (1960–2024), Demografi ve Sağlık Araştırması (EDSG-III 2019–2021) ve halk sağlığı istatistikleri.
- **Tarih ve Egemenlik**: Gabon'un siyasi kronolojisi, tarihsel antlaşmalar ve cumhuriyet kurumları.

### Kapsam Dışı
- Kongo Havzası ile ilgisi olmayan yabancı ülkelerin iç siyaseti.
- Genel amaçlı yazılım geliştirme, genel algoritmalar ve kodlama soruları.
- Onaylanmamış bireysel tıbbi tavsiyeler veya klinik reçeteler.

### Hedef Kullanıcı Profili
Ekoloji araştırmacıları, millî park görevlileri (ANPN personeli), çevre hukuku uzmanları, öğrenciler ve Gabon'un doğal/hukuki mirası hakkında güvenilir, kaynaklı ve teknik jargona boğulmamış yanıtlar arayan araştırmacılar.

---

## 📂 2. Proje Klasör Yapısı

Depo yapısı, *Vize Rehberi* 5. Bölümünde belirtilen standart hiyerarşik düzene göre yapılandırılmıştır:

```text
Bitirme-Projesi/
├── data/
│   ├── raw/                      # Orijinal ham veri dosyaları (PDF, CSV, TXT, HTML)
│   ├── extracted/                # Dokümanlardan çıkarılmış ham metinler
│   ├── cleaned/                  # Temizlenmiş ve normalleştirilmiş metinler
│   ├── final/                    # Eğitime hazır nihai veri setleri
│   │   ├── train.jsonl           # Domain Corpus v1.0 %90 eğitim kümesi (1.919 segment / 1.265 doküman)
│   │   ├── validation.jsonl      # Domain Corpus v1.0 %5 doğrulama kümesi (107 segment / 34 doküman)
│   │   ├── test.jsonl            # Domain Corpus v1.0 %5 test kümesi (107 segment / 53 doküman)
│   │   ├── instruction_v1.0.jsonl# Instruction Dataset v1.0 — Fransızca (4.348 örnek)
│   │   ├── instruction_multilingual_v1.1.jsonl # EN/TR çok dilli genişletme (584 örnek)
│   │   └── instruction_v1.1.jsonl# Birleştirilmiş nihai set (4.932 örnek)
│   └── sources.csv               # 8 kurumsal kaynağın detaylı envanteri
├── scripts/                      # Adım adım çalıştırılabilir modüler pipeline kodları
│   ├── 01_download.py            # Kaynak doğrulama ve SHA-256 kayıt kontrolü
│   ├── 02_extract.py             # Çok formatlı metin çıkarma (PyMuPDF)
│   ├── 03_clean.py               # Unicode NFKC, üst/alt bilgi ve gürültü temizleme
│   ├── 04_filter.py              # Kalite, uzunluk ve bozuk karakter filtreleme
│   ├── 05_deduplicate.py         # SHA-256 ve MinHash/Jaccard (0.85) ile tekrar ayıklama
│   ├── 06_split.py               # Doküman düzeyinde train/val/test ayrımı (leakage önleme)
│   ├── 07_token_count.py         # Token sayımı ve istatistikleri (Qwen 2.5 tokenizer profili)
│   └── 08_statistics.py          # Konsolide veri seti raporlarının üretimi
├── notebooks/
│   └── exploration_and_metrics.ipynb # Veri analizi ve metrik inceleme notebook'u
├── reports/                      # Kalite kontrol ve teknik raporlar
│   ├── cleaning_rules.md         # Temizleme kuralları ve öncesi/sonrası örnekleri
│   ├── quality_report.md         # Manuel örnek incelemesi ve çıkarma nedenleri
│   ├── statistics_report.md      # Aşamalar boyunca veri erimesi ve token dağılımı
│   └── permissions/              # Telif, etik ve açık veri kullanım izinleri
│       └── README.md
├── metadata/                     # Bütünlük, varlık ve denetim kayıtları
│   ├── source_registry.json      # Tüm kaynakların SHA-256 kayıt kütüğü
│   ├── entity_registry.json      # Kararlı tür kimlikleri kayıt kütüğü
│   ├── change_log.jsonl          # Artımlı değişikliklerin denetim günlüğü
│   ├── conflicts.json            # Çözümlenen bilimsel veri uyuşmazlıkları
│   ├── split_manifest.json       # Ayrım ve sızıntı denetimi kanıtı
│   ├── instruction_stats.json    # Instruction Dataset dağılımları
│   └── multilingual_stats.json   # Çok dilli genişletme dağılımları
│
│   ───── FİNAL DÖNEMİ ─────
├── training/                     # Model eğitimi (CPT + SFT)
│   ├── 00_build_multilingual_sft.py  # EN/TR çok dilli örnek üretimi
│   ├── 01_prepare_training_data.py   # Sızıntısız train/val/test ayrımı
│   ├── 02_cpt_qwen25_colab.ipynb     # Continued Pretraining defteri
│   ├── 03_sft_qwen25_colab.ipynb     # Supervised Fine-Tuning defteri
│   ├── requirements-training.txt     # GPU ortamı bağımlılıkları
│   └── data/                         # Eğitime hazır dosyalar + leakage_report.json
├── evaluation/                   # Bilimsel karşılaştırmalı değerlendirme
│   ├── inference.py              # Tek tip çıkarım bağlayıcısı (hf/ollama/openai)
│   ├── metrics.py                # ROUGE-L, BLEU, chrF++, sayısal/varlık doğruluğu
│   ├── eval_perplexity.py        # CPT öncesi/sonrası alan perplexitesi
│   ├── eval_qa_metrics.py        # Olgusal doğruluk (soru-cevap)
│   ├── eval_safety_and_ood.py    # Alan dışı ret vs halüsinasyon
│   ├── eval_translation.py       # Çeviri kalitesi ve dil uyumu
│   └── run_all_evaluations.py    # Orkestrasyon + Türkçe jüri raporu
├── rag/                          # Erişim artırılmış üretim
│   ├── build_index.py            # ChromaDB + BM25 indeksleme
│   ├── retriever.py              # Hibrit arama (RRF füzyonu) + kaynak gösterimi
│   └── index/                    # Üretilen indeksler
├── app/                          # Servis katmanı
│   ├── api/main.py               # FastAPI REST servisi
│   └── ui/index.html             # Web arayüzü (RAG anahtarı + dil seçimi)
├── kaggle_run/                   # Eğitimi komut satırından yönetme
│   ├── run.py                    # Dataset + kernel gönderimi, izleme, indirme
│   └── scripts/                  # Kaggle'da çalışan betikler (CPT / SFT / eval)
├── models/Modelfile              # Ollama tanımı (GGUF Q4_K_M)
├── Dockerfile                    # API + RAG imajı
├── docker-compose.yml            # ollama + api + indexer yığını
│
├── config.yaml                   # Parametre, eşik ve yolların merkezi yapılandırması
├── requirements.txt              # Veri boru hattı bağımlılıkları (hafif)
├── experiments.md                # Teknik kararların tarihli deney günlüğü
├── DATASET_CARD.md               # Domain Corpus v1.0 resmi veri kartı
├── INSTRUCTION_CARD.md           # Instruction Dataset resmi veri kartı
└── README.md                     # Bu özet doküman
```

---

## 📊 3. Veri Seti Özeti (Vize Raporu Sayısal Tablosu)

*Vize Rehberi* 12. Bölümünde istenen biçimde veri setimizin nicel özeti:

| Özellik | Değer |
| :--- | :--- |
| **Veri kaynağı sayısı** | 8 kurumsal sağlayıcı (105 birincil kaynak dosya) |
| **Ham doküman / bölüm sayısı** | 2.318 doküman |
| **Extraction başarılı** | 2.243 doküman (%96,8) |
| **Extraction başarısız (OCR akışına ayrılan)** | 75 doküman (%3,2) |
| **Filtering ve temizleme sonrası** | 2.219 doküman |
| **Exact duplicate (SHA-256)** | 38 doküman |
| **Near duplicate (Jaccard $\ge 0.85$)** | 47 doküman |
| **Final segment sayısı (Domain Corpus v1.0)** | **2.133 segment** |
| **Özgün doküman sayısı (`document_id`)** | **1.352 doküman** |
| **Toplam kelime sayısı** | **1.009.778 kelime** |
| **Toplam karakter sayısı** | **6.449.341 karakter** |
| **Toplam token sayısı (Qwen 2.5 Tokenizer, tahmini)** | **1.695.929 token** |
| **Fransızca içerik oranı (token ağırlıklı)** | **%75,2** |
| **İngilizce içerik oranı (Dünya Bankası gösterge tanımları)** | **%23,5** |
| **Karma (FR+EN) içerik oranı** | **%1,3** |
| **Manuel kontrol örneği (Corpus)** | 200 doküman |
| **Manuel kalite başarısı (Corpus)** | **%97,5** |
| **Instruction örneği (Instruction Dataset v1.0)** | **4.348 örnek** |
| **Manuel kontrol örneği (Instruction)** | 150 örnek |
| **Manuel kalite başarısı (Instruction)** | **%98,0** |

---

## 🎯 4. Instruction Dataset v1.0 — Görev Türleri ve Dağılımı

*Vize Rehberi* 11. Bölümü uyarınca, instruction seti yalnızca basit bilgi sorularından oluşmamakta; problem alanımıza uygun dengeli bir taksonomi içermektedir:

```text
├── valeur_indicateur        : 1.793 (%41,2)  -> Kesin istatistiksel metrik, yıl ve birim sorguları
├── attribution_juridique    :   847 (%19,5)  -> İlgili kanun maddesi, kararname ve yetkili makam tespiti
├── analyse_article_loi      :   563 (%12,9)  -> Kanun maddesinin kapsamı ve hukuki analizi
├── analyse_tendance         :   338 ( %7,8)  -> Zaman içindeki değişim ve çok yıllı eğilim analizleri
├── situation_recente        :   238 ( %5,5)  -> Ulusal göstergelerin güncel durumu
├── definition_concept       :   221 ( %5,1)  -> Ekolojik ve hukuki kavramların tanımlanması
├── explication_synthese     :   171 ( %3,9)  -> Teknik rapor ve kanun metinlerinin özetlenmesi
├── bilgi_yetersizligi       :   104 ( %2,4)  -> Alan dışı konularda sınırını bildirme ve kibar ret (Zorunlu)
└── profil_biodiversite      :    73 ( %1,7)  -> Taksonomi, yaşam alanı, tehditler ve koruma profili
```

> [!IMPORTANT]
> **Bilgi Yetersizliği ve Alan Sınırını Bildirme Davranışı (`bilgi_yetersizligi`)**:
> Rehberde özellikle vurgulanan bu davranış için sete 104 adet örnek eklenmiştir. Model, alan dışı konularda (örneğin yabancı borsa, insan tıbbı reçetesi vb.) bilgi uydurmak yerine: *"Bu soruya cevap veremem. Ben Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre mevzuatı ve ulusal verileri üzerine uzmanlaştım..."* şeklinde sınırlarını bildirmektedir.

---

## 🛡️ 5. Veri Ayrımı ve Veri Sızıntısını (Data Leakage) Önleme

Veri kümeleri oluşturulurken rehberdeki en kritik kurala riayet edilmiştir:
- Ayrım işlemi **kesinlikle doküman düzeyinde** yapılmıştır (`RANDOM_SEED = 42`).
- Dokümanlar eğitim (%90), doğrulama (%5) ve test (%5) kümelerine bölünmeden önce parçalara (chunk) ayrılmamıştır.
- Test kümesindeki bir dokümandan türetilmiş herhangi bir instruction sorusu, eğitim kümesine kesinlikle dahil edilmemiştir. Böylece final değerlendirmesinde ölçüm sonuçlarının geçerliliği güvence altına alınmıştır.

---

## 🚀 6. Hızlı Başlangıç ve Yeniden Üretilebilirlik (Reproducibility)

Tüm veri hazırlama zincirini sıfırdan çalıştırmak için:

### 1. Kütüphaneleri kurun
```bash
git clone https://github.com/kullanici-adi/Bitirme-Projesi.git
cd Bitirme-Projesi
pip install -r requirements.txt
```

### 2. Modüler betikleri sırasıyla çalıştırın
```bash
# Kaynak bütünlüğü ve SHA-256 kontrolü
python scripts/01_download.py

# PDF ve CSV belgelerinden metin çıkarma
python scripts/02_extract.py

# Unicode NFKC ve gürültü temizliği
python scripts/03_clean.py

# Kalite ve eşik filtrelemesi
python scripts/04_filter.py

# Çift aşamalı tekrar ayıklama (SHA-256 + MinHash Jaccard 0.85)
python scripts/05_deduplicate.py

# Doküman düzeyinde train/validation/test ayrımı
python scripts/06_split.py

# Token dağılımı ve istatistik hesaplama
python scripts/07_token_count.py

# Konsolide istatistik ve özet tabloları
python scripts/08_statistics.py
```

### 3. Varlık çözümleme ve artımlı bilgi tabanı motoru
```bash
python pipeline.py --input-dir data --output-dir .
```

---

## 🔮 7. Final Dönemi — Mimari ve Durum

Final dönemine ait tüm kod iskeleti hazırdır. Model eğitimi GPU gerektirdiği için
Google Colab üzerinde çalıştırılır; geri kalan her şey yerel olarak çalışır ve test
edilmiştir.

| Aşama | Klasör | Durum |
| :--- | :--- | :--- |
| Veri hazırlama, sızıntı denetimi, çok dilli genişletme | `training/` | ✅ Tamamlandı, çalıştırıldı |
| CPT (Continued Pretraining) — Colab defteri | `training/02_cpt_qwen25_colab.ipynb` | ✅ Hazır (yöntem belgesi) |
| SFT (Supervised Fine-Tuning) — Colab defteri | `training/03_sft_qwen25_colab.ipynb` | ✅ Hazır (yöntem belgesi) |
| Kaggle ile otomatik eğitim ve değerlendirme | `kaggle_run/` | ✅ Çalışır — eğitim yürütülüyor |
| Bilimsel değerlendirme (4 metrik ailesi) | `evaluation/` | ✅ Kod hazır ve testli, sonuç bekliyor |
| RAG — hibrit arama + ChromaDB | `rag/` | ✅ BM25 indeksi kurulu, vektör indeksi hazır |
| REST API + web arayüzü | `app/` | ✅ Çalışır durumda |
| Docker ile dağıtım | `Dockerfile`, `docker-compose.yml` | ✅ Hazır |

### Çalıştırma sırası

```bash
# 1. Veri setlerini üret ve sızıntıyı denetle
python build_vize_artifacts.py
python scripts/06_split.py
python training/00_build_multilingual_sft.py
python training/01_prepare_training_data.py

# 2. Modeli eğit ve değerlendir (Kaggle, GPU — tamamı komut satırından)
python kaggle_run/run.py check --username <kaggle_pseudo>
python kaggle_run/run.py all     # dataset -> CPT -> SFT -> GGUF -> degerlendirme

#    Alternatif, elle: training/02_cpt_qwen25_colab.ipynb ve 03_sft_... (Colab)

# 3. Raporu üret
python kaggle_run/run.py fetch eval
copy kaggle_run/build/eval_output/results/*.json evaluation/results/
python evaluation/run_all_evaluations.py --report

# 4. RAG indeksini kur ve servisi ayağa kaldır
python rag/build_index.py
docker compose up -d        # http://localhost:8000
```

### Karşılaştırılacak sistemler

1. Hazır genel amaçlı model (`Qwen2.5-3B-Instruct`)
2. Sadece CPT yapılmış model (`GabonLLM-3B-CPT`)
3. CPT + SFT yapılmış alana özel model (`GabonLLM-3B-Instruct-v1`)
4. CPT + SFT + RAG (tam sistem)

> **Neden 3B ve 7B değil?** Savunma makinesi 7,9 GB RAM'e sahip ve GPU'suz.
> 7B bir modelin `Q4_K_M` sürümü ~4,4 GB tutar ve bu makinede takas belleğine
> düşer; 3B ~2,0 GB ile rahat çalışır. Projenin iddiası CPT/SFT/RAG
> aşamalarının ayrı ayrı katkısını ölçmektir ve temel modelin boyutu bu iddiayı
> değiştirmez. Ayrıntı: `experiments.md`, 17.12.2026 kaydı.

Sonuçlar `reports/final_evaluation_report.md` dosyasında toplanır.

---

## ⚠️ 8. Veri Düzeltme Kaydı (2026-12-17)

Final dönemi başında yapılan denetimde, Vize teslimindeki `data/final/` dosyalarını
etkileyen iki ciddi hata tespit edilmiş ve düzeltilmiştir. Bu bölüm, akademik
şeffaflık gereği bilerek korunmaktadır.

**Hata 1 — Kodlama bozulması.** `build_vize_artifacts.py` içindeki `fix_mojibake()`
fonksiyonunun değiştirme sözlüğünde anahtarlardan biri boş diziydi (`"": "à"`).
Python'da `"abc".replace("", "x")` sonucu `"xaxbxcx"` olduğundan, bu tek satır her
karakterin önüne bir `à` eklemiş ve `data/final/` içeriğinin tamamını (2.134 segment
ile 4.348 talimat örneğinin 4.244'ü) okunamaz hale getirmiştir. Aynı sözlükteki
`"?" -> "À"`, `"fort" -> "forêt"` ve `"Ministre" -> "Ministère"` kuralları da
sağlam metinleri bozuyordu. Kaynak dosyaların (`datasets/pretraining_corpus.jsonl`,
`datasets/sft_chat.jsonl`) geçerli UTF-8 olduğu ve hiçbir mojibake içermediği
denetimle saptanmıştır; agresif temizleme hem gereksiz hem zararlıydı. Fonksiyon,
yalnızca kanıtlanmış bozulmayı onaran muhafazakâr `clean_text()` ile değiştirilmiştir.

*Sonuç:* karakter ve token sayıları tam iki katına çıkmıştı. Gerçek değerler
**6.449.341 karakter** ve **1.695.929 token**'dır (önceden 12.907.476 ve 3.395.898
olarak bildirilmişti). Bu rapordaki tüm sayılar düzeltilmiştir.

**Hata 2 — Kümeler arası veri sızıntısı.** Ayrım, satır listesi karıştırılarak
yapılıyordu. Oysa kaynak derlemde uzun dokümanlar birden çok satıra bölünmüş ve bu
satırlar aynı `document_id` değerini paylaşıyordu. Ölçülen sızıntı: train ile test
arasında 19, train ile validation arasında 19, validation ile test arasında 12 ortak
`document_id`. Ayrım artık **grup düzeyinde** yapılmaktadır ve `scripts/06_split.py`
her çalıştırmada sızıntıyı denetleyip bulursa hata kodu döndürür. Güncel durum:
üç kesişim de **sıfır** (`metadata/split_manifest.json`).

Ayrıca `scripts/06_split.py` eski hâlinde hiçbir denetim yapmadan
«Guaranteed zero data leakage» yazdırıyordu; bu doğru değildi ve betik gerçek bir
doğrulayıcı olarak yeniden yazılmıştır.

---

## 👥 Proje Ekibi
- **Bilgisayar Mühendisliği Bölümü Bitirme Projesi**
- **Detaylı Bilgi ve Raporlar**: [`DATASET_CARD.md`](DATASET_CARD.md), [`INSTRUCTION_CARD.md`](INSTRUCTION_CARD.md) ve [`experiments.md`](experiments.md) dosyalarını inceleyebilirsiniz.
