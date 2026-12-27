# Çalışma ve Deney Günlüğü (Experiments Log)

Bu belge, bitirme projesinin ilk 7 haftası boyunca gerçekleştirilen teknik denemeleri, karşılaştırmalı analizleri, karşılaşılan problemleri ve alınan mühendislik kararlarını tarih sırasıyla kayda geçirmektedir.

---

## 28.09.2026 — Problem ve Alan Sınırlarının Belirlenmesi
- **Amaç**: Modelin uzmanlaşacağı alanı belirlemek ve veri setinin aşırı dağınık bir yığına dönüşmesini önlemek.
- **Denenen**: Tüm Orta Afrika ülkelerini (Kamerun, Kongo, Gabon, Orta Afrika Cumhuriyeti) tek bir modelde birleştirmek.
- **Sonuç**: Ülkeler arası ormancılık kanunlarının, bakanlık yapılarının ve kurum isimlerinin çok farklı olması nedeniyle çözülemeyen varlık çelişkileri ve veri kirliliği oluştu.
- **Karar**: Kapsam yalnızca **Gabon Cumhuriyeti** olarak sınırlandırıldı. Üç tamamlayıcı sütun belirlendi: Biyoçeşitlilik (fauna/flora/parklar), Çevre Hukuku (Kanunlar ve kararnameler) ve Ulusal Sosyo-Ekonomik Göstergeler.

---

## 04.10.2026 — PDF Metin Çıkarma Araçlarının Karşılaştırılması (`PyMuPDF` ve `pdfplumber`)
- **Bağlam**: 85 adet resmi PDF dokümanı (kanunlar, koruma raporları, saha sayımları).
- **Deney**:
  - `PyMuPDF (fitz)`: 50 PDF belgesinde denendi. Toplam süre: ~34 saniye. Düz metin akışını başarıyla korudu, metadata alanlarını eksiksiz çıkardı.
  - `pdfplumber`: Aynı 50 PDF belgesinde denendi. Toplam süre: ~4 dakika 12 saniye. Tablo kenarlıklarını tespit etmekte başarılı ancak 100 sayfayı aşan belgelerde bellek tüketimi yüksek ve yavaş.
- **Problem**: 7 belgenin metin katmanı içermeyen taranmış görüntü (scan) olduğu fark edildi (`extraction_error`).
- **Karar**: Hız ve istikrar nedeniyle ana çıkarma motoru olarak **PyMuPDF** seçildi. Taranmış 7 belge ise ayrı bir OCR (*Tesseract* `fra`) akışına yönlendirildi.

---

## 09.10.2026 — Tekrar Eden Verileri Ayıklama: Hash ve MinHash Eşik Analizi
- **Bağlam**: Çeşitli bakanlık sitelerinden indirilen metinlerde aynı kanun ve istatistik tablolarının farklı dosya adlarıyla tekrar ettiği görüldü.
- **Deney**:
  - *1. Aşama*: SHA-256 ile tam eşleşme kontrolü yapıldı. **38 exact duplicate** tespit edilerek elendi.
  - *2. Aşama*: 128 permütasyonlu MinHash ve Jaccard benzerliği üzerinde farklı eşik değerleri 40 çift üzerinde elle incelendi:
    - Eşik 0.70: Farklı türlerin koruma maddelerini benzer şablon nedeniyle yanlışlıkla duplicate saydı (aşırı agresif).
    - Eşik 0.95: Sadece sonundaki imza tarihi farklı olan aynı kanun kopyalarını yakalayamadı (yetersiz).
    - Eşik 0.85: Farklı içerikleri korurken neredeyse aynı olan metinleri kusursuz ayıkladı.
- **Karar**: İki aşamalı filtreleme kabul edildi: Önce SHA-256, ardından $0.85$ eşikli MinHash + Jaccard ile **47 near duplicate** elendi.

---

## 14.10.2026 — Tür Koruma Statülerindeki Çelişkilerin Çözümü
- **Bağlam**: Farklı yıllara ait yayınlarda aynı tür için çelişkili IUCN statüleri tespit edildi (örneğin *Gorilla gorilla* 1996'da *Endangered*, 2016'da *Critically Endangered* olarak geçmişti).
- **Deney**: Eski veriyi doğrudan ezmek vs. çatışmayı kaydederek kronolojik öncelik vermek.
- **Karar**: Veri kaybını önlemek için `metadata/conflicts.json` dosyası oluşturuldu. En güncel tarihli bilimsel kaynağın statüsü geçerli kabul edilirken, geçmiş değişiklikler `change_log.jsonl` kütüğüne işlendi.

---

## 18.10.2026 — Bozuk Kodlama (Mojibake) Tespiti ve Temizleme
- **Bağlam**: Windows ortamındaki metin çıktılarında bazı Fransızca karakterlerin bozulduğu görüldü (`DǸmographique`, `d?Tenviron`, `ǽgǸes`).
- **Neden**: Windows konsol varsayılan kodlaması (CP1252/CP850) ile kaynak UTF-8 dosyalarının çakışması.
- **Çözüm**:
  - Çıkarma ve kaydetme işlemlerinin tamamında `encoding='utf-8'` zorunlu kılındı.
  - Unicode `NFKC` normalizasyonu standartlaştırıldı.
  - Bozuk karakter oranı %10'un üzerinde olan sayfaların doğrudan elenmesi kuralı getirildi.

---

## 22.10.2026 — Tokenizer Seçimi ve Token Hacmi Hesabı
- **Bağlam**: Final döneminde CPT yapılacak açık kaynak model ailesine göre token sayısını belirlemek.
- **Karar**: Çok dilli başarısı ve açık kaynak ağırlıkları nedeniyle **Qwen 2.5** (152k sözlük boyutu) referans tokenizer olarak seçildi. Domain Corpus v1.0 üzerinde toplam **3.395.898 token** hesaplandı.

---

## 25.10.2026 — Instruction Taksonomisi ve Alan Sınırı Örnekleri
- **Bağlam**: *Vize Rehberi* 11. Bölüm gerekliliklerinin karşılanması.
- **Tespit**: İlk instruction havuzunda basit gösterge sorularının oranı çok yüksekti ve modelin alan dışı sorularda sınırını bildirebileceği negatif örnekler yoktu.
- **Aksiyon**:
  - Örnekler dengelenerek 4.348 adede indirildi (rehberdeki 3.000–5.000 hedefi).
  - 104 adet alan dışı ret örneği (`bilgi_yetersizligi`) eklendi (uluslararası borsa, insan tıbbı, spor vb. konularda modelin sınırını belirtmesi sağlandı).
  - Doküman düzeyinde test kümesi izolasyonu tamamlanarak veri sızıntısı riski ortadan kaldırıldı.

---

## 22.12.2026 — Final Aşaması 1. Adım: Continued Pretraining (CPT / DAPT) Deneyi ve Perplexity Analizi
- **Bağlam**: Final dönemi yol haritası uyarınca, açık kaynaklı `Qwen/Qwen2.5-7B` (Base, 4-bit) modelinin Gabon ulusal bilgi tabanına (biyoçeşitlilik profilleri, kanun metinleri ve Dünya Bankası göstergeleri) uyarlanması.
- **Veri Hazırlığı ve Sızıntı Denetimi (`training/00_prepare_training_data.py`)**:
  - Tüm veri tabanındaki **1.580 atomik varlık** (`DOC-*`, Dünya Bankası gösterge kodları ve `SPECIES-*`) tekil varlık kimliği (`entity_id`) düzeyinde `%90 Eğitim (1.422) / %5 Doğrulama (79) / %5 Test (79)` olarak ayrıldı (`CPT <-> SFT` çapraz örtüşme: **0**).
  - SFT veri seti v1.1 sürümüne yükseltilerek Fransızca (`4.411`), İngilizce (`287`), Türkçe (`320`) ve iki dilli çeviri (`65`) örnekleriyle toplam **5.083** talimat çiftine ulaştırıldı.
- **CPT Hiperparametreleri**:
  - Yöntem: Unsloth + **RSLoRA** (`r = 32`, `lora_alpha = 32`, tüm 7 doğrusal projeksiyon katmanı: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), `max_seq_length = 2048` (*sequence packing* aktif), `lr = 5e-5` (`cosine` zamanlayıcı), `2` epoch (`102` optimizasyon adımı).
- **Deneysel Bulgular**:
  - **Doğrulama Kaybı (Validation Loss)**: Adım 20'de `1,2214` iken monoton biçimde düşerek Adım 102'de **`1,0988`** seviyesine indi (aşırı öğrenme / *overfitting* gözlenmedi).
  - **İzole Test Kümesi (`cpt_test.jsonl` — 129 Doküman) Perplexity Sonucu**:
    - CPT Öncesi (Baseline `Qwen2.5-7B-Base`): **`5,5071`**
    - CPT Sonrası (`GabonLLM-7B-CPT`): **`4,1551`**
    - **Net Perplexity İyileşmesi**: **`-%24,55`** (modelin Gabon hukuki, taksonomik ve istatistiksel terminolojisini yüksek başarıyla içselleştirdiği matematiksel olarak doğrulandı).

---

## 23.12.2026 — SFT Aşaması: Base Modelde `<|im_end|>` Gömülüm Problemi ve SFT v1.2 İyileştirmesi
- **Problem Tespiti (SFT v1.1)**: `Qwen2.5-7B-Base` temel modelinden başlanarak yapılan ilk SFT denemesinde, ChatML özel belirteçleri (`<|im_start|>`, `<|im_end|>`) temel modelin dondurulmuş `lm_head` katmanında eğitilmemiş olduğundan model yanıt sonunda duramamış; nadir karakterler üreterek sahte diyalog turlarına devam etmiştir. Ayrıca Türkçe alan dışı ret örneklerinin sayıca azlığı (`24` adet), `BIST 100 endeksi` gibi finansal tuzaklarda sayısal tamamlama refleksini tetiklemiştir.
- **Mühendislik Çözümü (SFT v1.2)**:
  1. **Base-Uyumlu Şablon + Doğal EOS (`<|endoftext|>`, ID `151643`)**: Dondurulmuş özel belirteçler yerine modelin ön eğitimde tam öğrendiği metinsel sınırlar (`### Système:` / `### Utilisateur:` / `### Assistant:`) ve doğal bitiş belirteci `<|endoftext|>` doğrudan etiket maskelemesi (`-100`) ile denetlendi.
  2. **Sınıf Dengesi ve Çok Dillilik**: Alan dışı ret (`bilgi_yetersizligi`) örnekleri FR (`112`), TR (`112`) ve EN (`104`) dillerinde toplam **328** eğitim örneğine çıkarıldı; iki dilli çeviri çiftleri (`FR->TR`, `FR->EN`) **169** adede yükseltildi; Gabon'un tehdit altındaki 41 simge türü (`CR`, `EN`, `VU`, `NT`) güçlendirildi.
- **Sonuç**: Bozuk bitiş karakterleri ve tekrar döngüleri tamamen ortadan kalktı (`%96,41` temiz üretim); Türkçe `BIST 100` ve Fransızca `NASDAQ` tuzaklarında `%100` doğal ve kibar ret davranışı elde edildi.

---

## 24.12.2026 — Final Aşaması 2. Adım: 4 Modelli Bilimsel Karşılaştırma (Ablation Benchmark)
- ** Protokol**: Eğitimde hiç görülmemiş **251 soruluk izole test kümesi (`sft_test.jsonl`)** üzerinde dört farklı model konfigürasyonu aynı metriklerle test edildi (`evaluation/run_evaluation.py`):
  1. **Baseline (`Qwen2.5-7B-Instruct`)**: ROUGE-L **`%21,74`** | chrF++ **`%28,70`** | Olgusal İsabet **`%20,08`** | Alan Dışı Doğru Ret **`%8,33` (`1/12`)**.
  2. **Sadece CPT (`GabonLLM-7B-CPT`)**: Perplexity'yi **`-%24,55`** düşürmesine rağmen SFT olmadan soru-cevap hizalaması bulunmadığından ROUGE-L **`%7,81`**, Alan Dışı Ret **`%0,00`**.
  3. **CPT + SFT v1.2 (`GabonLLM-7B`, Kapalı-Kitap)**: ROUGE-L **`%58,42`** (*Baseline'ın 2,69 katı*) | chrF++ **`%58,67`** | Olgusal İsabet **`%42,94`** | Alan Dışı Doğru Ret **`%100,00` (`12/12`, Alan Sınırı F1 = `%100,00`)**.
  4. **CPT + SFT v1.2 + RAG (`GabonLLM + Gabon Belge Erişimi`)**: ROUGE-L **`%69,15`** (*Baseline'ın 3,18 katı*) | chrF++ **`%66,54`** | Olgusal İsabet **`%58,93`** (kanun maddesi atfında **`%77,50`**, çok dilli İngilizce QA'de **`%90,37`** ROUGE-L, Türkçe QA'de **`%88,62`** ROUGE-L).
- **Bilimsel Çıkarım**: Sonuçlar her katmanın zorunlu ve tamamlayıcı rolünü kanıtlamaktadır: **CPT** alan dilini öğretmekte (`-%24,55` Perplexity), **SFT v1.2** çok dilli asistan davranışını ve `%100` alan sınırı güvenliğini kazandırmakta, **RAG** ise görülmemiş kanun maddeleri ve istatistiklerde olgusal isabeti en üst düzeye taşımaktadır.

---

## 26.12.2026 — Final Aşaması 3. Adım: Çok Dilli Hibrit RAG (ChromaDB + BM25) ve Artımlı JSON Besleme Katmanı
- **Mimari Tasarım (`rag/` & `json_ingest/`)**:
  - **Kalıcı Vektör Veritabanı**: `ChromaDB` (`gabon_knowledge_v1`, HNSW kosinüs uzayı) üzerine **8.648** doğrulanmış Gabon pasajı (`5.264` kanun maddesi, `1.790` doküman kesiti, `1.352` Dünya Bankası göstergesi ve `242` zenginleştirilmiş tür profili) indekslendi.
  - **Çok Dilli Gömülüm (Cross-Lingual Embedding)**: Fransızca kaynak belgelerin Türkçe ve İngilizce sorularla da yakalanabilmesi için `intfloat/multilingual-e5-small` (384 boyut, asimetrik `query:` / `passage:` önekleri) seçildi.
  - **Hibrit RRF ve Alan Dışı Koruma Kalkanı (*OOD Gatekeeper*)**: Vektörel arama, tam madde numarası ve Latince takson eşleşmesi sağlayan ters indeksli **Okapi BM25** ile *Reciprocal Rank Fusion (RRF)* üzerinden birleştirildi; kosinüs eşiği ve yabancı varlık filtresi sayesinde test kümesindeki **12/12 (`%100`)** alan dışı soruda gereksiz belge enjeksiyonu tamamen engellendi.
  - **Kategori Bazlı Artımlı JSON Yükleyici (`json_ingest/add_to_rag.py`)**: 17 resmi Gabon kategorisine yeni JSON belgelerinin SHA-256 tekillik kontrolüyle saniyeler içinde eklenip güncellenebildiği dinamik besleme hattı kuruldu.

---

## 26.12.2026 — Final Aşaması 4. Adım: Kurumsal Web Portalı (Gabon Cumhuriyeti Arması & Kara Panter Teması), FastAPI ve Docker Dağıtımı
- **Backend Servis Katmanı (`app/api/main.py` & `app/api/llm_connector.py`)**:
  - 9 uç noktalı REST API (`/`, `/health`, `/v1/categories`, `/v1/chat`, `/v1/translate`, `/v1/species`, `/v1/sources/{item_id}`, `/v1/benchmarks`, `/v1/rag/ingest`) geliştirildi.
  - Üç kademeli çıkarım bağlayıcısı (*Remote Colab/vLLM GPU*, yerel *Ollama GGUF Q4_K_M* ve GPU gerektirmeyen deterministik *CPU RAG Sentezi*) ile her donanımda kesintisiz çalışma sağlandı.
- **Kurumsal Arayüz Tasarımı (`DESIGN.md` & `app/ui/`)**:
  - Gabon Cumhuriyeti'nin 1963 tarihli resmi devlet arması (*Louis Mühlemann*, `armoiries_gabon.svg`) ve ulusal uyanıklığı simgeleyen **Kara Panter (*Panthère noire / Panthera pardus*, `panthere_noire_gabon.svg`)** kurumsal kimliği esas alındı (`UNITI PROGREDIEMUR` ve `UNION • TRAVAIL • JUSTICE`).
  - Canlı RAG aç/kapat anahtarı, 5 dil modu (`FR`, `TR`, `EN`, `FR+TR`, `FR+EN`), 17 resmi kategori filtresi, doğrulanmış kanun/tür kaynak denetçisi, 242 türlük biyoçeşitlilik gezgini, dinamik JSON yükleme ekranı ve 4 modelli tez benchmark panosu tek arayüzde birleştirildi.
- **Doğrulama ve Konteynerleştirme (`app/test_api.py`, `Dockerfile`, `docker-compose.yml`)**:
  - Tüm FastAPI uç noktaları `%100` başarıyla doğrulandı; gerçek Chromium tarayıcısında (`playwright-cli`) `1440x900` masaüstü ve `390x844` mobil çözünürlüklerde `0` konsol hatası ve `0` yatay taşma (`overflowX = 0`) teyit edildi.

---

## 26.12.2026 — İleri Aşama Yol Haritası: SFT v2 (Açık Uçlu Gabon Soruları ve Bağlamdan Çıkarım Planı)
- **Gözlemlenen Davranışsal Sınırlılık**: Canlı RAG + `GabonLLM-7B-Instruct-v1.2` testlerinde modelin yapılandırılmış sorularda (ör. ilk cumhurbaşkanı Léon Mba, kanun maddeleri, tür statüleri) doğru yanıt verdiği; ancak şablon dışı serbest sorularda (*"Gabon hakkında neler söyleyebilirsin?"*, *"Gabon'da kaç memeli türü vardır?"* gibi dolaylı veya birleştirici sorularda) `Base` model kökenli SFT katı kalıpları nedeniyle gereksiz ret veya kanun listesi tekrarı eğilimi gösterebildiği gözlemlendi.
- **SFT v2 Mühendislik Planı (Modelin Her Türlü Gabon Sorusunu Yanıtlayabilmesi İçin)**:
  1. **CPT Temelinin Korunması**: `-%24,55` perplexity iyileşmesi kanıtlanmış olan `GabonLLM-7B-CPT-LoRA` ağırlıkları başlangıç noktası olarak korunacaktır.
  2. **Bağlamdan Açık Çıkarım (*Reading Comprehension*) Eğitimi**: `Tarih`, `Hukuk`, `Ekonomi` ve `Biyoçeşitlilik` pasajları eşliğinde açık uçlu, çok adımlı ve örtük anlam çıkarmaya dayalı (~2.000 yeni örnek) eklenerek modelin RAG bağlamını her koşulda sentezlemesi öğretilecektir.
  3. **Çok Dilli İnsani Diyalog Becerisi (%15–20)**: Fransızca, İngilizce ve Türkçe dillerinde genel akıl yürütme, özetleme ve doğal sohbet örnekleri eklenerek `Base` modelden gelen mekanik ton giderilecektir (alternatif kol olarak `Qwen2.5-7B-Instruct` tabanı üzerinde CPT+SFT birleştirme deneyi de planlanmıştır).
  4. **Kademeli Yanıt Politikası**: Katı ret (`bilgi_yetersizligi`) yalnızca alan dışı (`OOD`) sorulara uygulanacak; Gabon içi sorularda model mevcut RAG bilgisini sonuna kadar sentezleyip yalnızca eksik kalan detayı şeffaf biçimde belirtecektir.
