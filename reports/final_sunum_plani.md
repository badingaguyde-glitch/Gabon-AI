# Final Sunumu — Slayt Planı

**Bitirme Projesi — GabonLLM: Gabon Cumhuriyeti için Alana Özel Dil Modeli**

> Bu dosya sunumun **içerik planıdır**, sunumun kendisi değildir. Rakamlar
> `evaluation/results/` ve `reports/final_evaluation_report.md` dosyalarından
> doldurulacaktır. Yer tutucular `⟨…⟩` biçimindedir.
>
> Hedef süre: **15 dakika sunum + 5 dakika soru**. Slayt başına ortalama 45 sn.
> Toplam 18 slayt; 5 ve 6 numaralı teknik slaytlar gerekirse atlanabilir.

---

## Anlatının ekseni

Tüm sunum tek bir cümleyi kanıtlamak üzere kurgulanmıştır:

> **Genel amaçlı bir model Gabon hakkında güvenle yanlış konuşur; alana
> uyarlanmış bir model doğru konuşur veya bilmediğini söyler.**

Her slayt bu cümleye bir tuğla ekler. Dört aşamalı karşılaştırma
(`Temel → CPT → CPT+SFT → CPT+SFT+RAG`) sunumun omurgasıdır ve 3 kez geri döner:
problemde, yöntemde, sonuçlarda.

---

## Bölüm 1 — Problem (3 slayt, ~2 dk)

### Slayt 1 — Kapak
- Proje adı, öğrenci adı, danışman, bölüm, tarih
- Tek satırlık tanım: *Gabon Cumhuriyeti'nin biyoçeşitliliği, çevre hukuku ve
  ulusal göstergeleri üzerine uzmanlaşmış, Fransızca/İngilizce/Türkçe yanıt veren
  bir dil modeli*

### Slayt 2 — Problem: halüsinasyon
> **Bu slayt sunumun en önemli slaytıdır. Jüriyi burada ikna edersiniz.**

- Solda: `Qwen2.5-3B-Instruct`'a sorulan bir Gabon sorusu ve **uydurma yanıtı**
- Sağda: aynı soru, `GabonLLM`'in **kaynaklı yanıtı**
- Örnek alın: `evaluation/results/base_qa_predictions.jsonl` ile
  `cpt_sft_qa_predictions.jsonl` dosyalarını yan yana koyun ve en çarpıcı çifti seçin
- Alt not: temel modelin alan dışı sorularda ret oranı **%9,1** (22 sorudan 2'si) —
  yani neredeyse hiç reddetmiyor, hep bir şey uyduruyor. Nihai yapılandırmada
  bu oran **%100**'dür.

### Slayt 3 — Alan ve kapsam
- Dört sütun: Biyoçeşitlilik (242 tür) · Çevre hukuku (21 metin, 5.280 madde) ·
  Göstergeler (Dünya Bankası 1960-2025, EDSG-III) · Tarih ve kurumlar
- Kapsam dışı olanı da söyleyin: uluslararası siyaset, tıbbi tavsiye, genel kodlama
- Hedef kullanıcı: ekoloji araştırmacıları, ANPN personeli, çevre hukukçuları, öğrenciler

---

## Bölüm 2 — Veri (4 slayt, ~3,5 dk)

### Slayt 4 — Veri boru hattı
- Akış şeması: Kaynaklar → Çıkarma → Temizleme → Filtreleme → Tekrar ayıklama →
  Ayrım → Domain Corpus + Instruction Dataset
- Rakamlar: 2.318 ham doküman → **2.133 segment / 1.352 özgün doküman**,
  **6.449.341 karakter**, **1.695.929 token**
- 8 kurumsal kaynak, tamamı SHA-256 ile kayıtlı (`metadata/source_registry.json`)

### Slayt 5 — Instruction Dataset v1.1
- **4.932 örnek**, 12 görevli taksonomi
- Dil dağılımı: %82,1 FR · %12,5 EN · %5,4 TR
- Zorunlu kategori: **120 `bilgi_yetersizligi` örneği** — modele "bilmiyorum"
  demeyi öğretmek, uydurmasını engellemek için
- Çeviri çiftleri yapılandırılmış alanlardan gabarit ile üretildi; **hukuk
  metinlerinde serbest çeviri yapılmadı** (gerekçe slayt 6'da)

### Slayt 6 — Metodolojik karar: hukukta çeviri yapmamak
> Jürinin takdir edeceği bir karardır, atlanmamalı.

- Gabon mevzuatı **yalnızca Fransızca aslıyla bağlayıcıdır**
- Resmî olmayan bir çevirinin hukuki değeri yoktur
- Bu yüzden model, İngilizce/Türkçe yanıt verirken maddeyi **Fransızca aslıyla
  alıntılar** ve nedenini açıkça yazar
- Sonuç: model kanun çevirisi uydurmayı değil, **kaynak göstermeyi** öğrenir
- Canlı örnek gösterin (`qualitative_samples.json`, `turc` etiketli yanıt)

### Slayt 7 — Veri sızıntısını önleme ⚠️
> **Dürüstlük slaytı. Hatayı siz söylerseniz güç kazanırsınız; jüri bulursa
> kaybedersiniz.**

- Vize sonrası denetimde iki ciddi hata bulundu ve düzeltildi:
  1. **Kodlama bozulması**: `"": "à"` → `str.replace("", …)` her karakterin önüne
     `à` ekliyordu. Derlemin **%100'ü** bozuktu; token sayısı iki katına çıkmıştı
  2. **Sızıntı**: train∩test 19, train∩val 19, val∩test 12 ortak `document_id`
- Düzeltme: grup düzeyinde ayrım + her çalıştırmada otomatik denetim
- Güncel durum: **üç kesişim de sıfır** (`metadata/split_manifest.json`)
- Ek olarak: SFT tarafında `group_key` ile çapraz etkinlik
  (71 → 1.341 özgün grup)

---

## Bölüm 3 — Yöntem (3 slayt, ~2,5 dk)

### Slayt 8 — İki aşamalı eğitim
- **Aşama A — CPT/DAPT**: `Qwen2.5-3B` (Base) + QLoRA 4-bit, LoRA r=32,
  embeddings dahil, 1 epoch, lr=5e-5
  - *Neden embeddings?* Alan sözcükleri (Gabon yer adları, Latince binomlar,
    hukuki başlıklar) temel modelde zayıf temsil ediliyor
- **Aşama B — SFT**: ChatML gabarit, LoRA r=16, 2 epoch, lr=2e-4
  - *Neden yalnızca yanıtlarda kayıp?* Aksi hâlde model soruları üretmeyi öğrenir
- **Figür**: `reports/figures/loss_curves.png` — iki aşamanın kayıp eğrileri
  (W&B yok: Kaggle kerneli etkileşimsiz, değerler kernel günlüğünden çıkarıldı)

### Slayt 9 — Altyapı kararları
- Kaggle Notebooks (P100/T4, 12 saatlik oturum, 30 sa/hafta)
- Kernel zinciri: CPT çıktısı → SFT girdisi → değerlendirme girdisi
  (6 GB'lık model hiç yerel makineye inmiyor)
- **Qwen2.5-3B tercihi, bilinçli bir donanım kararıdır**: savunma makinesi
  7,9 GB RAM ve GPU'suz. 3B `Q4_K_M` ~2 GB, yerelde rahat çalışır; 7B ~4,4 GB,
  çalışmaz. Sunumun bulut oturumuna bağımlı olmaması için 3B seçildi

### Slayt 10 — Sistem mimarisi
- Şema: Kullanıcı → Web arayüzü → FastAPI → (RAG anahtarı) → ChromaDB + BM25 →
  GabonLLM (Ollama/GGUF) → kaynaklı yanıt
- Hibrit arama: **RRF füzyonu** (skor değil *sıra* birleştirme)
- Çok dilli gömme: Türkçe soru → Fransızca kanun maddesini bulur
- Docker ile tam yeniden üretilebilirlik

---

## Bölüm 4 — Sonuçlar (5 slayt, ~5 dk)

> Bu bölümün tamamı `reports/final_evaluation_report.md` dosyasından doldurulur.

### Slayt 11 — Alan perplexitesi (CPT'nin katkısı)
| Model | Perplexite | Degisim |
|---|---:|---:|
| Temel | 4.635 | — |
| CPT | 4.095 | %-11.6 |
| CPT+SFT | 4.214 | %-9.1 |
| CPT+SFT+RAG | — (uygulanmaz) | — |

- Düşük daha iyi. CPT'nin alana uyarlamayı başardığının ölçülebilir kanıtı
- **Hazırlıklı olun**: SFT'den sonra perplexite *artabilir*. Bu normaldir — model
  artık ham metni değil diyaloğu modelliyor. Jüri sorarsa bunu söyleyin

### Slayt 12 — Olgusal doğruluk
| Model | Sayisal dogruluk | Varlik dogrulugu | ROUGE-L | chrF++ |
|---|---:|---:|---:|---:|
| Temel | 0.460 | 0.623 | 0.164 | 0.296 |
| CPT | 0.495 | 0.635 | 0.276 | 0.332 |
| CPT+SFT | 0.586 | 0.689 | 0.295 | 0.397 |
| CPT+SFT+RAG (eşiksiz) | 0.823 | 0.876 | 0.347 | 0.473 |
| **CPT+SFT+RAG + alaka eşiği** | 0.826 | 0.862 | 0.359 | 0.483 |

- `numeric_accuracy`: gösterge değeri %1 tolerans içinde doğru mu
- `entity_accuracy`: madde numarası, gösterge kodu, IUCN statüsü korunuyor mu
- **Dayanaklandırma (yeni ölçüt):** üretilen 432 sayıdan **310'u (%71,8)** alıntılanan
  pasajlarda gerçekten mevcut; sayı içeren 138 yanıttan **93'ü (%67,4)** tümüyle
  dayanaklı. Bu, "model ne kadar uyduruyor?" sorusunun doğrudan ölçümüdür ve
  ROUGE/BLEU'nun veremediği bilgidir.

### Slayt 13 — Halüsinasyon direnci
| Model | Ilgili ret | Hatali ret | Kaynak gosterme | Alan disiplini |
|---|---:|---:|---:|---:|
| Temel | %9.1 | %0.0 | %25.0 | 0.091 |
| CPT | %0.0 | %0.0 | %25.0 | 0.000 |
| CPT+SFT | %72.7 | %12.5 | %50.0 | 0.636 |
| CPT+SFT+RAG (eşiksiz) | %45.5 | %12.5 | %50.0 | 0.398 |
| **CPT+SFT+RAG + alaka eşiği** | %100.0 | %25.0 | %62.5 | **0.750** |

- **İki yönlü ölçüm neden şart?** Her şeyi reddeden model birinci sütunda %100
  alır. Bu yüzden alan içi hatalı ret de ölçülür:
  `disiplin = ilgili_ret × (1 − hatalı_ret)`
- Bu metodolojik titizlik, jürinin soracağı ilk sorulardan birini önceden yanıtlar
- ⚠️ **Eşiksiz RAG disiplini düşürüyor (0,636 → 0,398) — bunu siz söyleyin, jüri
  sormadan.** Neden: erişim günlüğü 311 aramanın **0 tanesinin boş dönmediğini**
  gösteriyor. Hibrit arama her soruya pasaj verir, "Apple hissesi" sorusuna bile;
  istem ise "yalnızca alıntılara dayan" der, model de reddetmek yerine yanıtlar.
- ✅ **Teşhisin ardından çözüm uygulandı: dile göre ayarlanmış alaka eşiği.**
  Erişimin en yüksek benzerlik skoru eşiğin altındaysa model hiç çağrılmaz;
  belirlenmiş bir ret metni döndürülür. Eşikler yalnızca **doğrulama** kümesinde
  ayarlandı (`fr` 0,843 · `en` 0,816 · `tr` 0,811), test kümesine dokunulmadı.
  Diller ayrı ayrı ayarlanmalıdır: diller arası benzerlik yapısal olarak daha
  düşüktür, tek eşik Türkçe alan içi soruları haksız yere reddediyordu.
- Sonuç: alan dışı 22 sorunun **tamamı** reddedildi, alan içi 8 sondanın **hiçbiri**
  eşik tarafından yanlışlıkla elenmedi; kalan 2 hatalı ret modelin kendi üretimidir.
  Disiplin **0,750** — projenin en yüksek değeri, SFT'nin 0,636'sının da üstünde.
- Ödünleşim ortadan kalktı: olgusal doğruluk korunurken (%82,6) disiplin de arttı.

### Slayt 14 — Çok dillilik
| Model | Cok dilli SC: dil uyumu | chrF++ | Terim korunumu |
|---|---:|---:|---:|
| Temel | %100.0 | 0.279 | %43.8 |
| CPT | %93.3 | 0.345 | %44.6 |
| CPT+SFT | %96.7 | 0.460 | %82.1 |
| CPT+SFT+RAG (eşiksiz) | %83.3 | 0.425 | %85.7 |
| **CPT+SFT+RAG + alaka eşiği** | %86.7 | 0.426 | %83.9 |

- `Dil uyumu`: yanıt gerçekten istenen dilde mi — BLEU tek başına yanıltıcıdır
- chrF++ Türkçe için tercih edildi: sondan eklemeli dilde sözcük temelli metrikler
  doğru çekimleri cezalandırır

### Slayt 15 — Canlı demo (3 dk)
> **Önceden kaydedilmiş video hazırlayın.** Canlı demo savunmada bozulabilir.

Gösterilecek dört davranış, bu sırayla:
1. Hukuki soru → kaynaklı yanıt, madde numarasıyla
2. **RAG anahtarını kapatın, aynı soruyu tekrar sorun** → farkı gösterin
3. Alan dışı soru → kibar ret
4. Aynı soru İngilizce ve Türkçe → doğru dilde yanıt

---

## Bölüm 5 — Kapanış (3 slayt, ~2 dk)

### Slayt 16 — Sınırlar ve dürüst değerlendirme
> Sınırlarını bilen bir öğrenci, bilmeyen bir öğrenciden daha güvenilirdir.

- Derlem hacmi mütevazı (~1,70 M token); daha büyük bir derlem CPT kazancını artırırdı
- `profil_biodiversite` ve `taxonomie_espece` örnekleri azınlıkta (%6,4)
- Tür veri tabanında varlığı Gabon'da kanıtlanmamış birkaç takson var
- Çeviri çiftleri gabarit üretimi; serbest metin çevirisi değerlendirilmedi
- Ret tespiti sözlük tabanlı; elle doğrulama gerektirir
- **Dayanaklandırma %71,8'de kalıyor**: alaka eşiği alan dışı soruları çözdü, ama
  alan içinde model hâlâ üç sayıdan birini pasajlarda bulunmayan bir değerle
  üretiyor. Kalan halüsinasyonun kaynağı erişim değil üretimdir: erişim 147 doğru
  değeri getirdiği hâlde yanıtta kaybetmiştir (`experiments.md`, 23.12.2026)
- **Ret tespiti sabit bir sözlüğe bağlı**: ölçüm sırasında kendi ret metnimiz
  tespit ediciyle uyuşmadığı için disiplin sıfır göründü. Metni düzelttik,
  **tespit ediciyi değil** — sonucu gördükten sonra ölçütü değiştirmek
  yöntemsel bir hata olurdu (`experiments.md`, 23.12.2026)
- **SFT aşamasında aşırı öğrenme ölçüldü**: eğitim kaybı 3,40 → 1,42 düşerken
  doğrulama kaybı 3,53 → 4,13 yükseldi. `load_best_model_at_end` kullanılmadı;
  epoch ~0,74 denetim noktası muhtemelen daha iyi genellerdi. Bu, modelin
  olgusal hatalarını (park sayısı, uydurma park adları) açıklar — ve **RAG'ın
  neden isteğe bağlı bir eklenti değil, mimarinin zorunlu parçası olduğunu**
  gösterir. Ayrıntı: `experiments.md`, 18.12.2026 girdisi

### Slayt 17 — Katkılar
- Gabon alanında **ilk** açık, kaynaklı, sızıntısız veri seti (derlem + talimat)
- CPT/SFT/RAG katkılarının **ayrı ayrı ölçülmesi**
- Hukuk alanında çeviri yerine **kaynak gösterme** yaklaşımı
- Tamamen yeniden üretilebilir: `seed=42`, Docker, otomatik sızıntı denetimi

### Slayt 18 — Teşekkür ve sorular
- Depo bağlantısı
- Yedek slaytlar: hiperparametre tabloları, kayıp eğrileri, sızıntı denetim çıktısı

---

## Yedek slaytlar (soru gelirse)

| Konu | İçerik | Kaynak |
|---|---|---|
| Hiperparametreler | CPT ve SFT tam ayarları | `cpt_metrics.json`, `sft_metrics.json` |
| Kayıp eğrileri | train/eval loss, iki aşama | `reports/figures/loss_curves.png` |
| SFT'de aşırı öğrenme | doğr. kaybı 3,53 → 4,13 | `reports/figures/loss_curves.json` |
| Sızıntı kanıtı | Üç kesişim = 0 | `training/data/leakage_report.json` |
| Görev türü dağılımı | 12 kategori | `INSTRUCTION_CARD.md` |
| Neden Qwen2.5? | 152k sözcük dağarcığı, FR/EN/TR yerel desteği | `experiments.md` |
| Neden Unsloth değil? | P100 CC 6.0 < 7.0 gereksinimi | `kaggle_run/README.md` |
| RAG neden hibrit? | "Article 42", "SL.UEM.TOTL.ZS" dense aramada bulunamaz | `rag/README.md` |

---

## Hazırlık kontrol listesi

- [x] Tüm ⟨…⟩ yer tutucuları gerçek rakamlarla dolduruldu (23.12.2026)
- [ ] Slayt 2 için en çarpıcı halüsinasyon/doğru yanıt çifti seçildi
- [ ] Demo videosu kaydedildi (RAG açık/kapalı karşılaştırması dahil)
- [ ] Ollama yerelde çalışıyor, model yüklü, internet olmadan test edildi
- [ ] `reports/final_evaluation_report.md` 6. bölümü (Yorum) elle yazıldı
- [ ] `experiments.md` kayıp eğrileriyle güncellendi
- [ ] Yedek slaytlar hazır
- [ ] Prova yapıldı, süre 15 dakikanın altında
