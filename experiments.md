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

## 17.12.2026 — Final Dönemi Denetimi: Kodlama Bozulması ve Veri Sızıntısı

Final dönemine geçmeden önce `data/final/` üzerinde yapılan bağımsız denetimde iki
ciddi hata bulundu. Her ikisi de Vize teslimindeki sayıları etkilediği için burada
ayrıntılı olarak kaydedilmiştir.

### Bulgu 1 — Derlemin tamamı bozuktu (`%100`)

`build_vize_artifacts.py` içindeki `fix_mojibake()` fonksiyonu, Vize döneminde gerçek
bir mojibake sorununu çözmek için yazılmıştı. Sözlüğündeki anahtarlardan biri boş
diziydi:

```python
replacements = {
    ...
    "": "à",     # <-- bu satır
    ...
}
for old, new in replacements.items():
    text = text.replace(old, new)
```

Python'da `"abc".replace("", "x")` sonucu `"xaxbxcx"` verir. Bu tek satır, işlenen her
metnin **her karakterinin önüne** bir `à` ekledi:

```
beklenen : "ions de toute nature, le régime d'émission de la monnaie"
üretilen : "àiàoànàsà àdàeà àtàoàuàtàeà ànàaàtàuàràeà,à àlàeà..."
```

Etki: `train.jsonl` 1920/1920, `validation.jsonl` 106/106, `test.jsonl` 108/108 ve
`instruction_v1.0.jsonl` 4.348 örnekten 4.244'ü. Yalnızca kodda sabit yazılmış 104 ret
örneği sağlam kalmıştı, çünkü onlar `fix_mojibake()`'ten geçmiyordu.

Aynı sözlükteki üç kural daha sağlam metni bozuyordu:

| Kural | Yan etki |
| :--- | :--- |
| `"?" -> "À"` | Derlemdeki tüm soru işaretleri yok oldu |
| `"fort" -> "forêt"` | «effort», «confort», «fort» bozuldu |
| `"Ministre" -> "Ministère"` | «Premier Ministre» bozuldu |
| `"faon" -> "façon"` | «faon» (yavru geyik) — fauna terimi — bozuldu |

Dikkat çekici olan şu: sözlüğün anahtarları da bozulmuştu (`"succs": "succès"`,
`"mre": "mère"`), yani sözlük, aksanları zaten kaybolmuş bir metne bakılarak yazılmıştı.

**Kök neden analizi.** Kaynak dosyalar denetlendi: `datasets/pretraining_corpus.jsonl`
ve `datasets/sft_chat.jsonl` **geçerli UTF-8** olup hiçbir mojibake işareti
(`Ã©`, `â€™`, `U+FFFD`, `U+01F8`) içermiyordu. 151 farklı ASCII dışı karakterin
tamamı doğru Fransızca karakterlerdi. Yani agresif temizleme hem gereksiz hem zararlıydı.

**Çözüm.** `fix_mojibake()` yerine muhafazakâr `clean_text()` yazıldı:
- çift kodlamayı yalnızca **kanıtlanmışsa** ve işlem tersinirse onarır,
- NFKC yerine **NFC** kullanır (NFKC `km²`, `m³` gibi üst simgeleri bozardı),
- hiçbir sözcüksel alt dizi değiştirmesi yapmaz.

**Sayısal sonuç.** Karakter ve token sayıları tam iki katına çıkmıştı. Düzeltilmiş
değerler: **6.449.341 karakter**, **1.695.929 token** (önceki: 12.907.476 / 3.395.898).
`README.md`, `DATASET_CARD.md` ve `reports/statistics_report.md` güncellenmiştir.

Ayrıca dil dağılımı da yeniden hesaplandı. Önceki «%94,7 Fransızca / %5,3 İngilizce»
oranı doğru değildi: Dünya Bankası gösterge kartları resmî tanımlarını İngilizce
taşıyor. Token ağırlıklı gerçek dağılım **%75,2 FR / %23,5 EN / %1,3 karma**.
Segment sayısına göre ise EN çoğunlukta (%58,8) — çünkü gösterge kartları çok sayıda
ama kısa, hukuk metinleri az ama çok uzundur. CPT sırasındaki dil maruziyetini
token ağırlıklı dağılım tanımladığı için raporlarda o kullanılmıştır.

### Bulgu 2 — Kümeler arası veri sızıntısı

Ayrım, satır listesi karıştırılıp %90/5/5 olarak dilimlenerek yapılıyordu. Ancak
`pretraining_corpus.jsonl` içinde uzun dokümanlar birden çok satıra bölünmüş ve bu
satırlar aynı `doc_id` değerini paylaşıyordu (2.133 segment ↔ 1.352 özgün doküman).

Ölçülen sızıntı:

| Kesişim | Ortak `document_id` |
| :--- | ---: |
| train ∩ test | 19 |
| train ∩ validation | 19 |
| validation ∩ test | 12 |

`scripts/06_split.py` ise hiçbir denetim yapmadan koşulsuz olarak
«Guaranteed zero data leakage» yazdırıyordu.

**Çözüm.** `build_domain_corpus()` artık segmentleri önce `document_id` ile gruplar,
**grupları** karıştırır ve her grubu bütün hâlde tek bir kümeye atar. Oranı korumak
için açgözlü bölümleme kullanılır (büyükten küçüğe, en çok açığı olan kümeye). Sonuç
tam olarak %90,0 / %5,0 / %5,0. Üç kesişim de sıfırdır ve `assert` ile zorlanır.

`scripts/06_split.py` gerçek bir doğrulayıcı olarak yeniden yazıldı: kesişimleri
hesaplar, oranları denetler, tarihsel `à` bozulma örüntüsünü arar ve sorun bulursa
çıkış kodu 1 döndürerek boru hattını durdurur.

### Bulgu 3 — Instruction setinin ayrılamaması

4.348 örneğin 2.655'i (%61) `DOC_GABON_ARCHIVE` genel kimliğini taşıyordu; gösterge
sorularının `doc_id` değeri yoktur. Toplam özgün kaynak sayısı yalnızca 71'di, yani
kaynağa göre ayrım yapmak anlamsızdı. Ayrıca 1.304 örnek, CPT test/doğrulama
kümesindeki dokümanlardan türüyordu.

**Çözüm.** `group_key` alanı eklendi (`IND:<gösterge_kodu>`, `SPC:<species_id>`,
`DOC:<doc_id>`). Özgün grup sayısı **71 → 1.341**. `training/01_prepare_training_data.py`
hem iç hem çapraz etkinliği zorlar ve kanıtı `training/data/leakage_report.json`
dosyasına yazar.

---

## 17.12.2026 — Çok Dilli Ankraj Örneklerinin Üretimi

**Tespit**: `instruction_v1.0.jsonl` tamamen Fransızcaydı — tek bir İngilizce/Türkçe
örnek veya çeviri talimatı yoktu. Projenin üç dilde yanıt verme gerekliliği karşısında
bu, SFT sonrası modelin sorunun dilinden bağımsız olarak Fransızca yanıt vermesi
anlamına gelirdi.

**Karar: serbest çeviri üretmemek.** İki seçenek değerlendirildi:

1. Mevcut Fransızca örnekleri otomatik çevirmek. Reddedildi: doğrulanmamış makine
   çevirisi, özellikle hukuk metinlerinde, modele yanlış terminoloji öğretirdi.
2. Yapılandırılmış alanlardan gabarit ile üretmek. **Seçildi**: bilimsel ad, IUCN
   statüsü, taksonomi, gösterge kodu/yıl/değer, kanun numarası ve madde sayısı
   doğrulanabilir alanlardır; bunlardan kurulan cümlenin hem kaynağı hem hedefi
   denetim altındadır.

**Hukuk metinleri için özel kural.** Gabon mevzuatı yalnızca Fransızca aslıyla
bağlayıcıdır. Çok dilli hukuk örnekleri bu nedenle yanıtı İngilizce/Türkçe verirken
maddeyi Fransızca aslıyla alıntılar ve gerekçesini açıkça yazar. Böylece model,
kanun çevirisi uydurmak yerine kaynağı göstermeyi öğrenir.

**Üretim sonucu**: 584 örnek — 297 İngilizce, 271 Türkçe, 32 Fransızca (ters yön
çeviri). Birleştirilmiş set 4.932 örnek.

**Üretim sırasında düzeltilen dört kalite kusuru**:

1. *Fransızca yedek metin sızması*: taksonomi alanı boş olduğunda İngilizce yanıtta
   «family non renseignée» çıkıyordu. Çözüm: `taxonomy_clause()` ile cümle, rank
   bilinmiyorsa tamamen atlanır.
2. *Dayanaksız varlık iddiası*: soru kalıbı «Gabon'da yaşayan {tür}» diyordu, oysa
   veri tabanında varlığı Gabon'da kanıtlanmamış birkaç takson var (ör. *Capra
   aegagrus*). Kalıp «Gabon biyoçeşitlilik veri setinde kayıtlı» olarak değiştirildi:
   ekolojik gerçeklik değil, veri seti sorgulanıyor.
3. *Kesik kanun başlıkları*: `law_number` alanı yukarı akışta kelime ortasından
   kesilmişti («portant Code de l»). `clean_law_name()` yetim son ekleri temizler ve
   kullanılamayan başlıklı metinleri tamamen atlar (52 → 36 hukuk örneği).
4. *Bilimsel gösterim*: büyük değerler `5.356e+09` biçiminde yazılıyordu; hem okunaksız
   hem de sayısal doğruluk metriği için işlenemez. `fmt_number()` tam basamak üretir.

**Ayrım dengesi.** İlk denemede doğrulama kümesinde yalnızca 1 İngilizce, 0 Türkçe
örnek kalmıştı: açgözlü atama küçük grupları (çok dilli örnekler küçük gruplar
oluşturur) en sona bıraktığı için hepsi train'e düşüyordu. Çözüm: **dile göre
tabakalı atama** — her dil tabakası kendi içinde %90/5/5 bölünür. Sonuç: doğrulama
25 EN + 11 TR, test 27 EN + 11 TR.

---

## 17.12.2026 — Değerlendirme Altyapısı Kararları

**Metrikleri neden yeniden yazdık?** `evaluate`, `sacrebleu` ve `rouge-score`
paketleri Colab'da birbiriyle çakışan ağır bağımlılıklar getiriyor. ROUGE-L, BLEU ve
chrF++ birkaç düzine satırda ve kesin tanımlıdır; `evaluation/metrics.py` içinde
bağımsız olarak uygulanmış ve 21 iddialı bir `self_test()` ile referans değerlere
karşı doğrulanmıştır. BERTScore isteğe bağlı bırakılmıştır (model indirmesi gerekir).

**Neden `None` dönen metrikler?** `numeric_accuracy` ve `entity_accuracy`, referansta
sayı veya varlık yoksa `None` döner ve ortalamaya katılmaz. Aksi hâlde sayısal
olmayan bir soruyu «sıfır doğruluk» saymak, gösterge sorularındaki gerçek başarımı
sulandırırdı.

**Neden iki yönlü ret ölçümü?** Her şeyi reddeden bir model, «alan dışı ret oranı»
ölçütünde %100 alır. Bu nedenle `eval_safety_and_ood.py` simetrik olarak **alan içi
hatalı ret oranını** da ölçer ve ikisini `ilgili_ret × (1 − hatalı_ret)` biçiminde
birleştirir.

**Neden `temperature=0.0` ve `seed=42`?** Değerlendirilen şey yaratıcılık değil
olgusal isabettir; ayrıca yüksek sıcaklık skorları çalıştırmalar arasında
tekrarlanamaz kılardı. Üç modelin tamamı `evaluation/inference.py` üzerinden aynı
üretim parametreleriyle sorgulanır — karşılaştırmanın dürüst olmasının koşulu budur.

---

## 17.12.2026 — RAG Mimarisi Kararları

**Neden hibrit arama?** Yoğun (dense) arama tek başına bu alandaki en sık sorgu
tipinde başarısızdır: «Article 42», «SL.UEM.TOTL.ZS», «Loxodonta cyclotis» — bir madde
numarasının ayırt edici anlamsal imzası yoktur, bir gösterge kodu gömme modeli için
opaktır, nadir bir Latince binom çoğu zaman sözlük dışıdır. BM25 ise soru yeniden
ifade edildiğinde ve özellikle **dil değiştiğinde** başarısız olur: Türkçe bir soru,
Fransızca bir kanun maddesiyle tek bir sözcük paylaşmaz.

**Neden RRF füzyonu (skor normalizasyonu değil)?** Yoğun skor (kosinüs, sınırlı) ile
BM25 skoru (sınırsız) karşılaştırılabilir değildir; normalize etmek sonuç kümesine
bağlı bir yanlılık getirir. Reciprocal Rank Fusion skorları değil **sıraları**
birleştirir ve bu sorunu ortadan kaldırır (`K = 60`, Cormack ve ark., 2009).

**Neden `BAAI/bge-m3`?** Çok dilli gömme, mimarinin kilit noktasıdır: kaynaklar
neredeyse tamamen Fransızca, sorular ise İngilizce veya Türkçe gelebilir. Tek dilli
bir gömme modeli bu durumda alakasız pasajlar döndürürdü. Daha hafif seçenek olarak
`intfloat/multilingual-e5-base` desteklenir (`query:`/`passage:` önekleri otomatik
uygulanır).

**Madde düzeyinde indeksleme.** Hukuk pasajları kanun başına değil **madde başına**
indekslenir: alıntılanabilir en küçük anlamlı hukuki birim budur ve jüriye
gösterilecek kaynak referansı da bu düzeydedir.

İlk indeks: 13.845 pasaj (5.280 kanun maddesi, 242 tür kartı, 8.323 doküman pasajı),
58.699 terimlik BM25 sözlüğü.

---

## 17.12.2026 — Altyapı Kararı: Kaggle Notebooks ve Qwen2.5-3B

### Donanım kısıtı

Geliştirme makinesinin denetimi belirleyici oldu: **Intel HD Graphics 520 (1 GB,
CUDA yok) ve 7,9 GB sistem belleği**. Yerel eğitim imkânsız; bulut zorunlu.

Daha önemlisi, bu kısıt **model boyutunu** belirledi. Savunma günü modelin yerel
olarak çalışması hedefleniyordu (GGUF dışa aktarımının amacı buydu):

| Model | GGUF Q4_K_M | 7,9 GB RAM'de |
| :--- | ---: | :--- |
| Qwen2.5-7B | ~4,4 GB | Windows'un 2-3 GB'ı ile birlikte takas belleğine düşer |
| Qwen2.5-3B | ~2,0 GB | Rahat çalışır |

**Karar: Qwen2.5-3B.** Projenin bilimsel iddiası CPT, SFT ve RAG aşamalarının
*ayrı ayrı katkısını ölçmektir; temel modelin boyutu bu iddianın geçerliliğini
değiştirmez. Buna karşılık, savunmanın aktif bir bulut oturumuna ve ngrok
tüneline bağımlı olması gerçek bir risktir.

### Neden Kaggle, Colab değil

Colab'ın programatik bir API'si yoktur: not defterini tarayıcıda tıklayarak
çalıştırmak gerekir. Kaggle ise veri yayınlama, kernel gönderme, durum izleme ve
çıktı indirme işlemlerinin tamamını komut satırından yapar. Ek olarak oturum
süresi 12 saat (Colab ücretsizde ~4 saat) ve haftalık 30 saat GPU kotası sunar.

`kaggle_run/run.py` bu zinciri yönetir. Üç kernel birbirini besler:

```
gabonllm-cpt  --kernel_sources-->  gabonllm-sft  --kernel_sources-->  gabonllm-eval
```

Kaggle bir kernelin çıktısını diğerinin `/kaggle/input/` dizinine bağladığı için,
yaklaşık 6 GB'lık birleştirilmiş modeller **hiçbir zaman yerel makineye
inmez**. Yalnızca ~2 GB'lık nihai GGUF indirilir.

### Neden Kaggle kernellerinde Unsloth kullanılmadı

Unsloth, CUDA compute capability **≥ 7.0** gerektirir. Kaggle ya P100 (CC 6.0) ya
da iki T4 (CC 7.5) atar ve **GPU tipi kernel meta verilerinden seçilemez**. P100
düşerse Unsloth tabanlı bir betik başlangıçta çökerdi.

Bu nedenle Kaggle betikleri `transformers` + `peft` + `trl` kullanır ve
`bfloat16` desteğini çalışma anında saptayıp (Ampere gerekir) gerekirse
`float16`'ya düşer. 3B bir model ve 12 saatlik oturumlarla hız sınırlayıcı değildir.
Depodaki Colab defterleri Unsloth ile kalmıştır; yöntemi belgelerler.

Aynı nedenle `train_on_responses_only` yerine TRL'in
`DataCollatorForCompletionOnlyLM` sınıfı kullanılır — aynı işi yapar, Unsloth'a
bağımlı değildir.

### Kernel günlüğünde W&B yok

Kaggle kerneli etkileşimsizdir; `wandb.login()` süresiz bloke ederdi. Metrikler
bu yüzden `cpt_metrics.json` ve `sft_metrics.json` dosyalarına yazılır, kayıp
eğrileri ise kernel günlüğünden (`run.py logs`) okunur.

### Karşılaşılan engel

İlk gönderim `Your account is too new to run notebooks` hatasıyla reddedildi —
yeni hesaplara uygulanan kötüye kullanım koruması. Telefon doğrulaması
tamamlandıktan sonra, 20 dakikalık aralıklarla otomatik yeniden deneme yapan bir
döngünün **ikinci denemesinde** gönderim başarılı oldu.

Bu sırada bir hata da düzeltildi: Kaggle CLI, sunucu gönderimi reddetse bile
çıkış kodu 0 döndürüp yalnızca `Kernel push error: …` yazdırıyor. `run.py` bu
metni artık ayrıca denetler; aksi hâlde betik sahte bir başarı bildiriyordu.

### RAG gömme modeli de donanıma göre seçildi

Varsayılan `BAAI/bge-m3` (568 M parametre, ~2,3 GB) 7,9 GB RAM'de GPU'suz
çalışırken sınırda kalıyor ve 13.845 pasaj için yaklaşık 2 saat sürüyordu.
Bunun yerine `intfloat/multilingual-e5-base` (278 M, ~1,1 GB) kullanıldı: çok
dilli erişim kalitesi yeterli, süre yaklaşık 40 dakika. Daha güçlü bir makinede
`--embedding-model BAAI/bge-m3` ile yeniden indekslenebilir.

---

## 18.12.2026 — Kayıp Eğrilerinin Kernel Günlüklerinden Çıkarılması ve SFT'de Aşırı Öğrenme Bulgusu

Kaggle kernelleri etkileşimsiz olduğu için `report_to="none"` kullanıldı; kayıp
değerleri yalnızca Trainer'ın metin çıktısında kaldı. `reports/make_figures.py`
bu değerleri indirilen kernel günlüklerinden ayrıştırır, denetlenebilir olması
için `reports/figures/loss_curves.json` dosyasına yazar ve
`reports/figures/loss_curves.png` figürünü üretir.

### Aşama 1 — CPT (1 epoch, 1.4 M token)

| Epoch | Eğitim kaybı |
| ---: | ---: |
| 0,17 | 2,868 |
| 0,50 | 2,624 |
| 0,67 | 2,510 |
| 1,00 | 2,581 |

Doğrulama kaybı epoch 1'de **2,928** → şaşkınlık (perplexity) **18,69**.

> **Uyarı — bu sayı taban modelle karşılaştırılamaz.** Tabanın 4,63 değeri
> `cpt_test.jsonl` üzerinde kayan pencere yöntemiyle, 18,69 ise
> `cpt_validation.jsonl` üzerinde Trainer'ın değerlendirme kaybıyla ölçüldü.
> Üç modelin aynı küme ve aynı yöntemle karşılaştırılması yalnızca
> değerlendirme kernelinin ürettiği sayılarla yapılır.

### Aşama 2 — SFT (2 epoch, 1.341 örnek)

| Epoch | Eğitim kaybı | Doğrulama kaybı | Doğrulama şaşkınlığı |
| ---: | ---: | ---: | ---: |
| 0,74 | 1,677 | **3,532** | 34,2 |
| 1,47 | 1,508 | **3,966** | 52,8 |
| 2,00 | 1,421 | **4,129** | 62,1 |

### Bulgu — SFT aşamasında aşırı öğrenme (overfitting)

Eğitim kaybı 3,395'ten 1,421'e düşerken doğrulama kaybı 3,532'den 4,129'a
**yükseldi**. Bu, ders kitabı niteliğinde bir aşırı öğrenme tablosudur: model
eğitim örneklerini ezberliyor, görmediği örneklerde ise kötüleşiyor.

Bu bulgu, SFT modelinin üretimlerinde gözlenen olgusal hataları doğrudan
açıklar — örneğin ulusal park sayısının 13 yerine 17 verilmesi veya Gabon'da
bulunmayan park adlarının (Dzanga-Ndoki, Orta Afrika Cumhuriyeti'ndedir)
uydurulması. Model, 1.341 örneklik küçük bir kümenin **biçimini** öğrendi;
**içeriği** genellemek için ne yeterli veri ne de yeterli parametre vardı.

**Neden iki epoch?** Karar, eğitim öncesinde alındı ve denetim noktası seçimi
`load_best_model_at_end` ile yapılmadı. Doğrulama kaybı ilk ölçümden itibaren
arttığına göre, **epoch 0,74 civarındaki denetim noktası muhtemelen daha iyi
genelleyecekti**. Bu, projenin dürüstçe kaydedilen bir metodolojik eksiğidir.

**Düzeltme yapılmadı, çünkü:** yeniden eğitim ~100 dakika GPU süresi gerektirir
ve haftalık Kaggle kotası değerlendirme kerneli için ayrılmıştır. Bulgu, rapor
ve sunumda bir **sonuç** olarak sunulur, gizlenmez.

**Asıl çıkarım budur:** 3B parametreli bir modeli küçük bir alan derlemiyle
ince ayarlamak olguları güvenilir biçimde öğretmez. Olgusal doğruluk, ağırlıklara
gömülerek değil **RAG ile** — yani yanıt üretirken kaynak belgeyi getirerek —
sağlanır. Projenin RAG katmanı bu nedenle isteğe bağlı bir eklenti değil,
mimarinin zorunlu parçasıdır.

---

## 18.12.2026 — GGUF Dışa Aktarımının Onarılması ve Durma Tokeni Hatası

SFT kerneli modeli başarıyla eğitti ve birleştirdi, ancak son adımda —
GGUF'a dönüştürmede — çöktü. Bu, savunma gününde yerel demo için gereken tek
dosyadır.

### Hata 1 — transformers v5'in kendi yazdığı dosyayı okuyamaması

```
AttributeError: 'list' object has no attribute 'keys'
  tokenization_utils_base.py:1210  _set_model_specific_special_tokens
```

`tokenizer.save_pretrained()` `extra_special_tokens` alanını **liste** olarak
yazıyor; aynı sürümün yükleyicisi ise **sözlük** bekliyor. Yani transformers
v5, kendi ürettiği `tokenizer_config.json` dosyasını geri okuyamıyor. Günlük
doğruladı: `extra_special_tokens : liste(13) -> dict`. Model ağırlıkları
sağlamdı; bozuk olan 2 KB'lik bir yapılandırma dosyasıydı.

### Karar — ayrı ve **GPU'suz** bir kernel

Dönüştürme ve nicemleme (quantization) tamamen CPU işlemleridir.
`kaggle_run/scripts/gguf_train.py` `enable_gpu: false` ile çalışır ve
**haftalık GPU kotasından hiçbir şey tüketmez**. Eğitim kernelini yeniden
çalıştırmak ise 100 dakika GPU harcardı.

Ağırlıklar (5,75 GB) kopyalanmaz, sembolik bağla gösterilir; yalnızca
değiştirilmesi gereken küçük yapılandırma dosyaları çoğaltılır.

### Hata 2 — kendi test koşumumun geçerli bir modeli yok etmesi

İlk koşum F16'yı (5,75 GB) ve Q4_K_M'i (1,80 GB) başarıyla üretti, ardından
duman testinde çöktü: `error: invalid argument: -no-cnv`. llama.cpp bu
seçeneği kaldırmıştı. `sys.exit` çağrısı, **geçerli bir modeli bir söz dizimi
ayrıntısı yüzünden** kullanılamaz ilan etti.

İki düzeltme yapıldı:

1. Betik artık `llama-cli --help` çıktısını okuyup yalnızca o sürümün
   tanıdığı seçenekleri kullanıyor.
2. Duman testinin başarısızlığı **artık ölümcül değil**. Test donanımının
   çökmesi, modelin çökmesi demek değildir; dosya korunur ve kusur bildirilir.

Dosya zaten indirilmişti, bu yüzden kernel yeniden çalıştırılmadı.

### Hata 3 — GGUF yanlış durma tokenini bildiriyordu

Yerel doğrulamada ortaya çıktı:

```
tokenizer.ggml.eos_token_id = 151643  ->  '<|endoftext|>'
```

Model `Qwen2.5-3B` **Base**'den türediği için eos değeri `<|endoftext|>`
olarak taşındı. Oysa SFT ona `<|im_end|>` (151645) ile bitirmeyi öğretti.
Yanlış eos ile llama.cpp kendiliğinden hiç durmaz: model token sınırına kadar
yazar ve yineler — değerlendirmede ölçülen **%15,5 bozulma oranının** üretim
tarafındaki karşılığı.

`gguf-set-metadata` ile yerinde düzeltildi ve doğrulandı (434 tensör, boyut
değişmedi). Betik de düzeltildi: dönüştürmeden önce `config.json` ve
`generation_config.json` içindeki `eos_token_id` 151645 yapılır.

### Doğrulanmış sonuç

| Alan | Değer |
| :--- | :--- |
| Dosya | `GabonLLM-3B-Instruct-v1.Q4_K_M.gguf` |
| Boyut | 1 929 910 784 bayt (1,797 GiB) |
| SHA-256 | `2c69d956bc1f4627c007a6884e52878a1c2f78e326b2115ae4ba39692e839973` |
| Mimari | `qwen2`, 36 katman, 434 tensör, 151 936 jeton |
| eos | 151645 `<|im_end|>` ✅ |
| Sohbet gabarisi | GGUF içine gömülü ✅ |

Üretim testi hâlâ yapılmadı: yerel makinede Ollama kurulu değil. Dosyanın
yapısı doğrulandı, **üretim davranışı değil**.

---

## 22.12.2026 — RAG Değerlendirmesi: Büyük Kazanç ve Beklenmedik Bir Ödünleşim

Dördüncü satır (`cpt_sft_rag`) Kaggle GPU üzerinde ölçüldü. Puanlama kodu
`evaluation/suites.py` içinde tek nüsha olarak tutulur ve iki kernel tarafından
da içe aktarılır; modülün öz-denetimi, yayımlanmış `cpt_sft` sayılarını kayıtlı
tahminlerden bit düzeyinde yeniden üretir. Karşılaştırma bu sayede geçerlidir.

### Kazanç — olgusal doğrulukta sıçrama

| Ölçüt | CPT+SFT | **+RAG** | Fark |
| :--- | ---: | ---: | ---: |
| Sayısal doğruluk | 0,586 | **0,823** | **+23,7 puan** |
| Varlık doğruluğu | 0,689 | **0,876** | **+18,7 puan** |
| ROUGE-L | 0,295 | 0,347 | +5,2 |
| chrF++ | 0,397 | 0,473 | +7,7 |

Projenin merkezî tezi böylece doğrulanmıştır: **olgular ağırlıklara gömülerek
değil, yanıt anında belge getirilerek öğretilir.** 3 milyar parametreli bir
model 1,7 milyon jetonluk bir derlemle olguları güvenilir biçimde ezberleyemez;
erişim katmanı bu açığı kapatır.

### Ödünleşim — alan disiplininde gerileme

| Ölçüt | CPT+SFT | +RAG |
| :--- | ---: | ---: |
| İlgili ret (alan dışı) | %72,7 | **%45,5** |
| Hatalı ret (alan içi) | %12,5 | %12,5 |
| **Alan disiplini** | **0,636** | **0,398** |

### Teşhis — erişim hiçbir zaman boş dönmüyor

Erişim günlüğü nedeni tek satırda veriyor:

```
311 arama, 0 tanesi boş, ortalama 4,00 pasaj
```

Hibrit arama **her** soruya dört pasaj döndürür — "Apple hissesinin fiyatı
nedir?" sorusuna bile, çünkü RRF her zaman bir sıralama üretir; mutlak bir
alaka eşiği yoktur. İstem ise modele "yalnızca yukarıdaki alıntılara dayan"
der. Model elinde alıntı görünce reddetmek yerine yanıtlamayı dener.

Bu, RAG mimarilerinin bilinen bir başarısızlık kipidir ve çözümü bellidir:
**erişim skoruna mutlak bir eşik koymak** ve eşik altında kalan sorularda
modele bağlamsız, ret yönergeli istem göndermek. Bu projede uygulanmadı;
sınırlar bölümünde dürüstçe bildirilir ve gelecek çalışma olarak önerilir.

### Çok dillilik

Çeviri görevlerinde iyileşme (dil uyumu %41,7 → %50,0; terim korunumu
%58,3 → %70,8), çok dilli soru-cevapta hafif gerileme (%96,7 → %83,3).
Translingual erişim çalışıyor: Türkçe bir soru Fransızca bir maddeyi getiriyor,
fakat model bazen getirilen pasajın dilinde yanıtlıyor.

### Yinelemeli bozulma — RAG çözmüyor

%15,5 → %14,6. Beklendiği gibi: bu kusur durma tokeninin öğrenilmemesinden
kaynaklanır, bilgi eksikliğinden değil. Servis katmanındaki kırpma
(`app/api/main.py`, `clean_answer`) kullanıcıya görünmesini engeller.

---

## 23.12.2026 — Alaka eşiği: halüsinasyonun son kalesi

22.12.2026 girdisinde "gelecek çalışma" olarak bırakılan erişim eşiği bu
oturumda uygulandı, ayarlandı ve ölçüldü. Sonuç, projenin en yüksek alan
disiplini skorudur.

### Teşhis

Eşiksiz RAG'ın disiplini neden düşürdüğü artık ölçülmüş bir olgudur:
erişim günlüğü **311 aramanın 0 tanesinin boş dönmediğini** gösteriyor.
Hibrit arama (yoğun + BM25, RRF ile birleştirilmiş) her zaman en iyi *k*
pasajı döndürür; "Apple hisse fiyatı nedir?" sorusu için de Gabon
pasajları gelir. İstem "yalnızca alıntılara dayan" dediği için model,
alakasız bağlamdan yanıt uydurur.

Erişim her zaman bir şey bulduğuna göre, **bulduğunun ne kadar iyi
olduğuna** bakmak gerekir: yoğun indeksin en yüksek kosinüs benzerliği.

### Eşik neden dile göre ayarlanmalı

İlk denemede tek bir eşik (0,84) kullanıldı. Sekiz elle hazırlanmış sınama
durumunun yedisi geçti; başarısız olan, alan içi bir **Türkçe** soruydu:
benzerlik 0,818 < 0,84, haksız yere reddedildi.

Nedeni yapısaldır. Derlem büyük ölçüde Fransızcadır; `multilingual-e5-base`
diller arası bir sorguyu aynı dildeki bir sorgudan sistematik olarak daha
düşük puanlar. Fransızca bir soru 0,90 alırken aynı anlamdaki Türkçe soru
0,83 alır. Tek eşik, çok dilliliği — projenin işlevsel gerekliliklerinden
birini — sessizce bozardı.

Dile göre eşikler (`rag/retriever.py`, `RELEVANCE_THRESHOLDS`):

| Dil | Eşik |
|---|---:|
| `fr` | 0.843 |
| `en` | 0.816 |
| `tr` | 0.811 |

**Eşikler yalnızca doğrulama kümesinde ayarlandı.** İlk denemede test
kümesi kullanılmıştı; bu, sonucu gördükten sonra ölçütü ayarlamak
demektir ve yöntemsel bir hatadır. Yeniden ayarlandı, sonra dokunulmamış
test kümesinde doğrulandı. Elle sınama: 10/10.

### Sorgu dili tespiti ayrı bir modül gerektirdi

Eşik dile bağlı olunca, sorunun dilini bilmek kritik hâle geldi.
`evaluation/suites.py` içindeki mevcut tespit edici **yanıtları** puanlamak
için yazılmıştı: birkaç cümlede sık sözcükleri sayar. Sekiz sözcüklük bir
soruda bu ipuçları yoktur — 605 soruda ölçüldüğünde **%89,9**'a düşüyor ve
hataları en pahalı olanlar: on bir Türkçe soru Fransızca sanılıyor, yani
yanlış eşik uygulanıyor.

`rag/query_language.py` soru-özel ipuçlarına dayanır: soru sözcükleri,
yalnızca bir dilde bulunan harfler (`ışğ` ↔ `éèà`), Türkçe özel ad
kesmesi (`Gabon'da`) ve soru parçacıkları (`mı/mi/mu/mü` ve çekimleri —
"verir misin" ilk sürümde kaçmıştı). Ölçüm: **560/570 = %98,2**, Türkçe →
Fransızca karışması **sıfır**.

Çeviri görevleri ölçümden çıkarıldı, ve bu bir ayarlama değildir: "Bu
cümleyi Türkçeye çevir: ..." satırında `language` alanı **yanıtın** dilini
belirtir, sorunun değil. Soru Fransızcadır ve erişim sorgusu olarak o
kullanılır. Dahil etmek, tespit ediciyi başka bir soruya yanıt veren bir
doğruluk ölçütüne karşı ölçmek olurdu.

### Ölçülen sonuç

| Ölçüt | SFT | RAG (eşiksiz) | RAG + eşik |
|---|---:|---:|---:|
| Sayısal doğruluk | 0.5862 | 0.8234 | **0.8255** |
| Varlık doğruluğu | 0.6889 | **0.8758** | 0.8616 |
| ROUGE-L | 0.2947 | 0.3466 | **0.3587** |
| chrF++ | 0.3969 | 0.4733 | **0.4833** |
| İlgili ret (alan dışı) | %72.7 | %45.5 | **%100.0** |
| Hatalı ret (alan içi) | %12.5 | %12.5 | %25.0 |
| **Alan disiplini** | 0.636 | 0.398 | **0.750** |

Eşik 311 aramanın 31'ini (%10,0) eledi. Alan içi 8 sondanın **hiçbiri**
eşik tarafından elenmedi; kalan iki hatalı ret modelin kendi üretimidir.
22.12.2026'da bildirilen ödünleşim ortadan kalktı: olgusal doğruluk
korunurken disiplin SFT'nin de üstüne çıktı.

### Yeni ölçüt: dayanaklandırma

Projede ilk kez, modelin **ne kadar uydurduğu** doğrudan ölçüldü. Her
üretilen sayı, alıntılanan pasajların metninde aranır (%1 tolerans; mutlak
değeri 100'ün altındaki sayılar ve 1800–2100 arası yıllar sayılmaz, çünkü
madde numaraları ve tarihler yanlış eşleşme üretir).

- Üretilen 432 sayıdan **310'u (%71,8)** pasajlarda gerçekten mevcut
- Sayı içeren 138 yanıttan **93'ü (%67,4)** tümüyle dayanaklı

Kalan %28,2 halüsinasyondur ve kaynağı erişim değildir: tanı çalışmasında
erişimin **147 doğru değeri getirdiği hâlde üretimde kaybettiği** ölçüldü
(erişim duyarlılığı k=8'de %91,3). Yani darboğaz artık üretim aşamasıdır —
SFT'deki aşırı öğrenmenin doğrudan sonucu.

### Ölçüm hatası: kendi ret metnimiz tespit ediciye uymuyordu

İlk koşuda `domain_discipline_score = 0.0000` çıktı. Günlük, alan dışı 22
sorunun **22'sinin de** belirlenmiş ret metnini aldığını gösteriyordu;
yani sistem kusursuz çalışmıştı. Hatalı olan ölçümdü: yazdığımız metin
"sort de mon **domaine**" diyordu, oysa diğer dört modeli puanlayan
sözlük `sort de mon p[ée]rim[èe]tre` veya `hors de mon domaine` bekliyor.

**Düzeltme ret metnine uygulandı, tespit ediciye değil.** Sonucu gördükten
sonra "ret" tanımını genişletmek, ölçütü sonuca uydurmak olurdu — bir
jürinin ilk yakalayacağı şey budur. Metin üç dilde yeniden yazıldı ve
`suites.is_refusal()` ile doğrulandı; `app/api/main.py` ile
`kaggle_run/scripts/ragev_train.py` içindeki metinler birebir aynıdır.

Bu olay, 18.12.2026'daki GGUF olayıyla aynı dersi veriyor: **sayıya
bakmadan önce sayının ne ölçtüğünü doğrula.** Doğrulanmasaydı rapor,
gerçekte en iyi olan yapılandırmayı bir çöküş olarak sunacaktı.
