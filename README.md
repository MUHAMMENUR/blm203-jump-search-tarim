# SmartAgri-JumpSearch: Akıllı Tarım SD Kart Sensör Kayıtlarında Arama Sistemi

**İstanbul Gedik Üniversitesi — Mühendislik Fakültesi**  
**Ders:** BLM203 – Veri Yapıları ve Algoritma Analizi  
**Öğretim Elemanı:** Dr. Öğr. Üyesi Burcu Bektaş Güneş  
**Ödev Kodu:** `BLM203-50`  
**Öğrenci:** MUHAMMED NUR SANDA (`251046008`) — Yazılım Mühendisliği (1. Şube)

---

## 1. Gerçek Hayat Problemi

Akıllı tarım sahalarında toprak nemi ve sıcaklık sensörleri, ölçümlerini zaman sırasıyla (kronolojik olarak artan zaman damgalarıyla) yerel bir **SD karta (NAND Flash blok depolama birimine)** yazmaktadır. Bu gömülü depolama ortamında **ileriye doğru sıralı okuma (sequential read-ahead)** ucuz iken, **geriye doğru konumlanma (backward seek / buffer flush)** ileriye okumaya kıyasla çok daha pahalıdır.

Çiftçi veya ziraat mühendisi *"Şu tarih ve saatteki toprak nem değeri neydi?"* diye sorguladığında:
- **Linear Search ($O(n)$)** hiç geri okuma yapmaz ancak yüz binlerce kayıtta çok yavaştır.
- **Binary Search ($O(\log n)$)** az karşılaştırma yapar ancak her adımda dizide ileri-geri rastgele sıçramalar yaparak SD kart sıralı okuma tamponunu bozar.
- **Jump Search ($O(\sqrt{n})$)** ise `m` boyutlu bloklarla yalnızca ileriye doğru sıçrar ve hedef bloğu bulduğunda **en fazla 1 kez** blok başlangıcına dönerek ardışık ileri okuma yapar.

---

## 2. Projenin Amacı ve Temel Özellikler

Bu projenin amacı, zaman sıralı tarla nem sensörü günlüklerinde **ayarlanabilir blok boyutlu (`block_size = m`) Jump Search** ve **Binary Search** algoritmalarını sıfırdan gerçeklemek, kaydın bulunmadığı durumlar için deterministik bir sözleşme tanımlamak ve farklı kayıt sayıları ($N$), blok boyutları ($m$) ile sorgu konumlarında en uygun parametreyi deneysel olarak belirlemektir.

- **Sıfırdan Algoritma Gerçeklemesi:** Hazır `bisect` vb. arama fonksiyonları kullanılmadan `jump_search`, `binary_search` ve doğrulama referansı `linear_search` sıfırdan kodlanmıştır.
- **Ayarlanabilir Blok Boyutu (`m`):** Varsayılan olarak $m = \lfloor\sqrt{N}\rfloor$ seçilir; kullanıcı istediği pozitif tam sayıyı (`--block-size 64`, `316`, `1000` vb.) verebilir. Geçersiz değerler (`m <= 0`) güvenli şekilde reddedilir.
- **Bulunamayan Sorgu Davranışı Sözleşmesi:** Kayıt bulunamadığında `found=False, index=-1` ile birlikte dört açık durum kodu üretilir:
  - `EMPTY_DATASET`: Veri kümesi boş ($N=0$).
  - `BEFORE_FIRST_RECORD`: Sorgu zamanı SD karttaki ilk ölçüm kaydından daha eski.
  - `AFTER_LAST_RECORD`: Sorgu zamanı SD karttaki son ölçüm kaydından daha yeni (`0` geri okuma!).
  - `MISSING_INTERVAL_RECORD`: Sorgu zamanı kayıt aralığı içinde ancak tam o saniyede ölçüm yok; sistem **en yakın önceki ve en yakın sonraki** sensör kayıtlarını çiftçiye otomatik olarak önerir.
- **SD Kart Erişim Telemetrisi:** Toplam adım, blok sıçrama, doğrusal tarama, ileri okuma (`forward_reads`), geriye konumlanma (`backward_seeks`), ağırlıklı SD kart maliyeti ve çalışma süresi (µs/ms) ölçülür.

---

## 3. Kullanılan Teknolojiler ve Proje Dizin Yapısı

- **Programlama Dili:** Python 3.12 (Çekirdek uygulama ve algoritmalar yalnızca Python standart kütüphanesini kullanır)
- **Test Çatısı:** `unittest` (Normal, sınır ve hatalı girdileri kapsayan 12 otomatik senaryo)
- **Deney ve Görselleştirme:** `time.perf_counter_ns`, `tracemalloc`, `matplotlib` (300 DPI grafikler)

```text
blm203-jump-search-tarim/
├── main.py                         # Etkileşimli Türkçe CLI ve komut satırı çalıştırıcısı
├── requirements.txt                # Bağımlılık listesi (matplotlib)
├── README.md                       # Sistem dokümantasyonu, kurulum ve deney özeti
├── src/
│   ├── models.py                   # SensorRecord, SearchMetrics ve SearchResult modelleri
│   ├── search_algorithms.py        # Sıfırdan Jump Search, Binary Search ve Linear Search
│   ├── data_generator.py           # Fiziksel benzetimli sentetik sensör üreticisi ve CSV G/Ç
│   └── experiment_runner.py        # 7 tekrarlı deney motoru ve 300 DPI grafik üreticisi
├── data/
│   └── sample_sensor_logs_10000.csv # 10.000 kayıtlık örnek sıralı tarla sensör verisi
├── tests/
│   └── test_search.py              # T-01 .. T-12 birim ve sınır/hata testleri
└── results/
    ├── experiment_results.json     # Tüm deneylerin ham ölçüm çıktıları
    ├── test_results.json           # 12 test senaryosunun doğrulama raporu
    └── figures/                    # Mimari diyagram, ekran görüntüleri ve performans grafikleri
```

---

## 4. Sistemin Çalışma Akışı ve Algoritmanın Görevi

![Sistem Mimarisi ve Jump Search Akışı](results/figures/fig1_architecture_flow.png)

1. **Veri Katmanı:** `data_generator.py` gün içi sıcaklık dalgalanması, buharlaşma ve otomatik damla sulama döngüsünü simüle ederek zaman sırasıyla artan sensör kayıtları üretir veya CSV dosyasından yükler (`verify_sorted_order` ile sıralılık denetlenir).
2. **Sorgu Ayrıştırma:** Çiftçinin girdiği `YYYY-MM-DD HH:MM:SS` tarih-saat metni veya Unix saniye değeri doğrulanarak arama anahtarına (`target_epoch`) dönüştürülür.
3. **Jump Search Görevi:**
   - **1. Aşama (Blok Sıçrama):** `m` büyüklüğünde adımlarla (`m-1, 2m-1, ...`) yalnızca ileriye doğru sıçrayarak `records[block_end].timestamp >= target` olan ilk bloğu belirler.
   - **2. Aşama (Blok İçi Doğrusal Tarama):** Aday bloğun başlangıcına (`prev`) **tek bir kez** geri konumlanır ve blok içinde ileriye doğru ardışık okuma yapar. Hedefi aşan ilk kayıtta erken durur (`early termination`).
4. **Binary Search Görevi:** Aynı sıralı dizi üzerinde `[low, high]` aralığını her adımda yarıya bölerek $O(\log_2 N)$ karşılaştırma referansı üretir.

---

## 5. Kurulum ve Çalıştırma Adımları

### 5.1 Kurulum

```bash
git clone https://github.com/MUHAMMENUR/blm203-jump-search-tarim.git
cd blm203-jump-search-tarim
pip install -r requirements.txt
```

### 5.2 Çalıştırma Komutları

**1) Etkileşimli Türkçe Komut Satırı Menüsü (CLI):**
```bash
python main.py
```

**2) Gerçekçi Çiftçi Sorgu Senaryoları Demosu (Bulunan, Özel Blok ve Bulunamayan Sorgular):**
```bash
python main.py --demo
```

**3) Tek Satırda Parametrik Tarih-Saat ve Blok Boyutu Sorgusu:**
```bash
python main.py --query "2026-05-04 07:45:30" --size 100000 --block-size 316
```

**4) Otomatik Birim ve Sınır Testlerini Çalıştırma (12 Test):**
```bash
python main.py --test
python -m unittest discover -s tests -v
```

**5) Tüm Performans Deneylerini ve Grafikleri Yeniden Üretme:**
```bash
python main.py --benchmark
```

---

## 6. Örnek Girdi / Çıktı ve Uygulama Ekran Görüntüleri

### Demo Çalıştırma Çıktısı (`python main.py --demo`)

```text
==============================================================================
  SMARTAGRI-JUMPSEARCH | AKILLI TARIM SD KART SENSÖR ARAMA DEMO ÇIKTISI
  Öğrenci: MUHAMMED NUR SANDA (251046008) | Ödev Kodu: BLM203-50
==============================================================================
[VERİ SETİ] SD Kart Kayıt Sayısı : 10,000 adet sıralı sensör ölçümü
[ARALIK]    İlk Kayıt            : 2026-05-01 00:00:00 (Nem: %53.9)
[ARALIK]    Son Kayıt            : 2026-05-08 20:27:00 (Nem: %66.5)
[AYAR]      Optimal Blok Boyutu  : m = floor(sqrt(10000)) = 100

>>> SENARYO 1 (Mevcut Kayıt Sorgusu): Çiftçi '2026-05-04 07:55:30' saatindeki nemi soruyor
    [BULUNDU] Algoritma: Jump Search | İndeks: 4250 | Zaman: 2026-05-04 07:55:30 | Toprak Nemi: %27.2 | Sıcaklık: 22.5 °C | Sulama: Kapalı
    Jump Search  (m=100) -> Toplam Adım:   94 (Blok Sıçrama: 43, Doğrusal: 51) | İleri: 93, Geri: 1 | Süre: 29.60 µs
    Binary Search         -> Toplam Adım:   14 | İleri: 9, Geri: 5 | Süre: 7.20 µs
    Linear Search (Ref.)  -> Toplam Adım: 4251 | İleri: 4251, Geri: 0 | Süre: 335.90 µs

>>> SENARYO 2 (Erken Kayıt & Ayarlanabilir Blok m=32): Sorgu = '2026-05-01 01:48:00'
    [BULUNDU] Algoritma: Jump Search | İndeks: 85 | Zaman: 2026-05-01 01:48:00 | Toprak Nemi: %49.2 | Sıcaklık: 14.8 °C | Sulama: Kapalı
    Jump Search (m=32)    -> Adım:  25 | Geri Okuma: 1
    Jump Search (m=100)   -> Adım:  87 | Geri Okuma: 1
    Binary Search         -> Adım:  14 | Geri Okuma: 9

>>> SENARYO 3 (Bulunamayan Sorgu Davranışı): Çiftçi '2026-05-02 10:33:53' saatini soruyor
    [BULUNAMADI] Algoritma: Jump Search | Sorgu: 2026-05-02 10:33:53 | Neden: Sorgulanan saniyede tam ölçüm kaydı yok (örnekleme aralığı boşluğu). [Önceki kayıt: 2026-05-02 10:33:30 (%59.4) | Sonraki kayıt: 2026-05-02 10:34:30 (%59.3)]
    Jump Search  -> found=False, indeks=-1, neden=MISSING_INTERVAL_RECORD, adım=41, geri=1
    Binary Search-> found=False, indeks=-1, neden=MISSING_INTERVAL_RECORD, adım=13, geri=6
==============================================================================
```

### Uygulama Ekran Görüntüleri

![Demo Ekran Görüntüsü](results/figures/fig2_cli_demo_screenshot.png)

![Parametrik Sorgu ve Test Ekran Görüntüsü](results/figures/fig3_cli_query_test_screenshot.png)

---

## 7. Deneysel Performans Özeti ve Grafikler

### 7.1 Veri Boyutuna Göre Karşılaştırma (500 Ortak Sorgu, 7 Tekrar Medyan)

| Veri Boyutu ($N$) | Algoritma | 500 Sorgu Medyan Süre (±IQR) | Tekil Sorgu Süresi | Ort. Adım | Ort. Geri Okuma | Ek Bellek |
| --- | --- | --- | --- | --- | --- | --- |
| 1.000 | Jump Search (`m=31`) | 3.051 ms (±0.097) | 6.10 µs | 31.3 | 0.95 | 0.77 KB |
| 1.000 | Binary Search | 1.803 ms (±0.164) | 3.61 µs | 9.9 | 4.44 | 0.72 KB |
| 1.000 | Linear Search | 20.450 ms (±1.830) | 40.90 µs | 515.7 | 0.00 | 0.70 KB |
| 10.000 | Jump Search (`m=100`) | 8.024 ms (±0.288) | 16.05 µs | 97.4 | 0.95 | 0.77 KB |
| 10.000 | Binary Search | 2.169 ms (±0.133) | 4.34 µs | 13.4 | 5.87 | 0.72 KB |
| 10.000 | Linear Search | 199.905 ms (±2.992) | 399.81 µs | 5033.8 | 0.00 | 0.70 KB |
| 100.000 | Jump Search (`m=316`) | 21.833 ms (±1.458) | 43.67 µs | 299.1 | 0.95 | 0.88 KB |
| 100.000 | Binary Search | 2.570 ms (±0.465) | 5.14 µs | 16.7 | 7.48 | 0.72 KB |
| 100.000 | Linear Search | 2022.834 ms (±24.321) | 4045.67 µs | 50246.0 | 0.00 | 0.70 KB |
| 1.000.000 | Jump Search (`m=1000`) | 85.924 ms (±2.540) | 171.85 µs | 989.4 | 0.95 | 0.90 KB |
| 1.000.000 | Binary Search | 3.994 ms (±2.038) | 7.99 µs | 19.9 | 9.25 | 0.72 KB |

![Veri Boyutu Analizi](results/figures/fig4_dataset_size_comparison.png)

### 7.2 Blok Boyutu ($m$) Optimizasyonu ($N = 100.000$, $\sqrt{N} \approx 316$)

| Blok Boyutu ($m$) | Ort. Blok Sıçrama | Ort. Doğrusal Tarama | Deneysel Toplam Adım | Teorik $N/(2m)+m/2$ | Medyan Sorgu Süresi |
| --- | --- | --- | --- | --- | --- |
| 16 | 3183.7 | 8.4 | 3192.1 | 3133.0 | 632.22 µs |
| 32 | 1592.1 | 16.3 | 1608.4 | 1578.5 | 312.13 µs |
| 64 | 796.3 | 32.4 | 828.7 | 813.2 | 153.29 µs |
| 128 | 398.4 | 63.9 | 462.3 | 454.6 | 79.04 µs |
| 200 | 255.2 | 101.4 | 356.5 | 350.0 | 60.79 µs |
| **316 (≈√N)** | 161.7 | 159.7 | 321.4 | 316.2 | 48.81 µs |
| 500 | 102.4 | 253.4 | 355.8 | 350.0 | 48.80 µs |
| 1000 | 51.4 | 503.4 | 554.8 | 550.0 | 73.29 µs |
| 2000 | 26.0 | 1007.4 | 1033.4 | 1025.0 | 140.65 µs |
| 4000 | 13.2 | 1939.4 | 1952.6 | 2012.5 | 270.32 µs |
| 8000 | 6.9 | 3891.4 | 3898.3 | 4006.2 | 536.92 µs |
| 16000 | 3.7 | 7539.4 | 7543.1 | 8003.1 | 1045.55 µs |

![Blok Boyutu Optimizasyonu](results/figures/fig5_block_size_optimization.png)

![Sorgu Konumu ve SD Kart Maliyeti](results/figures/fig6_query_position_and_sd_cost.png)
