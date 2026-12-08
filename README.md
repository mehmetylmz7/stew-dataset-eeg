# STEW EEG Bilişsel İş Yükü Sınıflandırması (SVM ve LDA)

Bu proje, **STEW (Simultaneous Task EEG Workload)** veri seti üzerinde **katı biçimde katılımcıdan bağımsız (participant-independent) Train / Validation / Test** protokolüyle EEG tabanlı bilişsel iş yükü sınıflandırmasını gerçekleştirir. Amaç, bir grup katılımcının EEG kayıtlarıyla eğitilen **SVM (RBF)** ve **LDA (lsqr + shrinkage)** modellerinin, **hiç görmediği** katılımcıların EEG kayıtlarına ne ölçüde genelleşebildiğini tekrarlanabilir ve sızıntısız (leakage-free) biçimde ölçmektir.

---

## 1. STEW Veri Seti ve Yapısı

- **Kaynak:** Lim, W. L., Sourina, O., & Wang, L. P. (2018). *STEW: Simultaneous task EEG workload data set*. IEEE TNSRE, 26(11), 2106–2114.
- **Konum:** `STEW Dataset/` (orijinal dosyalar yalnızca okunur, hiçbir şekilde değiştirilmez).
- **Dosya incelemesinden doğrulanan gerçek yapı** (ayrıntılar: [dataset_inspection_report_tr.md](results/reports/dataset_inspection_report_tr.md)):
  - **48 katılımcı** (`sub01` – `sub48`), **96 geçerli EEG kaydı** (her katılımcı için 1 dinlenme `lo` ve 1 SIMKAP çoklu görev `hi` kaydı; eksik veya bozuk kayıt yok).
  - **14 EEG kanalı** (Emotiv EPOC dizilimi: `AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`).
  - **19200 örnek / kayıt**, **128 Hz** örnekleme frekansı → kayıt başına **150 saniye (2,5 dakika)**.
  - **Biçim:** Başlıksız, boşlukla ayrılmış bilimsel gösterimli sayısal metin dosyaları.
  - **Öznel puanlar (`ratings.txt`):** Başlıksız, virgülle ayrılmış 3 sütun (`katılımcı_id, puan_lo, puan_hi`; 1–9 ölçeği). **45 katılımcının** geçerli puanı vardır; **5, 24 ve 42** numaralı katılımcıların puanı yoktur (yapay puan atanmaz, Deney 2'den dışlanırlar).

---

## 2. Katılımcı Düzeyinde Train / Validation / Test Stratejisi

### Neden Katılımcıdan Bağımsız Değerlendirme Önemlidir?
Aynı katılımcının farklı zaman pencereleri birbirine yüksek oranda benzer (bireye özgü beyin ritimleri, elektrot empedansı, baş anatomisi). Pencereler rastgele bölündüğünde aynı katılımcı hem eğitim hem test kümesinde yer alır; model bilişsel iş yükünü değil **katılımcı kimliğini** ezberleyerek gerçekçi olmayan yüksek doğruluklar üretebilir. Katılımcıdan bağımsız ayrım, modelin gerçek dünyada **yeni bir kullanıcıya** genelleme yeteneğini doğrudan sınar.

### Uygulanan Ayrım Kuralları
- **Ayrım zamanı:** EEG pencereleri oluşturulmadan **önce**, yalnızca katılımcı ID'leri üzerinde yapılır.
- **Oran ve sayılar (seed = 42, SIMKAP puan grubuna göre katmanlı):**
  - **Train:** 34 katılımcı (%70,8) — `[1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 16, 18, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 38, 39, 41, 42, 45, 46, 47]`
  - **Validation:** 7 katılımcı (%14,6) — `[3, 10, 15, 17, 20, 37, 48]`
  - **Test:** 7 katılımcı (%14,6) — `[19, 21, 34, 36, 40, 43, 44]`
- **Katı izolasyon:** Her katılımcının `hi` ve `lo` kayıtlarının tamamı tek bir kümededir. Test katılımcıları eğitim, ölçekleyici (`StandardScaler`) uyumu, öznitelik kümesi seçimi veya hiperparametre optimizasyonunda **asla** kullanılmaz.
- **Otomatik sızıntı denetimleri:** `src/participant_split.py` ve `src/experiments.py` hem katılımcı hem pencere düzeyinde ayrıklık ve bütünlük `assert` kontrolleri uygular; denetim kayıtları `results/reports/*_leakage_audit.json` ve `results/reports/verification.json` dosyalarına yazılır.

---

## 3. EEG Ön İşleme ve Öznitelik Çıkarımı

### Ön İşleme (`src/preprocessing.py`)
1. Ham veride ortalama **~4333** düzeyinde büyük DC ofset ve 1 Hz altında toplam gücün **%77,1**'i tespit edildiğinden verinin önceden uygun şekilde filtrelenmediği doğrulanmıştır.
2. Her kayıt bağımsız olarak işlenir: kanal ortalaması çıkarılır ve **1–30 Hz, 4. derece Butterworth** band geçiren filtre sıfır fazlı (`scipy.signal.sosfiltfilt`) uygulanır (sabit katsayılı olduğundan katılımcılar arası sızıntı oluşturmaz).
3. Kayıtlar örtüşmeyen **4 saniyelik (512 örnek)** pencerelere bölünür:
   - Kayıt başına **37 tam pencere** (toplam **3552 pencere**).
   - Kayıt başına sondaki eksik **256 örnek (2,0 s)** atılır (toplam **24576 atılan örnek**).
4. Her pencere için `subject_id`, `condition`, `recording_id`, `window_index`, `rating` ve `split` meta verileri saklanır; `subject_id` ve `rating` hiçbir zaman model girdisi olarak kullanılmaz.

### Öznitelik Çıkarımı (`src/feature_extraction.py`)
- **Birincil öznitelik kümesi (`bandpower` — 56 öznitelik):**
  - Welch PSD (`nperseg=256`, `%50` örtüşme, 0,5 Hz çözünürlük).
  - 14 kanal × 4 frekans bandı: **Delta (1–4 Hz)**, **Theta (4–8 Hz)**, **Alpha (8–13 Hz)**, **Beta (13–30 Hz)**.
  - Trapez integrali ile hesaplanan mutlak bant güçlerine `log10(güç + 1e-12)` dönüşümü uygulanır.
- **Genişletilmiş öznitelik kümesi (`full` — 126 öznitelik):**
  - 56 bant gücüne ek olarak kanal başına 5 zaman/bilgi alanı özniteliği (14 × 5 = 70): standart sapma, log Hjorth aktivite (= log varyans), Hjorth mobilite, Hjorth karmaşıklık ve Shannon entropisi (32 kutulu genlik histogramı).
  - Filtre sonrası pencere ortalaması ~0 olduğundan ortalama özniteliği eklenmemiştir.

---

## 4. Deney Tasarımı

### Deney 1 — Koşul Sınıflandırması (`exp1_condition`)
- **Etiketler:** Dosya adından belirlenir (`lo = 0`, `hi = 1`).
- **Katılımcı sayıları:** 34 train / 7 validation / 7 test (tüm 48 katılımcı).
- Bu deney, öznel puanları değil yalnızca deneysel çalışma koşullarını sınıflandırır.

### Deney 2 — Öznel İş Yükü Puanı Sınıflandırması
- Puanı bulunmayan 3 katılımcı (`5, 24, 42` — üçü de train kümesinde) dışlanır; **31 train / 7 validation / 7 test** katılımcısıyla aynı katılımcı ayrımı korunur.
- **Deney 2a (`exp2a_rating_3class`):** 9'lu ölçek, Lim ve ark. (2018) sınırlarıyla 3 sınıfa ayrılır: **düşük (1–3)**, **orta (4–6)**, **yüksek (7–9)**. Her kayda kendi koşulunun öznel puanı atanır.
- **Deney 2b (`exp2b_rating_hi_binary`):** Deney 2a'daki koşul karışıklığını (confounding) ayırmak için yalnızca `hi` (SIMKAP) kayıtları alınır ve önceden belirlenen eşikle ikili sınıflandırma yapılır (**puan ≤ 6** vs **puan ≥ 7**).

---

## 5. Makine Öğrenmesi Modelleri ve Hiperparametre Seçimi

- **Model 1 — SVM:** `Pipeline([StandardScaler(), SVC(kernel="rbf", class_weight="balanced")])`
  - Arama uzayı: `C ∈ [0.01, 0.1, 1.0, 10.0, 100.0]`, `gamma ∈ ['scale', 0.001, 0.01, 0.1]`, öznitelik kümesi `∈ ['bandpower', 'full']` (40 aday).
- **Model 2 — LDA:** `Pipeline([StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=...)])`
  - Arama uzayı: `shrinkage ∈ ['auto', 0.01, 0.1, 0.3, 0.5, 0.7, 0.9]`, öznitelik kümesi `∈ ['bandpower', 'full']` (14 aday).
- **Seçim ve Nihai Değerlendirme Protokolü:**
  1. Her aday yalnızca **train** katılımcılarında eğitilir, yalnızca **validation** katılımcılarında değerlendirilir (`balanced_accuracy`, eşitlikte `macro F1`).
  2. Seçilen en iyi yapılandırma **train + validation** birleşiminde (`StandardScaler` sıfırdan bu birleşimde fit edilerek) yeniden eğitilir.
  3. Nihai model, hiç dokunulmamış **test** katılımcılarında tek seferde değerlendirilir; test sonuçlarına göre model değiştirilmez.

### Değerlendirme Metrikleri
Pencere düzeyinde (birincil) ve kayıt düzeyinde (pencere karar skorlarının ortalaması):
- **Accuracy**, **Balanced Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-score**, **ROC-AUC** (ikili ve çok sınıflı OvR), **Karışıklık Matrisi (Confusion Matrix)** ve sınıf bazında sınıflandırma raporları.

---

## 6. Özet Test Sonuçları (Pencere Düzeyi)

| Deney | Model | Seçilen Yapılandırma | Test Acc | Test Balanced Acc | Test Macro F1 | Test ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| **Deney 1** (`lo` vs `hi`) | SVM | `bandpower`, `C=10.0, gamma=0.001` | 0.757 | 0.757 | 0.756 | 0.835 |
| **Deney 1** (`lo` vs `hi`) | LDA | `bandpower`, `shrinkage='auto'` | 0.763 | 0.763 | 0.763 | 0.842 |
| **Deney 2a** (3 sınıf puan) | SVM | `bandpower`, `C=1.0, gamma=0.001` | 0.479 | 0.441 | 0.440 | 0.715 |
| **Deney 2a** (3 sınıf puan) | LDA | `bandpower`, `shrinkage=0.01` | 0.537 | 0.483 | 0.471 | 0.723 |
| **Deney 2b** (`hi` içi ikili puan) | SVM | `full`, `C=1.0, gamma=0.1` | 0.510 | 0.450 | 0.364 | 0.450 |
| **Deney 2b** (`hi` içi ikili puan) | LDA | `full`, `shrinkage=0.01` | 0.402 | 0.417 | 0.400 | 0.521 |

Ayrıntılı bilimsel analiz için bkz. [experiment_report_tr.md](results/reports/experiment_report_tr.md).

---

## 7. Proje Klasör Yapısı

```text
STEW_preworkout/
|-- STEW Dataset/              # Orijinal veri seti (değiştirilmez)
|-- src/
|   |-- config.py              # Merkezi yollar, sabitler ve hiperparametre ızgaraları
|   |-- data_loader.py         # EEG dosya keşfi, okuma ve bütünlük doğrulaması
|   |-- ratings_loader.py      # ratings.txt ayrıştırma ve katılımcı eşleştirme
|   |-- inspection.py          # Faz 1 veri seti incelemesi ve Türkçe inceleme raporu
|   |-- participant_split.py   # Katılımcı düzeyinde katmanlı ayrım ve sızıntı kontrolleri
|   |-- preprocessing.py       # 1-30 Hz Butterworth filtre ve 4 s pencereleme
|   |-- feature_extraction.py  # Welch PSD bant güçleri, Hjorth ve Shannon entropisi
|   |-- dataset_builder.py     # Pencere öznitelik matrisi ve meta veri oluşturma
|   |-- models.py              # SVM ve LDA sklearn Pipeline tanımları
|   |-- evaluation.py          # Pencere ve kayıt düzeyinde değerlendirme metrikleri
|   |-- experiments.py         # Validation seçimi, train+val yeniden eğitimi ve test
|   |-- visualization.py       # PSD, dağılım, CM, ROC, ızgara ve karşılaştırma grafikleri
|   |-- reporting.py           # Ayrım raporu, doğrulama ve Türkçe bilimsel rapor üretimi
|-- docs/
|   |-- discussion_tr.md       # Deney raporu tartışma bölümü
|   |-- conclusion_tr.md       # Deney raporu sonuç bölümü
|-- tests/
|   |-- test_pipeline.py       # 24 birim ve entegrasyon testi (pytest)
|-- results/
|   |-- splits/                # train/validation/test_subjects.txt ve split_config.json
|   |-- features/              # features_full.npz, window_metadata.csv, feature_names.txt
|   |-- tables/                # Tüm CSV sonuç, arama, dağılım ve sınıflandırma tabloları
|   |-- figures/               # Tüm PNG görseller (CM, ROC, karşılaştırma, PSD vb.)
|   |-- models/                # Kaydedilmiş nihai SVM ve LDA (.joblib) modelleri
|   |-- reports/               # Türkçe inceleme, ayrım ve bilimsel deney raporları + denetim JSON
|   |-- logs/                  # pipeline.log
|-- main.py                    # Uçtan uca deney çalıştırıcı
|-- requirements.txt           # Python bağımlılıkları
|-- README.md                  # Bu dosya
```

---

## 8. Kurulum ve Çalıştırma

### Bağımlılıkların Kurulumu
Python 3.10+ önerilir:

```bash
pip install -r requirements.txt
```

### Tüm Pipeline'ı Çalıştırma
```bash
python main.py
```
Bu komut sırasıyla veri incelemesini yapar, katılımcı ayrımını oluşturup kaydeder, ön işleme ve öznitelik çıkarımını çalıştırır, tüm deneylerde SVM ve LDA'yı eğitip değerlendirir, grafikleri/tabloları/modelleri kaydeder ve Türkçe raporları üretir.

### Testleri Çalıştırma
```bash
pytest -v
```

---

## 9. Çıktıların Kaydedildiği Konumlar

- **Katılımcı ayrımları:** `results/splits/train_subjects.txt`, `validation_subjects.txt`, `test_subjects.txt`, `split_config.json`
- **Öznitelikler ve meta veriler:** `results/features/features_full.npz`, `features_with_metadata.csv`, `window_metadata.csv`, `feature_names.txt`
- **Sayısal tablolar (CSV):** `results/tables/all_results_summary.csv`, `test_results.csv`, `validation_results.csv`, `*_validation_search.csv`, `*_classification_report.csv`, `participant_split_balance.csv`
- **Grafikler (PNG):** `results/figures/` (karışıklık matrisleri, ROC eğrileri, model karşılaştırma grafikleri, hiperparametre ızgaraları, katılımcı bazlı test başarımları, PSD ve puan dağılımı)
- **Eğitilmiş modeller:** `results/models/<deney>_<SVM|LDA>_final.joblib`
- **Türkçe raporlar ve sızıntı denetimi:**
  - `results/reports/dataset_inspection_report_tr.md`
  - `results/reports/participant_split_report_tr.md`
  - `results/reports/experiment_report_tr.md`
  - `results/reports/verification.json` ve `*_leakage_audit.json`
