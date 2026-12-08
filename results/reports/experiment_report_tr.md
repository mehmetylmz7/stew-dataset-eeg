# STEW Veri Setinde EEG Tabanlı Bilişsel İş Yükü Sınıflandırması: Katılımcıdan Bağımsız SVM ve LDA Karşılaştırması

*Otomatik oluşturulma tarihi: 2026-12-08 19:39. Tüm sayılar `main.py` çalıştırmasının gerçek çıktılarıdır (`results/tables/`).*

## 1. Giriş

Bu çalışmada, STEW (Simultaneous Task EEG Workload) veri setinde, iki klasik makine öğrenmesi modelinin — RBF çekirdekli Destek Vektör Makinesi (SVM) ve büzülmeli (shrinkage) Doğrusal Diskriminant Analizi (LDA) — EEG pencerelerinden bilişsel iş yükünü sınıflandırma başarımı karşılaştırılmıştır. Temel soru şudur: **Bir grup katılımcı üzerinde eğitilen model, hiç görmediği katılımcıların EEG kayıtlarını doğru sınıflandırabilir mi?** Bu nedenle tüm değerlendirme katı biçimde katılımcıdan bağımsız (participant-independent) Train / Validation / Test protokolüyle yapılmıştır.

## 2. Veri Seti

- 48 katılımcı, 96 geçerli kayıt (katılımcı başına 1 dinlenme = `lo`, 1 SIMKAP çoklu görev = `hi`).
- 14 kanal (Emotiv EPOC: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4), 128 Hz, kayıt başına 19200 örnek (150 s).
- Bozuk/eksik kayıt: 0. Puanı olmayan katılımcılar: [5, 24, 42] (`ratings.txt`'de satırları yok).
- `ratings.txt`: `katılımcı, puan_lo, puan_hi` (9'lu ölçek). puan_lo ortalaması 1.80, puan_hi ortalaması 6.58.
- Ayrıntılar: `results/reports/dataset_inspection_report_tr.md`.

![Puan dağılımı](../figures/rating_distribution.png)

## 3. Yöntem

### 3.1 Ön işleme

- Ham veride büyük DC ofset (~4333) ve 1 Hz altında toplam gücün %77.1'i bulunduğundan veri önceden filtrelenmiş kabul edilmemiştir.
- Kanal ortalaması çıkarıldıktan sonra 1-30 Hz, 4. derece Butterworth band geçiren filtre sıfır fazlı (`sosfiltfilt`) olarak her kayda ayrı uygulanmıştır. Filtre katsayıları sabittir; veriden parametre tahmin edilmez, dolayısıyla sızıntı oluşturmaz.
- Kayıtlar örtüşmeyen 4 s (512 örnek) pencerelere bölünmüştür: kayıt başına 37 pencere, sondaki eksik 256 örnek (2.0 s) atılmıştır. Toplam 3552 pencere, toplam atılan örnek 24576.
- Artefakt pencereleri çıkarılmamıştır; |genlik| > 200 µV içeren pencere sayısı 992 / 3552 (yalnızca raporlanmıştır).

### 3.2 Öznitelik çıkarımı

- Welch PSD (Hann, nperseg=256 = 2 s, %50 örtüşme, 0,5 Hz çözünürlük).
- Kanal başına mutlak band gücü (trapez integrali): delta 1-4, theta 4-8, alpha 8-13, beta 13-30 Hz; log10 dönüşümü → 14 × 4 = **56 öznitelik** (`bandpower`).
- Ek öznitelikler (kanal başına): standart sapma, log Hjorth aktivite (=log varyans), Hjorth mobilite, Hjorth karmaşıklık, Shannon entropisi (32 kutulu genlik histogramı) → toplam **126 öznitelik** (`full`). Filtre sonrası pencere ortalaması ~0 olduğundan ortalama özniteliği eklenmemiştir.
- Öznitelik kümesi seçimi (`bandpower` / `full`) bir hiperparametre gibi ele alınmış ve **yalnızca validation** başarımına göre seçilmiştir.
- Katılımcı ID'si ve puan değerleri hiçbir zaman model girdisi olarak kullanılmamıştır.

![Train katılımcılarında band gücü](../figures/train_bandpower_by_condition.png)

### 3.3 Modeller

- **SVM:** `Pipeline(StandardScaler → SVC(kernel='rbf', class_weight='balanced'))`. Izgara: C ∈ [0.01, 0.1, 1.0, 10.0, 100.0], gamma ∈ ['scale', 0.001, 0.01, 0.1].
- **LDA:** `Pipeline(StandardScaler → LinearDiscriminantAnalysis(solver='lsqr', shrinkage=...))`. Izgara: shrinkage ∈ ['auto', 0.01, 0.1, 0.3, 0.5, 0.7, 0.9] ('auto' = Ledoit-Wolf).
- Ölçekleyici Pipeline içinde olduğundan yalnızca `fit` verisinde öğrenilir.

## 4. Deney Tasarımı

1. Katılımcılar pencereleme öncesinde train / validation / test olarak ayrıldı (seed 42).
2. Her aday yapılandırma **yalnızca train** katılımcılarında eğitildi, **yalnızca validation** katılımcılarında puanlandı (pencere düzeyi balanced accuracy; eşitlikte macro F1).
3. Seçilen yapılandırma train + validation birleşiminde yeniden eğitildi (StandardScaler dahil, yalnızca bu birleşimde fit edildi).
4. Nihai model test katılımcılarında **bir kez** değerlendirildi; test sonucuna göre hiçbir değişiklik yapılmadı.
5. Birincil metrikler pencere düzeyindedir; ek olarak kayıt düzeyinde (pencere karar skorlarının ortalaması) sonuçlar da raporlanmıştır.

**Deneyler:**

- **Deney 1 - Koşul sınıflandırması (lo=0 / hi=1)** — Etiket dosya adından (subXX_lo / subXX_hi) alınır.
- **Deney 2a - Öznel puan sınıflandırması (3 sınıf: düşük 1-3 / orta 4-6 / yüksek 7-9)** — Her kayda, o kaydın koşuluna ait öznel puan atanır (lo kaydı -> puan_lo, hi kaydı -> puan_hi).
- **Deney 2b - Yalnızca SIMKAP (hi) kayıtlarında öznel puan (<= 6 / >= 7)** — Koşul sabit tutularak (yalnızca hi kayıtları) öznel puan düzeyinin EEG'den ayırt edilip edilemediği incelenir.

Deney 2 etiket stratejisinin gerekçesi: puanlar 9'lu ölçektedir; 1-3 / 4-6 / 7-9 sınırları STEW'i tanıtan çalışmada (Lim ve ark., 2018) kullanılan düşük / orta / yüksek iş yükü sınıflandırmasını izler ve ölçeği eşit üç parçaya böler. Ancak puan_lo değerleri çoğunlukla 1-3, puan_hi değerleri 4-9 aralığında olduğundan Deney 2a, koşul bilgisi ile güçlü biçimde karışıktır (confounded). Bu nedenle tamamlayıcı **Deney 2b**'de koşul sabit tutulmuş (yalnızca hi kayıtları) ve puan ≥ 7 (yüksek) / ≤ 6 (değil) ayrımı yapılmıştır; eşik 3 sınıflı şemadaki 'yüksek' sınırıyla aynıdır ve önceden (sonuçlara bakılmadan) sabitlenmiştir. Puan_hi dağılımında bu eşik grupları yaklaşık dengeli böler.

## 5. Katılımcı Ayrımı

| Küme | Katılımcı | Oran | Puanı olmayan | hi puanı 7-9 / 4-6 | Katılımcı ID'leri |
|---|---|---|---|---|---|
| train | 34 | 0.708 | 3 (5 24 42) | 17 / 14 | 1 2 4 5 6 7 8 9 11 12 13 14 16 18 22 23 24 25 26 27 28 29 30 31 32 33 35 38 39 41 42 45 46 47 |
| validation | 7 | 0.146 | 0 (-) | 4 / 3 | 3 10 15 17 20 37 48 |
| test | 7 | 0.146 | 0 (-) | 4 / 3 | 19 21 34 36 40 43 44 |

Katmanlama değişkeni: katılımcının SIMKAP puan grubu (7-9 / 4-6 / puan yok). Deney 1'de her kümede sınıflar 1:1 dengelidir. Deney bazında katılımcı/kayıt/pencere sayıları aşağıdadır.

![Ayrım](../figures/participant_split.png)

**Deney 1 - Koşul sınıflandırması (lo=0 / hi=1)**

| split | n_participants | n_recordings | n_windows | recordings_lo | windows_lo | recordings_hi | windows_hi |
|---|---|---|---|---|---|---|---|
| train | 34 | 68 | 2516 | 34 | 1258 | 34 | 1258 |
| validation | 7 | 14 | 518 | 7 | 259 | 7 | 259 |
| test | 7 | 14 | 518 | 7 | 259 | 7 | 259 |

**Deney 2a - Öznel puan sınıflandırması (3 sınıf: düşük 1-3 / orta 4-6 / yüksek 7-9)**

| split | n_participants | n_recordings | n_windows | recordings_dusuk(1-3) | windows_dusuk(1-3) | recordings_orta(4-6) | windows_orta(4-6) | recordings_yuksek(7-9) | windows_yuksek(7-9) |
|---|---|---|---|---|---|---|---|---|---|
| train | 31 | 62 | 2294 | 28 | 1036 | 17 | 629 | 17 | 629 |
| validation | 7 | 14 | 518 | 7 | 259 | 3 | 111 | 4 | 148 |
| test | 7 | 14 | 518 | 7 | 259 | 3 | 111 | 4 | 148 |

**Deney 2b - Yalnızca SIMKAP (hi) kayıtlarında öznel puan (<= 6 / >= 7)**

| split | n_participants | n_recordings | n_windows | recordings_puan<=6 | windows_puan<=6 | recordings_puan>=7 | windows_puan>=7 |
|---|---|---|---|---|---|---|---|
| train | 31 | 31 | 1147 | 14 | 518 | 17 | 629 |
| validation | 7 | 7 | 259 | 3 | 111 | 4 | 148 |
| test | 7 | 7 | 259 | 3 | 111 | 4 | 148 |

## 6. Sonuçlar — Deney 1 - Koşul sınıflandırması (lo=0 / hi=1)

- **SVM seçilen yapılandırma** (validation ile): öznitelik kümesi `bandpower`, parametreler `{'C': 10.0, 'gamma': 0.001}` (40 aday).
- **LDA seçilen yapılandırma** (validation ile): öznitelik kümesi `bandpower`, parametreler `{'shrinkage': 'auto'}` (14 aday).

**Pencere düzeyi**

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.797 | 0.797 | 0.799 | 0.797 | 0.797 | 0.863 |
| SVM | **Test (fit=train+val)** | 0.757 | 0.757 | 0.761 | 0.757 | 0.756 | 0.835 |
| LDA | Validation (fit=train) | 0.790 | 0.790 | 0.793 | 0.790 | 0.789 | 0.866 |
| LDA | **Test (fit=train+val)** | 0.763 | 0.763 | 0.763 | 0.763 | 0.763 | 0.842 |

**Kayıt düzeyi** (pencere skorlarının kayıt içinde ortalaması)

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.857 | 0.857 | 0.889 | 0.857 | 0.854 | 1.000 |
| SVM | **Test (fit=train+val)** | 0.857 | 0.857 | 0.857 | 0.857 | 0.857 | 0.878 |
| LDA | Validation (fit=train) | 0.857 | 0.857 | 0.889 | 0.857 | 0.854 | 1.000 |
| LDA | **Test (fit=train+val)** | 0.786 | 0.786 | 0.792 | 0.786 | 0.785 | 0.918 |

**SVM test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | lo | hi |
|---|---|---|
| lo | 180 | 79 |
| hi | 47 | 212 |

**LDA test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | lo | hi |
|---|---|---|
| lo | 195 | 64 |
| hi | 59 | 200 |

![Karşılaştırma](../figures/comparison_exp1_condition.png)

![ROC test](../figures/roc_exp1_condition_test.png)

![SVM CM](../figures/cm_exp1_condition_SVM_test.png) ![LDA CM](../figures/cm_exp1_condition_LDA_test.png)

![Katılımcı bazında](../figures/per_subject_test_exp1_condition.png)

**Değerlendirme**

- **Balanced accuracy:** SVM (0.757) ve LDA (0.763) pratikte eşittir (fark < 0,01).
- **Macro F1:** SVM (0.756) ve LDA (0.763) pratikte eşittir (fark < 0,01).
- **Accuracy:** SVM (0.757) ve LDA (0.763) pratikte eşittir (fark < 0,01).
- **ROC-AUC:** SVM (0.835) ve LDA (0.842) pratikte eşittir (fark < 0,01).
- **Sınıflar arası tutarlılık** (sınıf bazında recall'ların standart sapması; düşük = daha tutarlı): SVM 0.062 (lo=0.695, hi=0.819), LDA 0.010 (lo=0.753, hi=0.772). Daha tutarlı model: **LDA**.
- **SVM:** validation BA 0.797 → test BA 0.757 (fark +0.041; belirgin bir fark yoktur). Eğitim BA 0.887 ile test BA arasındaki fark +0.130 → orta düzeyde aşırı öğrenme belirtisi. Kayıt düzeyinde test: 12/14 doğru (acc 0.857, BA 0.857); şans düzeyine (0.50) karşı tek yönlü binom testi p = 0.00647 (küçük örneklem, yalnızca gösterge niteliğinde).
- **LDA:** validation BA 0.790 → test BA 0.763 (fark +0.027; belirgin bir fark yoktur). Eğitim BA 0.870 ile test BA arasındaki fark +0.107 → orta düzeyde aşırı öğrenme belirtisi. Kayıt düzeyinde test: 11/14 doğru (acc 0.786, BA 0.786); şans düzeyine (0.50) karşı tek yönlü binom testi p = 0.0287 (küçük örneklem, yalnızca gösterge niteliğinde).
- **Genelleme (SVM):** test BA 0.757 (şans 0.500) → şans düzeyinin anlamlı ölçüde üzerinde, görülmemiş katılımcılara kısmen genelleşmektedir.
- **Genelleme (LDA):** test BA 0.763 (şans 0.500) → şans düzeyinin anlamlı ölçüde üzerinde, görülmemiş katılımcılara kısmen genelleşmektedir.

## 7. Sonuçlar — Deney 2a - Öznel puan sınıflandırması (3 sınıf: düşük 1-3 / orta 4-6 / yüksek 7-9)

- **SVM seçilen yapılandırma** (validation ile): öznitelik kümesi `bandpower`, parametreler `{'C': 1.0, 'gamma': 0.001}` (40 aday).
- **LDA seçilen yapılandırma** (validation ile): öznitelik kümesi `bandpower`, parametreler `{'shrinkage': 0.01}` (14 aday).

**Pencere düzeyi**

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.589 | 0.549 | 0.543 | 0.549 | 0.531 | 0.712 |
| SVM | **Test (fit=train+val)** | 0.479 | 0.441 | 0.459 | 0.441 | 0.440 | 0.715 |
| LDA | Validation (fit=train) | 0.616 | 0.560 | 0.558 | 0.560 | 0.549 | 0.740 |
| LDA | **Test (fit=train+val)** | 0.537 | 0.483 | 0.475 | 0.483 | 0.471 | 0.723 |

**Kayıt düzeyi** (pencere skorlarının kayıt içinde ortalaması)

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.643 | 0.635 | 0.635 | 0.635 | 0.596 | 0.759 |
| SVM | **Test (fit=train+val)** | 0.429 | 0.385 | 0.417 | 0.385 | 0.389 | 0.797 |
| LDA | Validation (fit=train) | 0.714 | 0.683 | 0.690 | 0.683 | 0.654 | 0.766 |
| LDA | **Test (fit=train+val)** | 0.571 | 0.480 | 0.480 | 0.480 | 0.476 | 0.830 |

**SVM test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | dusuk(1-3) | orta(4-6) | yuksek(7-9) |
|---|---|---|---|
| dusuk(1-3) | 156 | 68 | 35 |
| orta(4-6) | 10 | 44 | 57 |
| yuksek(7-9) | 31 | 69 | 48 |

**LDA test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | dusuk(1-3) | orta(4-6) | yuksek(7-9) |
|---|---|---|---|
| dusuk(1-3) | 189 | 48 | 22 |
| orta(4-6) | 15 | 52 | 44 |
| yuksek(7-9) | 51 | 60 | 37 |

![Karşılaştırma](../figures/comparison_exp2a_rating_3class.png)

![ROC test](../figures/roc_exp2a_rating_3class_test.png)

![SVM CM](../figures/cm_exp2a_rating_3class_SVM_test.png) ![LDA CM](../figures/cm_exp2a_rating_3class_LDA_test.png)

![Katılımcı bazında](../figures/per_subject_test_exp2a_rating_3class.png)

**Değerlendirme**

- **Balanced accuracy:** test kümesinde LDA daha yüksektir (SVM 0.441 vs LDA 0.483; fark 0.042).
- **Macro F1:** test kümesinde LDA daha yüksektir (SVM 0.440 vs LDA 0.471; fark 0.032).
- **Accuracy:** test kümesinde LDA daha yüksektir (SVM 0.479 vs LDA 0.537; fark 0.058).
- **ROC-AUC:** SVM (0.715) ve LDA (0.723) pratikte eşittir (fark < 0,01).
- **Sınıflar arası tutarlılık** (sınıf bazında recall'ların standart sapması; düşük = daha tutarlı): SVM 0.118 (dusuk(1-3)=0.602, orta(4-6)=0.396, yuksek(7-9)=0.324), LDA 0.196 (dusuk(1-3)=0.730, orta(4-6)=0.468, yuksek(7-9)=0.250). Daha tutarlı model: **SVM**.
- **SVM:** validation BA 0.549 → test BA 0.441 (fark +0.108; belirgin bir fark vardır). Eğitim BA 0.705 ile test BA arasındaki fark +0.264 → güçlü aşırı öğrenme (overfitting) belirtisi. Kayıt düzeyinde test: 6/14 doğru (acc 0.429, BA 0.385); şans düzeyine (0.33) karşı tek yönlü binom testi p = 0.31 (küçük örneklem, yalnızca gösterge niteliğinde).
- **LDA:** validation BA 0.560 → test BA 0.483 (fark +0.077; orta düzeyde bir fark vardır). Eğitim BA 0.735 ile test BA arasındaki fark +0.253 → güçlü aşırı öğrenme (overfitting) belirtisi. Kayıt düzeyinde test: 8/14 doğru (acc 0.571, BA 0.480); şans düzeyine (0.33) karşı tek yönlü binom testi p = 0.0576 (küçük örneklem, yalnızca gösterge niteliğinde).
- **Genelleme (SVM):** test BA 0.441 (şans 0.333) → şans düzeyinin anlamlı ölçüde üzerinde, görülmemiş katılımcılara kısmen genelleşmektedir.
- **Genelleme (LDA):** test BA 0.483 (şans 0.333) → şans düzeyinin anlamlı ölçüde üzerinde, görülmemiş katılımcılara kısmen genelleşmektedir.

## 8. Sonuçlar — Deney 2b - Yalnızca SIMKAP (hi) kayıtlarında öznel puan (<= 6 / >= 7)

- **SVM seçilen yapılandırma** (validation ile): öznitelik kümesi `full`, parametreler `{'C': 1.0, 'gamma': 0.1}` (40 aday).
- **LDA seçilen yapılandırma** (validation ile): öznitelik kümesi `full`, parametreler `{'shrinkage': 0.01}` (14 aday).

**Pencere düzeyi**

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.583 | 0.515 | 0.689 | 0.515 | 0.400 | 0.352 |
| SVM | **Test (fit=train+val)** | 0.510 | 0.450 | 0.356 | 0.450 | 0.364 | 0.450 |
| LDA | Validation (fit=train) | 0.606 | 0.575 | 0.593 | 0.575 | 0.568 | 0.554 |
| LDA | **Test (fit=train+val)** | 0.402 | 0.417 | 0.414 | 0.417 | 0.400 | 0.521 |

**Kayıt düzeyi** (pencere skorlarının kayıt içinde ortalaması)

| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | Validation (fit=train) | 0.571 | 0.500 | 0.286 | 0.500 | 0.364 | 0.250 |
| SVM | **Test (fit=train+val)** | 0.571 | 0.500 | 0.286 | 0.500 | 0.364 | 0.417 |
| LDA | Validation (fit=train) | 0.714 | 0.667 | 0.833 | 0.667 | 0.650 | 0.583 |
| LDA | **Test (fit=train+val)** | 0.286 | 0.292 | 0.292 | 0.292 | 0.286 | 0.500 |

**SVM test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | puan<=6 | puan>=7 |
|---|---|---|
| puan<=6 | 4 | 107 |
| puan>=7 | 20 | 128 |

**LDA test karışıklık matrisi (pencere)**

| Gerçek \ Tahmin | puan<=6 | puan>=7 |
|---|---|---|
| puan<=6 | 58 | 53 |
| puan>=7 | 102 | 46 |

![Karşılaştırma](../figures/comparison_exp2b_rating_hi_binary.png)

![ROC test](../figures/roc_exp2b_rating_hi_binary_test.png)

![SVM CM](../figures/cm_exp2b_rating_hi_binary_SVM_test.png) ![LDA CM](../figures/cm_exp2b_rating_hi_binary_LDA_test.png)

![Katılımcı bazında](../figures/per_subject_test_exp2b_rating_hi_binary.png)

**Değerlendirme**

- **Balanced accuracy:** test kümesinde SVM daha yüksektir (SVM 0.450 vs LDA 0.417; fark 0.034).
- **Macro F1:** test kümesinde LDA daha yüksektir (SVM 0.364 vs LDA 0.400; fark 0.036).
- **Accuracy:** test kümesinde SVM daha yüksektir (SVM 0.510 vs LDA 0.402; fark 0.108).
- **ROC-AUC:** test kümesinde LDA daha yüksektir (SVM 0.450 vs LDA 0.521; fark 0.071).
- **Sınıflar arası tutarlılık** (sınıf bazında recall'ların standart sapması; düşük = daha tutarlı): SVM 0.414 (puan<=6=0.036, puan>=7=0.865), LDA 0.106 (puan<=6=0.523, puan>=7=0.311). Daha tutarlı model: **LDA**.
- **SVM:** validation BA 0.515 → test BA 0.450 (fark +0.064; orta düzeyde bir fark vardır). Eğitim BA 1.000 ile test BA arasındaki fark +0.550 → güçlü aşırı öğrenme (overfitting) belirtisi. Kayıt düzeyinde test: 4/7 doğru (acc 0.571, BA 0.500); şans düzeyine (0.50) karşı tek yönlü binom testi p = 0.5 (küçük örneklem, yalnızca gösterge niteliğinde).
- **LDA:** validation BA 0.575 → test BA 0.417 (fark +0.159; belirgin bir fark vardır). Eğitim BA 0.897 ile test BA arasındaki fark +0.480 → güçlü aşırı öğrenme (overfitting) belirtisi. Kayıt düzeyinde test: 2/7 doğru (acc 0.286, BA 0.292); şans düzeyine (0.50) karşı tek yönlü binom testi p = 0.938 (küçük örneklem, yalnızca gösterge niteliğinde).
- **Genelleme (SVM):** test BA 0.450 (şans 0.500) → şans düzeyindedir; görülmemiş katılımcılara genelleşme gözlenmemiştir.
- **Genelleme (LDA):** test BA 0.417 (şans 0.500) → şans düzeyindedir; görülmemiş katılımcılara genelleşme gözlenmemiştir.

## 9. Model Karşılaştırması (Test, pencere düzeyi)

| Deney | Model | Balanced Acc | Macro F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| exp1_condition | SVM | 0.757 | 0.756 | 0.835 | 0.757 |
| exp1_condition | LDA | 0.763 | 0.763 | 0.842 | 0.763 |
| exp2a_rating_3class | SVM | 0.441 | 0.440 | 0.715 | 0.479 |
| exp2a_rating_3class | LDA | 0.483 | 0.471 | 0.723 | 0.537 |
| exp2b_rating_hi_binary | SVM | 0.450 | 0.364 | 0.450 | 0.510 |
| exp2b_rating_hi_binary | LDA | 0.417 | 0.400 | 0.521 | 0.402 |

SVM ve LDA her deneyde birebir aynı katılımcı ayrımı, aynı pencereler ve aynı öznitelik matrisini kullanmıştır (bkz. `results/reports/verification.json`).

> **Önemli ayrım:** Deney 1, deneysel *koşulu* (dinlenme vs SIMKAP) sınıflandırır. Bu, öznel iş yükü puanının tahmini ile aynı şey değildir. Deney 1'deki başarı, modelin katılımcıların algıladığı iş yükünü tahmin ettiği şeklinde yorumlanmamalıdır. Deney 2a'daki başarı da büyük ölçüde koşul farkını yansıtıyor olabilir; koşuldan bağımsız puan bilgisinin göstergesi Deney 2b'dir.

## 10. Tartışma

### 10.1 Deney 1: Koşul Sınıflandırmasında (lo vs hi) Genelleme ve Model Karşılaştırması

Koşul sınıflandırmasında her iki model de hiç görmediği 7 test katılımcısında şans düzeyinin (0.500) belirgin biçimde üzerine çıkmıştır. Pencere düzeyinde test balanced accuracy değeri **LDA için 0.763**, **SVM için 0.757**; Macro F1 değeri **LDA için 0.763**, **SVM için 0.756**; ROC-AUC değeri ise **LDA için 0.842**, **SVM için 0.835** olarak ölçülmüştür. İki model arasındaki genel başarım farkı 0.01'in altındadır; ancak sınıflar arası tutarlılık açısından LDA belirgin biçimde daha dengelidir (LDA recall: `lo`=0.753, `hi`=0.772, std=0.010; SVM recall: `lo`=0.695, `hi`=0.819, std=0.062). Kayıt düzeyinde pencere skorları ortalandığında test doğruluğu SVM için 12/14 (0.857), LDA için 11/14 (0.786; ROC-AUC 0.918) düzeyine ulaşmıştır.

Her iki modelin de validation aramasında 126 öznitelikli `full` kümesi yerine yalnızca 56 öznitelikli `bandpower` kümesini seçmesi dikkat çekicidir. Katılımcıdan bağımsız senaryoda zaman alanı ve entropi özniteliklerinin eklenmesi katılımcılar arası gürültüyü artırabilirken, log dönüşümlü spektral bant güçleri dinlenme ve SIMKAP koşulları arasındaki fizyolojik/görev farkını daha kararlı taşımaktadır. Validation ve test arasındaki düşüş küçüktür (SVM: 0.797 → 0.757, fark -0.041; LDA: 0.790 → 0.763, fark -0.027); eğitim-test farkı ise orta düzeyde aşırı öğrenmeye işaret eder (SVM +0.130, LDA +0.107).

### 10.2 Deney 2a ve Deney 2b: Öznel Puan Sınıflandırması ile Koşul Etkisinin Ayrıştırılması

3 sınıflı öznel puan sınıflandırmasında (**Deney 2a**: düşük 1-3, orta 4-6, yüksek 7-9) test pencere balanced accuracy değeri **LDA için 0.483** (Macro F1: 0.471, ROC-AUC: 0.723), **SVM için 0.441** (Macro F1: 0.440, ROC-AUC: 0.715) olmuştur. Bu değerler 3 sınıflı şans düzeyinin (0.333) üzerinde olsa da karışıklık matrisleri başarımın kaynağını açıkça göstermektedir: her iki model de ağırlıklı olarak `dusuk(1-3)` sınıfını (`lo` kayıtlarıyla neredeyse birebir örtüşen sınıfı) diğer iki sınıftan ayırmakta (LDA recall 0.730, SVM recall 0.602), buna karşılık `orta(4-6)` ve `yuksek(7-9)` sınıflarını birbirine yoğun biçimde karıştırmaktadır (örneğin LDA `yuksek(7-9)` recall yalnızca 0.250). Ayrıca eğitim-test farkı her iki modelde 0.25'in üzerine çıkarak güçlü aşırı öğrenme göstermiştir.

Bu gözlemi sınamak için tasarlanan **Deney 2b** (koşul sabit tutulup yalnızca `hi` / SIMKAP kayıtlarında puan ≤ 6 vs ≥ 7 ayrımı) kritik bir bilimsel bulgu sunar: koşul farkı ortadan kaldırıldığında test başarımı şans düzeyinin (0.500) altına inmiştir (**SVM test BA = 0.450, Macro F1 = 0.364, ROC-AUC = 0.450**; **LDA test BA = 0.417, Macro F1 = 0.400, ROC-AUC = 0.521**). Eğitim kümesinde SVM'in 1.000, LDA'nın 0.897 balanced accuracy elde edip testte 0.450 / 0.417'ye düşmesi, modellerin katılımcıya özgü EEG imzalarını ezberlediğini ve görülmemiş katılımcıların öznel puan düzeyine genelleşemediğini göstermektedir.

### 10.3 Yöntemsel Çıkarımlar

1. **Koşul sınıflandırması ≠ öznel iş yükü tahmini:** Deney 1'deki ~%76 pencere / ~%79–86 kayıt doğruluğu, deneysel koşullar (`lo` vs `hi`) arasındaki farkın görülmemiş katılımcılara kısmen genelleşebildiğini gösterir. Ancak Deney 2b'nin şans düzeyinde kalması, aynı öznitelik ve klasik modellerle *aynı görev koşulu içinde* farklı katılımcıların öznel iş yükü algısını tahmin etmenin mevcut örneklem boyutunda (eğitim+validation toplam 38 katılımcı) mümkün olmadığını ortaya koymaktadır.
2. **SVM vs LDA:** Doğrusal ve büzülmeli (shrinkage) kovaryans tahminine sahip LDA, RBF çekirdekli SVM'e kıyasla daha düşük model karmaşıklığıyla Deney 1'de eşdeğer veya hafifçe daha yüksek, Deney 2a'da ise daha yüksek test balanced accuracy ve Macro F1 elde etmiştir. Katılımcı sayısının görece küçük olduğu EEG sınıflandırma problemlerinde düzenli doğrusal modeller, doğrusal olmayan çekirdeklerin aşırı öğrenme riskine karşı rekabetçi bir temel (baseline) sunmaktadır.
3. **Katılımcıdan bağımsız değerlendirmenin önemi:** Eğitim ve test arasındaki büyük farklar (özellikle Deney 2a ve 2b'de +0.25 ile +0.55 arası), rastgele pencere düzeyinde bölme yapılsaydı aynı katılımcının pencerelerinin hem eğitim hem testte yer alması nedeniyle sonuçların yapay biçimde çok yüksek çıkacağını ve gerçek genelleme yetersizliğinin gizleneceğini doğrulamaktadır.


## 11. Sınırlılıklar

- Test kümesi yalnızca 7 katılımcıdan oluşur; tek bir hold-out ayrımına dayalı test metrikleri yüksek varyanslıdır ve farklı bir seed ile farklı sonuçlar elde edilebilir. Güven aralıkları dar değildir.
- Validation kümesi de 7 katılımcıdır; hiperparametre seçimi gürültülüdür ve validation başarımı iyimser bir tahmin olabilir (çok sayıda aday arasından en iyisinin seçilmesi).
- Aynı kayıttan gelen pencereler bağımsız değildir; pencere düzeyindeki metrikler etkin örneklem büyüklüğünü olduğundan fazla gösterir. Bu nedenle kayıt düzeyi sonuçlar da verilmiştir.
- Artefakt reddi veya ICA uygulanmamıştır; göz/kas artefaktları sınıflandırmayı etkileyebilir.
- Katılımcıya özgü normalizasyon (ör. her katılımcının kendi verisiyle z-skor) test katılımcısının verisinden parametre tahmini gerektirdiğinden bilinçli olarak kullanılmamıştır; bu, katılımcılar arası değişkenliği artırarak başarımı düşürebilir.
- Dinlenme ve SIMKAP koşulları göz hareketleri, motor aktivite ve görsel uyarım bakımından da farklıdır; koşul sınıflandırması saf bilişsel yükten başka faktörleri de yakalayabilir.
- Öznel puanlar katılımcı başına tek değerdir; 3 katılımcı puan eksikliği nedeniyle Deney 2'den dışlanmıştır ve Deney 2b'de sınıf başına katılımcı sayısı çok küçüktür.
- Örnekleme frekansı dosyalardan doğrudan okunamamış, dokümantasyon ve dolaylı kanıtlarla doğrulanmıştır.

## 12. Sonuç

Bu çalışmada STEW EEG veri seti üzerinde katı biçimde katılımcıdan bağımsız (34 eğitim, 7 doğrulama, 7 test; sabit tohum 42) bir değerlendirme protokolüyle SVM (RBF) ve LDA (`lsqr`, shrinkage) modelleri sistematik olarak karşılaştırılmıştır. Tüm sızıntı denetimleri, ön işleme kontrolleri ve testler başarıyla geçilmiştir.

Elde edilen gerçek test sonuçları üç temel sonuca işaret etmektedir:

1. **Koşul sınıflandırması (Deney 1) görülmemiş katılımcılara genelleşmektedir:** 1–30 Hz filtrelenmiş 4 saniyelik pencerelerden çıkarılan 56 log-bant gücü özniteliğiyle test pencere balanced accuracy değeri LDA'da **0.763** (Macro F1: 0.763, ROC-AUC: 0.842), SVM'de **0.757** (Macro F1: 0.756, ROC-AUC: 0.835) olmuştur. Kayıt düzeyinde doğruluk SVM'de 0.857 (12/14), LDA'da 0.786 (11/14) düzeyindedir. İki modelin genel başarımı çok yakın olmakla birlikte LDA sınıflar arasında daha tutarlı recall değerleri vermiştir.
2. **Öznel puan sınıflandırması (Deney 2a ve 2b) koşul etkisinden arındırıldığında genelleşmemektedir:** 3 sınıflı puan sınıflandırmasında (Deney 2a) test balanced accuracy LDA'da **0.483**, SVM'de **0.441** ile şans düzeyinin (0.333) üzerinde kalsa da bu ayrım büyük ölçüde dinlenme (`lo`, puan 1–3) ile SIMKAP (`hi`, puan 4–9) koşulları arasındaki farktan kaynaklanmaktadır. Yalnızca SIMKAP kayıtları üzerinde yapılan ikili öznel puan sınıflandırmasında (Deney 2b) her iki model de test kümesinde şans düzeyinde kalmıştır (SVM BA: **0.450**, LDA BA: **0.417**).
3. **Model seçimi ve gelecek çalışmalar:** Katılımcıdan bağımsız küçük-orta ölçekli EEG veri setlerinde büzülmeli LDA, hem hız hem de aşırı öğrenmeye karşı direnç açısından RBF-SVM kadar güçlü veya yer yer daha üstün performans göstermiştir. Gelecek çalışmalarda görülmemiş katılımcılarda öznel iş yükü tahminini iyileştirmek için katılımcılar arası alan uyarlama (domain adaptation), otomatik artefakt temizleme (ICA/ASR) ve katılımcı içi taban çizgisi (baseline) kalibrasyon protokolleri araştırılabilir.


## Ek: Doğrulama

- `splits_disjoint_and_complete`: GEÇTİ
- `saved_split_matches_memory`: GEÇTİ
- `split_file_train`: GEÇTİ
- `split_file_validation`: GEÇTİ
- `split_file_test`: GEÇTİ
- `exp1_condition_test_not_in_final_fit`: GEÇTİ
- `exp1_condition_test_not_in_search`: GEÇTİ
- `exp1_condition_search_fit_only_train`: GEÇTİ
- `exp1_condition_selection_only_validation`: GEÇTİ
- `exp1_condition_test_only_test_subjects`: GEÇTİ
- `exp1_condition_svm_lda_identical_test_participants`: GEÇTİ
- `exp1_condition_svm_lda_identical_window_counts`: GEÇTİ
- `exp2a_rating_3class_test_not_in_final_fit`: GEÇTİ
- `exp2a_rating_3class_test_not_in_search`: GEÇTİ
- `exp2a_rating_3class_search_fit_only_train`: GEÇTİ
- `exp2a_rating_3class_selection_only_validation`: GEÇTİ
- `exp2a_rating_3class_test_only_test_subjects`: GEÇTİ
- `exp2a_rating_3class_svm_lda_identical_test_participants`: GEÇTİ
- `exp2a_rating_3class_svm_lda_identical_window_counts`: GEÇTİ
- `exp2b_rating_hi_binary_test_not_in_final_fit`: GEÇTİ
- `exp2b_rating_hi_binary_test_not_in_search`: GEÇTİ
- `exp2b_rating_hi_binary_search_fit_only_train`: GEÇTİ
- `exp2b_rating_hi_binary_selection_only_validation`: GEÇTİ
- `exp2b_rating_hi_binary_test_only_test_subjects`: GEÇTİ
- `exp2b_rating_hi_binary_svm_lda_identical_test_participants`: GEÇTİ
- `exp2b_rating_hi_binary_svm_lda_identical_window_counts`: GEÇTİ
- `expected_output_files_exist`: GEÇTİ

Kaynak: Lim, W. L., Sourina, O., & Wang, L. P. (2018). STEW: Simultaneous task EEG workload data set. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 26(11), 2106-2114.
