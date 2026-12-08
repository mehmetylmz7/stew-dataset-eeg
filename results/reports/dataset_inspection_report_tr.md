# STEW Veri Seti İnceleme Raporu

Bu rapor `src/inspection.py` tarafından gerçek dosyalar okunarak otomatik üretilmiştir. Orijinal veri dosyalarında hiçbir değişiklik yapılmamıştır.

## 1. Dosya yapısı

- Veri klasörü: `C:\STEW_preworkout\STEW Dataset`
- Toplam dosya sayısı: **97** (96 EEG kaydı + ratings.txt)
- Beklenmeyen/isimlendirme dışı dosyalar: Yok
- Katılımcı sayısı: **48** (ID aralığı 1-48)
- 1-48 aralığında eksik katılımcı ID: Yok
- hi/lo çifti eksik katılımcı: Yok
- Geçerli kayıt sayısı: **96 / 96**
- Bozuk/geçersiz kayıtlar: Yok

## 2. EEG dosya biçimi

- Ayırıcı: boşluk (whitespace, çoklu boşluk)
- Değer biçimi: ondalıklı bilimsel gösterim (ör. 4.5846200e+03), başlık satırı yok
- Boyut dağılımı (örnek x kanal): {'19200x14': 96}
- Kanal sayısı: **14** (Emotiv EPOC dizilimi: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4)
- Kayıt başına örnek sayısı: **19200**
- Örnekleme frekansı: **128 Hz** -> kayıt süresi 150.0 s
- Not: Dosyalarda zaman damgası bulunmadığından örnekleme frekansı doğrudan okunamaz. 128 Hz değeri (i) STEW dokümantasyonu, (ii) 19200 örnek / 128 Hz = 150 s = 2,5 dakikalık belgelenmiş kayıt süresi ile tutarlılık ve (iii) ortalama PSD'de şebeke frekanslarındaki davranış (50 Hz güç / komşu frekansların medyanı = 2.001, 60 Hz için 0.817; >1 tepe, <1 çukur demektir) ile dolaylı olarak kontrol edilmiştir. Şebeke gürültüsü tepe noktasının tam 50 Hz'de görülmesi, varsayılan 128 Hz örnekleme frekansı ile tutarlıdır (yanlış fs varsayımında tepe farklı bir frekansta görünürdü).

## 3. Sinyal özellikleri ve mevcut ön işleme

- Global değer aralığı: 0.0 ile 8401.5
- Kanal ortalamaları (DC ofset) ortalaması: 4333.0 (aralık 3611.0 - 4945.6)
- Kanal standart sapması (medyan): 65.30
- Tam olarak 0 değeri içeren kayıtlar (olası kısa sinyal kopması): {'sub33_hi': 6} (değer sayısı). Bu değerler çok az sayıda olduğundan kayıt bozuk sayılmamış, olduğu gibi bırakılmıştır.
- Emotiv kayıtlarında beklendiği gibi bazı kayıtlarda büyük genlikli artefaktlar (göz kırpma/hareket) gözlenmiştir; artefakt istatistikleri `results/tables/window_artifact_summary.csv` dosyasında raporlanır.
- Ortalama PSD'de güç oranı: <1 Hz = 0.771, 1-30 Hz = 0.228, >30 Hz = 0.001
- Yorum: Veride ~4333 düzeyinde büyük bir DC ofset bulunmakta ve toplam gücün %77.1'i 1 Hz'in altında yer almaktadır; bu, Emotiv ham çıktısının yüksek geçiren filtre uygulanmadan kaydedildiğini gösterir. Bu nedenle veri **uygun şekilde filtrelenmiş kabul edilmemiş** ve 1-30 Hz band geçiren filtre (4. derece Butterworth, sıfır fazlı) uygulanmıştır.

## 4. ratings.txt

- Biçim: başlıksız, virgülle ayrılmış 3 sütun: `katılımcı_id, puan_lo, puan_hi` (9'lu öznel iş yükü ölçeği).
- Geçerli satır sayısı: **45**
- Biçim sorunları: Yok
- Puanı olmayan katılımcılar: **[5, 24, 42]** (bu katılımcılar Deney 2'den dışlanır; yapay puan atanmaz)
- Tüm satırlarda puan_lo <= puan_hi: Evet (2. sütunun dinlenme, 3. sütunun SIMKAP koşuluna ait olduğu yorumuyla tutarlı)
- puan_lo dağılımı: {1: 23, 2: 12, 3: 7, 4: 2, 5: 1} (ortalama 1.80)
- puan_hi dağılımı: {4: 3, 5: 10, 6: 7, 7: 11, 8: 11, 9: 3} (ortalama 6.58)

## 5. Doğrulanan değerler ve dokümantasyonla karşılaştırma

| Özellik | Dokümantasyon | Dosyalardan | Durum |
|---|---|---|---|
| Katılımcı | 48 | 48 | Uyumlu |
| Kanal | 14 | 14 | Uyumlu |
| Örnekleme frekansı | 128 Hz | dolaylı doğrulama (bkz. §2) | Tutarlı |
| Kayıt süresi | 2,5 dk | 150 s | Uyumlu |
| Puanlı katılımcı | - | 45 | 3 katılımcı puansız |

![Ortalama PSD](../figures/dataset_mean_psd.png)
