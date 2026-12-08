# Katılımcı Düzeyinde Ayrım Raporu

- Rastgele tohum (seed): **42**
- Strateji: katılımcı düzeyinde, SIMKAP (hi) puan grubuna göre katmanlı (stratified) hold-out; hedef oranlar %70 / %15 / %15.
- Ayrım, pencereler oluşturulmadan önce yalnızca katılımcı ID'leri üzerinde yapılmıştır.
- Bir katılımcının hi ve lo kayıtları her zaman aynı kümededir.

| Küme | Katılımcı sayısı | Oran | Katılımcı ID'leri |
|---|---|---|---|
| train | 34 | 0.708 | 1 2 4 5 6 7 8 9 11 12 13 14 16 18 22 23 24 25 26 27 28 29 30 31 32 33 35 38 39 41 42 45 46 47 |
| validation | 7 | 0.146 | 3 10 15 17 20 37 48 |
| test | 7 | 0.146 | 19 21 34 36 40 43 44 |

## Sınıf dengesi (katılımcı düzeyi)

- **Deney 1 (koşul):** her katılımcı bir lo ve bir hi kaydı sunduğundan tüm kümelerde sınıflar tam dengelidir (1:1).

| Küme | Puanı olan | Puanı olmayan (ID) | hi puanı 7-9 | hi puanı 4-6 | Kayıt sınıfı düşük/orta/yüksek | Ort. puan lo | Ort. puan hi |
|---|---|---|---|---|---|---|---|
| train | 31 | 3 (5 24 42) | 17 | 14 | 28/17/17 | 1.9 | 6.42 |
| validation | 7 | 0 (-) | 4 | 3 | 7/3/4 | 1.43 | 7.0 |
| test | 7 | 0 (-) | 4 | 3 | 7/3/4 | 1.71 | 6.86 |

- Öznel puan sınıflarında belirgin dengesizlik (azınlık grubu < %30) görülen kümeler: yok.
- 3 sınıflı kayıt düzeyinde 'orta' sınıfı tüm kümelerde azınlıktadır; bu nedenle SVM'de `class_weight='balanced'` kullanılmış ve model seçimi balanced accuracy ile yapılmıştır.

## Otomatik sızıntı kontrolleri (hepsi geçti)

- Üç küme ikili olarak ayrık (assert)
- Her katılımcı tam olarak bir kümede (assert)
- hi/lo kayıtları aynı kümede (assert)
- Test katılımcıları train/validation içinde değil (assert)
- Pencere düzeyinde katılımcı ID'leri kümeler arasında kesişmiyor (her deneyde assert)
