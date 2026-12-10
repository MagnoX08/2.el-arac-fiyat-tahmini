# İkinci El Araç Fiyatı Tahmini — Proje Özet Raporu

**Öğrenci:** Kayra Yer (363425020)  
**Veri Seti:** `car_details_v3_clean.csv`

## 1. Veri Hazırlama ve Temizleme
- Başlangıçta **7.807** satır ve **18** sütundan oluşan veri setinde **1.125** birebir tekrar eden kayıt tespit edilip çıkarıldı.
- Hedef değişken `selling_price` içindeki aşırı lüks/uç değerlerin (ör. 5.200.000) hata metriklerini bozmaması adına %1–%99 aralığı (55.000 – 2.500.000) korundu ve modelleme için **6.554** kayıt hazırlandı.
- Veri setinde 15'ten az kaydı bulunan nadir markalar `Other` kategorisinde birleştirildi.

## 2. Keşifsel Veri Analizi (EDA) Bulguları
- **Pozitif İlişki:** Motor gücü (`max_power_bhp`, r = **+0,66**) ve motor hacmi (`engine_cc`, r = **+0,46**) fiyatla en güçlü pozitif korelasyonu gösterdi.
- **Negatif İlişki:** Araç yaşı (`car_age`, r = **-0,54**) ve kilometre (`km_driven`, r = **-0,20**) arttıkça satış fiyatının düştüğü doğrulandı.
- **Kategori Etkisi:** Dizel ve otomatik vites araçların medyan satış fiyatlarının benzinli ve manuel araçlara kıyasla belirgin şekilde daha yüksek olduğu kutu grafiklerinde (boxplot) görüldü.

## 3. Modelleme ve Değerlendirme Sonuçları
Veri sızıntısını (data leakage) önlemek için `StandardScaler` ve `OneHotEncoder` işlemleri yalnızca eğitim setine (`X_train`) fit edilen `ColumnTransformer` + `Pipeline` yapısında kurgulandı.

| Model | 5-Katlı CV Ort. R² | CV Std | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dogrusal Regresyon | 0.7852 | 0.0085 | 0.782 | 153255.3 | 108780.36 |
| Polinomsal Regresyon (deg=2, Ridge alpha=1.0) | 0.8681 | 0.006 | 0.873 | 116975.74 | 82390.56 |
| Karar Agaci (Varsayilan) | 0.8182 | 0.0291 | 0.8206 | 139030.92 | 85754.01 |
| Karar Agaci (Tuned: depth=16, split=30) | 0.8599 | 0.0115 | 0.8545 | 125222.76 | 80212.5 |

## 4. Model Kaydı ve API Servisi
- En yüksek genelleme performansını (`Test R² = 0.873`) veren **Polinomsal Regresyon (deg=2) + Ridge** hattı `car_price_model.joblib` olarak kaydedildi.
- `app.py` içinde FastAPI tabanlı `/predict` uç noktası oluşturularak yeni araç girdileri için anlık tahmin servisi sağlandı.
