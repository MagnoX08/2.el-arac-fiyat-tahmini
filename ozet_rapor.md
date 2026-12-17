# İkinci El Araç Fiyatı Tahmini — Proje Özet Raporu

**Öğrenci:** Kayra Yer (363425020)  
**Ham Veri Seti:** `Car details v3.csv` (8.128 satır) -> **Temizlenmiş Veri Seti:** `car_details_v3_clean.csv` (6569 satır)

## 1. Veri Hazırlama ve Temizleme
- Başlangıçtaki **8.128** satırlık veri setinde **1.202** birebir tekrar eden kayıt tespit edilip silindi.
- `engine` (`CC`), `mileage` (`kmpl`) ve `max_power` (`bhp`) metin sütunları sayısal değerlere dönüştürüldü; `name` sütunundan `brand` ve `year` sütunundan `car_age` (2026 bazlı) türetildi.
- Eksik teknik özellikleri (`engine_cc`, `mileage_kmpl`, `max_power_bhp`, `seats`) bulunan kayıtlar ile `mileage_kmpl <= 0` veya fiziksel olarak hatalı `km_driven` gözlemleri ayıklandı.
- Hedef değişken `selling_price` içindeki uç değerlerin doğrusal ve polinomsal hata metriklerini bozmaması için %1–%99 aralığı (55,000 – 2,750,999) korundu; 15'ten az kaydı bulunan markalar `Other` kategorisinde toplandı.

## 2. Keşifsel Veri Analizi (EDA) Bulguları
- **Pozitif İlişki:** Maksimum güç (`max_power_bhp`, r = +0,674) ve motor hacmi (`engine_cc`, r = +0,466) satış fiyatıyla en güçlü pozitif korelasyonu gösterdi.
- **Negatif İlişki:** Araç yaşı (`car_age`, r = -0,526) ve kilometre (`km_driven`, r = -0,202) arttıkça satış fiyatının düştüğü doğrulandı.
- **Kategori Etkisi:** Dizel (medyan **522.000**) ve otomatik vites (medyan **750.000**) araçların fiyat seviyelerinin diğer kategorilere kıyasla daha yüksek olduğu görüldü.

## 3. Modelleme ve Değerlendirme Sonuçları
Veri sızıntısını (data leakage) önlemek için `StandardScaler`, `PolynomialFeatures` ve `OneHotEncoder` işlemleri yalnızca eğitim setine (`X_train`) fit edilen `ColumnTransformer` + `Pipeline` yapısında kurgulandı.

| Model | 5-Katlı CV Ort. R² | CV Std | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dogrusal Regresyon | 0.7811 | 0.0131 | 0.8065 | 153,547.12 | 109,604.22 |
| Polinomsal Regresyon (deg=2, Ridge alpha=1.0) | 0.8694 | 0.0093 | 0.8809 | 120,466.13 | 85,196.58 |
| Karar Agaci (Varsayilan) | 0.7938 | 0.0319 | 0.8573 | 131,894.58 | 85,673.63 |
| Karar Agaci (Tuned: depth=16, split=20) | 0.8333 | 0.0242 | 0.8819 | 119,979.33 | 77,324.84 |

## 4. Model Kaydı ve API Servisi
- En yüksek genelleme performansını (`Test R² = 0.8819`) veren **Karar Agaci (Tuned: depth=16, split=20)** hattı `car_price_model.joblib` olarak kaydedildi.
- `app.py` içinde FastAPI tabanlı `/predict` uç noktası oluşturularak yeni araç girdileri için anlık tahmin servisi sağlandı.
