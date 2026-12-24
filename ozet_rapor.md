# İkinci El Araç Fiyatı Tahmini — Proje Özet Raporu

**Öğrenci:** Kayra Yer (363425020)  
**Veri Seti:** `car_details_v3_clean.csv` (6.569 satır, 19 sütun; eksik ve tekrar eden kayıt yok)

## 1. Veri Hazırlama ve Temizleme
- Başlangıçtaki **8.128** satırlık ham veri setinde (`Car details v3.csv`) **1.202** birebir tekrar eden kayıt tespit edilip silindi.
- `engine` (`CC`), `mileage` (`kmpl`) ve `max_power` (`bhp`) metin sütunları sayısal değerlere dönüştürüldü; `name` sütunundan `brand` ve `year` sütunundan `car_age` (2026 bazlı) türetildi.
- Eksik teknik özellikleri (`engine_cc`, `mileage_kmpl`, `max_power_bhp`, `seats`) bulunan kayıtlar ile `mileage_kmpl <= 0` veya fiziksel olarak hatalı `km_driven` gözlemleri ayıklandı.
- Hedef değişken `selling_price` (veri seti orijinal birimi: INR / ₹) için %1–%99 aralığı (**55.000 – 2.750.000**, medyan **420.000**) korundu; 15'ten az kaydı bulunan markalar `Other` kategorisinde toplanarak toplam **19** marka grubu oluşturuldu.

## 2. Keşifsel Veri Analizi (EDA) Bulguları
- **Pozitif İlişki:** Maksimum güç (`max_power_bhp`, r = **+0,6736**) ve motor hacmi (`engine_cc`, r = **+0,4659**) satış fiyatıyla en güçlü pozitif korelasyonu gösterdi.
- **Negatif İlişki:** Araç yaşı (`car_age`, r = **-0,5262**) ve kilometre (`km_driven`, r = **-0,2025**) arttıkça satış fiyatının düştüğü doğrulandı.
- **Kategori Etkisi:** Dizel (medyan **522.000**) ve otomatik vites (medyan **750.000**) araçların fiyat seviyelerinin benzinli (**325.000**) ve manuel (**400.000**) araçlara kıyasla daha yüksek olduğu görüldü.

## 3. Modelleme ve Değerlendirme Sonuçları
Veri sızıntısını (data leakage) önlemek için `SimpleImputer`, `StandardScaler`, `PolynomialFeatures` ve `OneHotEncoder` işlemleri yalnızca eğitim setine (`X_train`, %80) fit edilen `ColumnTransformer` + `Pipeline` yapısında kurgulandı.

| Model | 5-Katlı CV Ort. R² | CV Std | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dogrusal Regresyon | 0.7811 | 0.0131 | 0.8065 | 153,545.95 | 109,602.15 |
| Polinomsal Regresyon (deg=2, Ridge alpha=1.0) | 0.8694 | 0.0093 | 0.8809 | 120,466.13 | 85,196.58 |
| Karar Agaci (Varsayilan) | 0.7938 | 0.0319 | 0.8573 | 131,894.58 | 85,673.63 |
| Karar Agaci (Tuned: depth=16, split=20) | 0.8216 | 0.0312 | 0.8846 | 118,614.39 | 76,159.37 |
| **Random Forest (depth=18, split=5, n=150)** | **0.8815** | **0.0228** | **0.9112** | **104,033.50** | **67,660.42** |

## 4. Model Kaydı ve Web / API Servisi
- En yüksek genelleme performansını (`Test R² = 0.9112`, `RMSE = 104.033,50`, `MAE = 67.660,42`) veren **Random Forest (n_estimators=150, max_depth=18, min_samples_split=5)** hattı `car_price_model.joblib` olarak kaydedildi.
- `app.py` içinde FastAPI tabanlı web arayüzü (`/`), grafik sunumu (`/images/{dosya}`), sağlık kontrolü (`/health`), anlık tahmin servisi (`/predict`) ve Swagger dokümantasyonu (`/docs`) sağlandı.
