# İkinci El Araç Fiyatı Tahmini — Kurulum ve Çalıştırma Rehberi

Bu paket, projeyi başka bir bilgisayarda hızlıca kurup sunum sırasında çalıştırmanız için hazırlanmıştır.

## Hızlı Başlatma (Önerilen)

### Windows
1. Zip dosyasını bir klasöre çıkartın (ör. Masaüstü).
2. **`baslat_windows.bat`** dosyasına çift tıklayın.
3. İlk çalıştırmada `.venv` sanal ortamı oluşturulur ve gerekli kütüphaneler kurulur. Ardından sunucu başlar ve tarayıcıda `http://127.0.0.1:8000` otomatik açılır.

### macOS / Linux
1. Zip dosyasını bir klasöre çıkartın.
2. Terminalde bu klasöre gidip şu komutu çalıştırın:
   ```bash
   chmod +x baslat_mac_linux.sh && ./baslat_mac_linux.sh
   ```

> **Not:** Bilgisayarda **Python 3.10 veya üstü** kurulu olmalıdır. Windows'ta kurulum sırasında *"Add Python to PATH"* seçeneğinin işaretli olduğundan emin olun.

## Manuel Çalıştırma (Terminal)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Ardından tarayıcıda:
- **Web Arayüzü:** `http://127.0.0.1:8000`
- **API Dokümantasyonu (Swagger):** `http://127.0.0.1:8000/docs`
- **Sağlık Kontrolü:** `http://127.0.0.1:8000/health`

## Paket İçeriği
- `app.py` — FastAPI web arayüzü ve `/predict` REST API servisi
- `car_price_model.joblib` — Eğitilmiş makine öğrenmesi modeli
- `car_details_v3_clean.csv` — Temizlenmiş veri seti
- `ikinci_el_arac_fiyat_tahmini.ipynb` — Analiz ve modelleme defteri (Jupyter)
- `eda_grafikleri.png` & `gercek_vs_tahmin.png` — Analiz ve sonuç grafikleri
- `ozet_rapor.md` — Proje özet raporu
- `requirements.txt` — Python bağımlılık listesi
