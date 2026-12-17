import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Ikinci El Arac Fiyat Tahmini API",
    description="Arac ozelliklerine gore piyasa satis fiyatini tahmin eden web arayuzu ve REST API",
    version="1.0.0",
)

model = joblib.load("car_price_model.joblib")
MODEL_NAME = "RandomForestRegressor (Tuned)"


class CarFeatures(BaseModel):
    car_age: int = Field(..., example=8, description="Arac yasi (yil)")
    km_driven: int = Field(..., example=65000, description="Toplam kilometre")
    engine_cc: float = Field(..., example=1498.0, description="Motor hacmi (CC)")
    mileage_kmpl: float = Field(..., example=21.14, description="Yakit tuketimi (km/l)")
    max_power_bhp: float = Field(..., example=103.52, description="Maksimum guc (bhp)")
    seats: float = Field(..., example=5.0, description="Koltuk sayisi")
    fuel: str = Field(..., example="Diesel", description="Yakit turu (Diesel, Petrol, CNG, LPG)")
    seller_type: str = Field(..., example="Individual", description="Satici turu (Individual, Dealer, Trustmark Dealer)")
    transmission: str = Field(..., example="Manual", description="Vites turu (Manual, Automatic)")
    owner: str = Field(..., example="First Owner", description="Sahiplik durumu")
    brand_grouped: str = Field(..., example="Skoda", description="Marka adi")


HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>İkinci El Araç Fiyat Tahmini</title>
  <style>
    :root {
      --navy: #0f2537;
      --navy-2: #1b3a57;
      --accent: #2563eb;
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --border: #e2e8f0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); line-height: 1.5; }
    header {
      background: linear-gradient(135deg, var(--navy), var(--navy-2));
      color: #fff;
      padding: 36px 24px 44px;
    }
    .container { max-width: 1080px; margin: 0 auto; }
    .kicker { font-size: 12px; letter-spacing: 1.4px; text-transform: uppercase; opacity: 0.78; margin-bottom: 8px; }
    h1 { font-size: 32px; font-weight: 700; margin-bottom: 8px; }
    .subtitle { color: #cbd5e1; max-width: 680px; font-size: 15px; margin-bottom: 20px; }
    .nav-pills { display: flex; gap: 10px; flex-wrap: wrap; }
    .nav-pills a {
      color: #fff; text-decoration: none; font-size: 14px; font-weight: 500;
      padding: 8px 16px; border-radius: 999px; background: rgba(255,255,255,0.12);
      border: 1px solid rgba(255,255,255,0.18); transition: 0.2s;
    }
    .nav-pills a:hover { background: rgba(255,255,255,0.24); }
    main { margin-top: -20px; padding-bottom: 48px; }
    .grid-main { display: grid; grid-template-columns: 1.7fr 1fr; gap: 22px; align-items: start; }
    @media (max-width: 860px) { .grid-main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 24px; box-shadow: 0 4px 18px rgba(15, 37, 55, 0.05);
    }
    .section-title { font-size: 17px; font-weight: 700; margin-bottom: 16px; display: flex; align-items: center; gap: 8px; color: var(--navy); }
    .form-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
    @media (max-width: 640px) { .form-grid { grid-template-columns: 1fr; } }
    .field { display: flex; flex-direction: column; gap: 6px; }
    label { font-size: 13px; font-weight: 600; color: #334155; }
    input, select {
      width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
      font-size: 14px; color: var(--text); background: #fff;
    }
    input:focus, select:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37,99,235,0.12); }
    .actions { margin-top: 20px; display: flex; gap: 12px; align-items: center; }
    button.btn-primary {
      background: var(--accent); color: #fff; border: none; padding: 12px 22px;
      border-radius: 10px; font-size: 15px; font-weight: 600; cursor: pointer;
    }
    button.btn-primary:hover { background: #1d4ed8; }
    button.btn-secondary {
      background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; padding: 11px 16px;
      border-radius: 10px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    .result-box { border-left: 5px solid var(--accent); }
    .result-label { font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
    .result-price { font-size: 30px; font-weight: 800; color: var(--navy); margin: 8px 0; }
    .note-box {
      margin-top: 16px; background: #fffbeb; border: 1px solid #fde68a; color: #78350f;
      padding: 14px; border-radius: 10px; font-size: 13px;
    }
    .info-section { margin-top: 22px; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 5px; font-size: 13px; }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="kicker">Veri Bilimi ve Uygulamalı Makine Öğrenmesi</div>
      <h1>İkinci El Araç Fiyat Tahmini</h1>
      <p class="subtitle">Araç yaşını, kilometreyi, motor teknik verilerini ve marka/yakıt/vites bilgilerini girin; eğitilmiş makine öğrenmesi modeli tahmini satış fiyatını hesaplasın.</p>
      <div class="nav-pills">
        <a href="#tahmin">Tahmin</a>
        <a href="#proje-hakkinda">Proje Hakkında</a>
        <a href="/docs" target="_blank">API (/docs)</a>
      </div>
    </div>
  </header>

  <main class="container">
    <div id="tahmin" class="grid-main">
      <form id="predictForm" class="card">
        <div class="section-title">1. Araç ve Teknik Özellikler</div>
        <div class="form-grid">
          <div class="field">
            <label for="car_age">Araç Yaşı (Yıl)</label>
            <input type="number" id="car_age" name="car_age" value="8" min="0" max="50" required />
          </div>
          <div class="field">
            <label for="km_driven">Kilometre (km_driven)</label>
            <input type="number" id="km_driven" name="km_driven" value="65000" min="0" max="2000000" required />
          </div>
          <div class="field">
            <label for="engine_cc">Motor Hacmi (CC)</label>
            <input type="number" step="0.1" id="engine_cc" name="engine_cc" value="1498.0" required />
          </div>
          <div class="field">
            <label for="mileage_kmpl">Yakıt Tüketimi (km/l)</label>
            <input type="number" step="0.01" id="mileage_kmpl" name="mileage_kmpl" value="21.14" required />
          </div>
          <div class="field">
            <label for="max_power_bhp">Maksimum Güç (bhp)</label>
            <input type="number" step="0.01" id="max_power_bhp" name="max_power_bhp" value="103.52" required />
          </div>
          <div class="field">
            <label for="seats">Koltuk Sayısı</label>
            <input type="number" step="1" id="seats" name="seats" value="5" min="2" max="15" required />
          </div>
          <div class="field">
            <label for="fuel">Yakıt Türü</label>
            <select id="fuel" name="fuel">
              <option value="Diesel" selected>Diesel</option>
              <option value="Petrol">Petrol</option>
              <option value="CNG">CNG</option>
              <option value="LPG">LPG</option>
            </select>
          </div>
          <div class="field">
            <label for="transmission">Vites Türü</label>
            <select id="transmission" name="transmission">
              <option value="Manual" selected>Manual</option>
              <option value="Automatic">Automatic</option>
            </select>
          </div>
          <div class="field">
            <label for="seller_type">Satıcı Türü</label>
            <select id="seller_type" name="seller_type">
              <option value="Individual" selected>Individual</option>
              <option value="Dealer">Dealer</option>
              <option value="Trustmark Dealer">Trustmark Dealer</option>
            </select>
          </div>
          <div class="field">
            <label for="owner">Sahiplik Durumu</label>
            <select id="owner" name="owner">
              <option value="First Owner" selected>First Owner</option>
              <option value="Second Owner">Second Owner</option>
              <option value="Third Owner">Third Owner</option>
              <option value="Fourth & Above Owner">Fourth & Above Owner</option>
              <option value="Test Drive Car">Test Drive Car</option>
            </select>
          </div>
          <div class="field">
            <label for="brand_grouped">Marka</label>
            <select id="brand_grouped" name="brand_grouped">
              <option value="Skoda" selected>Skoda</option>
              <option value="Maruti">Maruti</option>
              <option value="Hyundai">Hyundai</option>
              <option value="Honda">Honda</option>
              <option value="Toyota">Toyota</option>
              <option value="Volkswagen">Volkswagen</option>
              <option value="Ford">Ford</option>
              <option value="Mahindra">Mahindra</option>
              <option value="Tata">Tata</option>
              <option value="BMW">BMW</option>
              <option value="Audi">Audi</option>
              <option value="Other">Other</option>
            </select>
          </div>
        </div>

        <div class="actions">
          <button type="submit" class="btn-primary">Fiyatı Tahmin Et</button>
          <button type="button" id="resetBtn" class="btn-secondary">Varsayılana Dön</button>
        </div>
      </form>

      <div>
        <div class="card result-box">
          <div class="result-label">Tahmini Satış Fiyatı</div>
          <div id="priceOut" class="result-price">—</div>
          <p id="summaryOut" style="font-size:14px; color:#475569;">Formu doldurup "Fiyatı Tahmin Et" butonuna basın.</p>
        </div>

        <div class="note-box">
          Model, temizlenmiş <code>car_details_v3_clean.csv</code> veri seti ve makine öğrenmesi hattı ile eğitilmiştir. Değerler veri setindeki para birimi ölçeğindedir.
        </div>
      </div>
    </div>

    <div id="proje-hakkinda" class="card info-section">
      <div class="section-title">Proje Hakkında ve API Kullanımı</div>
      <p style="font-size:14px; color:#334155; margin-bottom:10px;">
        Bu uygulama <code>car_price_model.joblib</code> modelini yükleyerek hem bu web arayüzüne hem de <code>POST /predict</code> REST uç noktasına hizmet verir.
      </p>
      <p style="font-size:13px; color:#64748b;">
        Etkileşimli OpenAPI dokümantasyonu için <code>/docs</code> adresini ziyaret edebilir veya doğrudan JSON isteği gönderebilirsiniz.
      </p>
    </div>
  </main>

  <script>
    const form = document.getElementById("predictForm");
    const priceOut = document.getElementById("priceOut");
    const summaryOut = document.getElementById("summaryOut");
    const resetBtn = document.getElementById("resetBtn");

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      priceOut.textContent = "Hesaplanıyor...";
      const payload = {
        car_age: Number(document.getElementById("car_age").value),
        km_driven: Number(document.getElementById("km_driven").value),
        engine_cc: Number(document.getElementById("engine_cc").value),
        mileage_kmpl: Number(document.getElementById("mileage_kmpl").value),
        max_power_bhp: Number(document.getElementById("max_power_bhp").value),
        seats: Number(document.getElementById("seats").value),
        fuel: document.getElementById("fuel").value,
        transmission: document.getElementById("transmission").value,
        seller_type: document.getElementById("seller_type").value,
        owner: document.getElementById("owner").value,
        brand_grouped: document.getElementById("brand_grouped").value
      };

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
          priceOut.textContent = "Hata";
          summaryOut.textContent = JSON.stringify(data);
          return;
        }
        const formatted = Number(data.predicted_selling_price).toLocaleString("tr-TR", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2
        });
        priceOut.textContent = formatted;
        summaryOut.textContent = `${data.input_summary.brand} | ${data.input_summary.car_age} yaş | ${Number(data.input_summary.km_driven).toLocaleString("tr-TR")} km | ${data.input_summary.fuel}`;
      } catch (err) {
        priceOut.textContent = "Bağlantı Hatası";
        summaryOut.textContent = err.message;
      }
    });

    resetBtn.addEventListener("click", () => {
      form.reset();
      priceOut.textContent = "—";
      summaryOut.textContent = 'Formu doldurup "Fiyatı Tahmin Et" butonuna basın.';
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def web_ui():
    return HTML_PAGE


@app.get("/health")
def health_check():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict")
def predict_price(features: CarFeatures):
    row = features.model_dump()
    row["brand"] = row["brand_grouped"]
    input_df = pd.DataFrame([row])
    predicted_price = float(model.predict(input_df)[0])
    return {
        "predicted_selling_price": round(predicted_price, 2),
        "input_summary": {
            "brand": features.brand_grouped,
            "car_age": features.car_age,
            "km_driven": features.km_driven,
            "fuel": features.fuel,
        },
    }