from pathlib import Path
from typing import Literal

import warnings

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.joblib"
DATA_PATH = BASE_DIR / "car_details_v3_clean.csv"

NUM_FEATURES = ["car_age", "km_driven", "engine_cc", "mileage_kmpl", "max_power_bhp", "seats"]
CAT_FEATURES = ["fuel", "seller_type", "transmission", "owner", "brand_grouped"]


def train_and_save_model():
    df = pd.read_csv(DATA_PATH)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["selling_price"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES),
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("rf", RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_split=5, n_jobs=-1, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    try:
        joblib.dump(pipe, MODEL_PATH)
    except Exception:
        pass
    return pipe


def load_or_train_model():
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                return joblib.load(MODEL_PATH)
        except Exception as exc:
            print(f"[BILGI] Kayitli model mevcut scikit-learn surumuyle uyumsuz ({type(exc).__name__}); model otomatik yeniden egitiliyor...")
    return train_and_save_model()


app = FastAPI(
    title="İkinci El Araç Fiyat Tahmini",
    description="Araç özelliklerine göre piyasa satış fiyatını tahmin eden web arayüzü ve REST API",
    version="1.2.0",
)

model = load_or_train_model()
MODEL_NAME = "Random Forest (n_estimators=150, max_depth=18, min_samples_split=5)"
ALLOWED_IMAGES = {"eda_grafikleri.png", "gercek_vs_tahmin.png"}


class CarFeatures(BaseModel):
    car_age: int = Field(..., ge=0, le=50, example=8)
    km_driven: int = Field(..., ge=0, le=2000000, example=65000)
    engine_cc: float = Field(..., gt=0, le=10000, example=1498.0)
    mileage_kmpl: float = Field(..., gt=0, le=100, example=21.14)
    max_power_bhp: float = Field(..., gt=0, le=1500, example=103.52)
    seats: float = Field(..., ge=2, le=15, example=5.0)
    fuel: Literal["Diesel", "Petrol", "CNG", "LPG"] = Field(..., example="Diesel")
    seller_type: Literal["Individual", "Dealer", "Trustmark Dealer"] = Field(..., example="Individual")
    transmission: Literal["Manual", "Automatic"] = Field(..., example="Manual")
    owner: Literal[
        "First Owner",
        "Second Owner",
        "Third Owner",
        "Fourth & Above Owner",
        "Test Drive Car",
    ] = Field(..., example="First Owner")
    brand_grouped: Literal[
        "Audi",
        "BMW",
        "Chevrolet",
        "Datsun",
        "Fiat",
        "Ford",
        "Honda",
        "Hyundai",
        "Jeep",
        "Mahindra",
        "Maruti",
        "Mercedes-Benz",
        "Nissan",
        "Other",
        "Renault",
        "Skoda",
        "Tata",
        "Toyota",
        "Volkswagen",
    ] = Field(..., example="Skoda")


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
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: "Segoe UI", system-ui, sans-serif; }
    body { background: var(--bg); color: var(--text); line-height: 1.5; }
    header { background: linear-gradient(135deg, var(--navy), var(--navy-2)); color: #fff; padding: 34px 24px 44px; }
    .container { max-width: 1100px; margin: 0 auto; padding: 0 16px; }
    .kicker { font-size: 12px; letter-spacing: 1.4px; text-transform: uppercase; opacity: 0.8; margin-bottom: 6px; }
    h1 { font-size: 30px; font-weight: 700; margin-bottom: 8px; }
    .subtitle { color: #cbd5e1; max-width: 720px; font-size: 15px; margin-bottom: 18px; }
    .nav-pills { display: flex; gap: 10px; flex-wrap: wrap; }
    .nav-pills a {
      color: #fff; text-decoration: none; font-size: 14px; font-weight: 500;
      padding: 7px 15px; border-radius: 999px; background: rgba(255,255,255,0.14);
      border: 1px solid rgba(255,255,255,0.2);
    }
    main { margin-top: -20px; padding-bottom: 48px; }
    .grid-main { display: grid; grid-template-columns: 1.7fr 1fr; gap: 22px; align-items: start; }
    @media (max-width: 860px) { .grid-main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 22px; box-shadow: 0 4px 18px rgba(15, 37, 55, 0.05);
    }
    .section-title { font-size: 17px; font-weight: 700; margin-bottom: 16px; color: var(--navy); }
    .form-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
    @media (max-width: 640px) { .form-grid { grid-template-columns: 1fr; } }
    .field { display: flex; flex-direction: column; gap: 6px; }
    label { font-size: 13px; font-weight: 600; color: #334155; }
    input, select {
      width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
      font-size: 14px; color: var(--text); background: #fff;
    }
    .actions { margin-top: 20px; display: flex; gap: 12px; flex-wrap: wrap; }
    button.btn-primary {
      background: var(--accent); color: #fff; border: none; padding: 12px 22px;
      border-radius: 10px; font-size: 15px; font-weight: 600; cursor: pointer;
    }
    button.btn-secondary {
      background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; padding: 11px 16px;
      border-radius: 10px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    .result-box { border-left: 5px solid var(--accent); }
    .result-label { font-size: 13px; color: var(--muted); text-transform: uppercase; }
    .result-price { font-size: 30px; font-weight: 800; color: var(--navy); margin: 8px 0; }
    .metrics-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 14px; }
    .metric {
      background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px;
      text-align: center;
    }
    .metric-val { font-size: 16px; font-weight: 700; color: var(--navy); }
    .metric-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; margin-top: 2px; }
    .note-box {
      margin-top: 16px; background: #fffbeb; border: 1px solid #fde68a; color: #78350f;
      padding: 14px; border-radius: 10px; font-size: 13px;
    }
    .info-section { margin-top: 22px; }
    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 12px; }
    @media (max-width: 860px) { .charts-grid { grid-template-columns: 1fr; } }
    .chart-card { border: 1px solid var(--border); border-radius: 10px; padding: 12px; background: #fff; }
    .chart-card h3 { font-size: 14px; color: var(--navy); margin-bottom: 8px; }
    .chart-card img { width: 100%; height: auto; border-radius: 6px; display: block; }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="kicker">Veri Bilimi ve Uygulamalı Makine Öğrenmesi</div>
      <h1>İkinci El Araç Fiyat Tahmini</h1>
      <p class="subtitle">Araç yaşını, kilometreyi, motor teknik verilerini ve marka/yakıt/vites bilgilerini girin; Random Forest modeli tahmini satış fiyatını hesaplasın.</p>
      <div class="nav-pills">
        <a href="#tahmin">Tahmin</a>
        <a href="#grafikler">Grafikler</a>
        <a href="/docs" target="_blank">API (/docs)</a>
      </div>
    </div>
  </header>

  <main class="container">
    <div id="tahmin" class="grid-main">
      <form id="predictForm" class="card">
        <div class="section-title">1. Araç ve Teknik Özellikler</div>
        <div class="form-grid">
          <div class="field"><label for="car_age">Araç Yaşı (Yıl)</label><input type="number" id="car_age" value="8" min="0" max="50" required /></div>
          <div class="field"><label for="km_driven">Kilometre</label><input type="number" id="km_driven" value="65000" min="0" max="2000000" required /></div>
          <div class="field"><label for="engine_cc">Motor Hacmi (CC)</label><input type="number" step="0.1" id="engine_cc" value="1498.0" min="100" max="10000" required /></div>
          <div class="field"><label for="mileage_kmpl">Yakıt Tüketimi (km/l)</label><input type="number" step="0.01" id="mileage_kmpl" value="21.14" min="1" max="100" required /></div>
          <div class="field"><label for="max_power_bhp">Maksimum Güç (bhp)</label><input type="number" step="0.01" id="max_power_bhp" value="103.52" min="10" max="1500" required /></div>
          <div class="field"><label for="seats">Koltuk Sayısı</label><input type="number" id="seats" value="5" min="2" max="15" required /></div>
          <div class="field"><label for="fuel">Yakıt Türü</label><select id="fuel"><option value="Diesel" selected>Diesel</option><option value="Petrol">Petrol</option><option value="CNG">CNG</option><option value="LPG">LPG</option></select></div>
          <div class="field"><label for="transmission">Vites Türü</label><select id="transmission"><option value="Manual" selected>Manual</option><option value="Automatic">Automatic</option></select></div>
          <div class="field"><label for="seller_type">Satıcı Türü</label><select id="seller_type"><option value="Individual" selected>Individual</option><option value="Dealer">Dealer</option><option value="Trustmark Dealer">Trustmark Dealer</option></select></div>
          <div class="field"><label for="owner">Sahiplik Durumu</label><select id="owner"><option value="First Owner" selected>First Owner</option><option value="Second Owner">Second Owner</option><option value="Third Owner">Third Owner</option><option value="Fourth & Above Owner">Fourth & Above Owner</option><option value="Test Drive Car">Test Drive Car</option></select></div>
          <div class="field"><label for="brand_grouped">Marka</label><select id="brand_grouped">
            <option value="Audi">Audi</option>
            <option value="BMW">BMW</option>
            <option value="Chevrolet">Chevrolet</option>
            <option value="Datsun">Datsun</option>
            <option value="Fiat">Fiat</option>
            <option value="Ford">Ford</option>
            <option value="Honda">Honda</option>
            <option value="Hyundai">Hyundai</option>
            <option value="Jeep">Jeep</option>
            <option value="Mahindra">Mahindra</option>
            <option value="Maruti">Maruti</option>
            <option value="Mercedes-Benz">Mercedes-Benz</option>
            <option value="Nissan">Nissan</option>
            <option value="Other">Other</option>
            <option value="Renault">Renault</option>
            <option value="Skoda" selected>Skoda</option>
            <option value="Tata">Tata</option>
            <option value="Toyota">Toyota</option>
            <option value="Volkswagen">Volkswagen</option>
          </select></div>
        </div>
        <div class="actions">
          <button type="submit" class="btn-primary">Fiyatı Tahmin Et</button>
          <button type="button" id="resetBtn" class="btn-secondary">Varsayılana Dön</button>
        </div>
      </form>

      <div>
        <div class="card result-box">
          <div class="result-label">Tahmini Satış Fiyatı (Veri Seti Birimi: ₹)</div>
          <div id="priceOut" class="result-price">—</div>
          <p id="summaryOut" style="font-size:14px; color:#475569;">Formu doldurup "Fiyatı Tahmin Et" butonuna basın.</p>
          <div class="metrics-grid">
            <div class="metric"><div class="metric-val">0.9112</div><div class="metric-lbl">Test R²</div></div>
            <div class="metric"><div class="metric-val">104K</div><div class="metric-lbl">RMSE</div></div>
            <div class="metric"><div class="metric-val">67.7K</div><div class="metric-lbl">MAE</div></div>
          </div>
        </div>
        <div class="note-box">
          Model, temizlenmiş <strong>car_details_v3_clean.csv</strong> (6.569 satır) veri seti ve <strong>Random Forest Regressor</strong> (150 ağaç, derinlik 18) ile eğitilmiştir. Fiyat birimi veri setinin orijinal birimi olan Hindistan Rupisi (₹) cinsindendir.
        </div>
      </div>
    </div>

    <div id="grafikler" class="card info-section">
      <div class="section-title">2. Proje Grafikleri ve API</div>
      <p style="font-size:14px; color:#334155;">Bu arayüz <code>car_price_model.joblib</code> modelini kullanarak tahmin üretir. Swagger / OpenAPI test ekranı için <a href="/docs" target="_blank">/docs</a> adresine gidebilirsiniz.</p>
      <div class="charts-grid">
        <div class="chart-card">
          <h3>Keşifsel Veri Analizi (EDA)</h3>
          <img src="/images/eda_grafikleri.png" alt="EDA Grafikleri" />
        </div>
        <div class="chart-card">
          <h3>Gerçek vs Tahmin Fiyatları (Random Forest)</h3>
          <img src="/images/gercek_vs_tahmin.png" alt="Gerçek vs Tahmin" />
        </div>
      </div>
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
          summaryOut.textContent = data.detail ? JSON.stringify(data.detail) : "Geçersiz giriş verisi.";
          return;
        }
        priceOut.textContent = Number(data.predicted_selling_price).toLocaleString("tr-TR", {
          minimumFractionDigits: 2, maximumFractionDigits: 2
        }) + " ₹";
        summaryOut.textContent = `${data.input_summary.brand} | ${data.input_summary.car_age} yaş | ${Number(data.input_summary.km_driven).toLocaleString("tr-TR")} km | ${data.input_summary.fuel} | ${data.input_summary.transmission}`;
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


@app.get("/images/{filename}")
def get_chart(filename: str):
    if filename not in ALLOWED_IMAGES:
        raise HTTPException(status_code=404, detail="Dosya bulunamadı")
    path = BASE_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Grafik dosyası bulunamadı")
    return FileResponse(path, media_type="image/png")


@app.get("/health")
def health_check():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict")
def predict_price(features: CarFeatures):
    input_df = pd.DataFrame([features.model_dump()])
    predicted_price = float(model.predict(input_df)[0])
    return {
        "predicted_selling_price": round(predicted_price, 2),
        "currency": "INR",
        "model": MODEL_NAME,
        "input_summary": {
            "brand": features.brand_grouped,
            "car_age": features.car_age,
            "km_driven": features.km_driven,
            "fuel": features.fuel,
            "transmission": features.transmission,
        },
    }
