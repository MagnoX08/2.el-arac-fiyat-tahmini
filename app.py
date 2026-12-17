import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Ikinci El Arac Fiyat Tahmini API",
    description="Arac ozelliklerine gore piyasa satis fiyatini tahmin eden REST API",
    version="1.0.0"
)

model = joblib.load("car_price_model.joblib")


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


@app.get("/")
def health_check():
    return {"status": "ok", "model": "Karar Agaci (Tuned: depth=16, split=20)"}


@app.post("/predict")
def predict_price(features: CarFeatures):
    input_df = pd.DataFrame([features.model_dump()])
    predicted_price = float(model.predict(input_df)[0])
    return {
        "predicted_selling_price": round(predicted_price, 2),
        "input_summary": {
            "brand": features.brand_grouped,
            "car_age": features.car_age,
            "km_driven": features.km_driven,
            "fuel": features.fuel
        }
    }
