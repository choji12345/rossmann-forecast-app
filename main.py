"""Aplikasi Peramalan Penjualan Harian Toko Ritel (Rossmann).
Tugas Besar Machine Learning - Part 3
Mohamad Suryadin Ambu Tuu | 202343501451 | R7R
"""
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "model_forecast.joblib"

app = FastAPI(title="Forecast Penjualan Ritel")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

# Model dimuat sekali saat startup (hasil Cell 6 di Google Colab)
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class Input(BaseModel):
    start_date: date
    end_date: date
    promo: int = 0
    school_holiday: int = 0
    state_holiday: str = "0"
    store_type: str = "a"
    assortment: str = "a"
    competition_distance: float = 2000
    promo2: int = 0
    promo_interval: str = "None"
    lag_42: float
    lag_49: float
    roll7: float
    roll28: float
    open_sundays: bool = False


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"model_loaded": model is not None}


@app.post("/forecast")
def forecast(d: Input):
    if model is None:
        raise HTTPException(503, "File model/model_forecast.joblib belum ada.")
    n = (d.end_date - d.start_date).days + 1
    if n < 1 or n > 90:
        raise HTTPException(400, "Rentang tanggal harus 1-90 hari.")
    rows, dates = [], []
    for i in range(n):
        t = d.start_date + timedelta(days=i)
        rows.append({
            "DayOfWeek": t.isoweekday(), "Promo": d.promo,
            "StateHoliday": d.state_holiday, "SchoolHoliday": d.school_holiday,
            "StoreType": d.store_type, "Assortment": d.assortment,
            "CompetitionDistance": d.competition_distance,
            "CompetitionOpenSinceMonth": 0, "CompetitionOpenSinceYear": 0,
            "Promo2": d.promo2, "Promo2SinceWeek": 0, "Promo2SinceYear": 0,
            "PromoInterval": d.promo_interval,
            "Year": t.year, "Month": t.month, "Week": t.isocalendar()[1], "Day": t.day,
            "lag_42": d.lag_42, "lag_49": d.lag_49,
            "roll7": d.roll7, "roll28": d.roll28,
        })
        dates.append(t)
    X = pd.DataFrame(rows)
    pred = np.clip(model.predict(X), 0, None)
    out = []
    for t, p in zip(dates, pred):
        # toko tutup ditangani terpisah: prediksi = 0 (sesuai Part 2)
        closed = t.isoweekday() == 7 and not d.open_sundays
        out.append({"date": t.isoformat(), "prediction": 0.0 if closed else round(float(p), 2)})
    return {"results": out}
