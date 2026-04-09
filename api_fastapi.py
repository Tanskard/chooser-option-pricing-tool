from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from tool.modeling import load_bundle, predict_residual_price
from tool.pricing import chooser_bsm_closed_form

BASE_DIR = Path(__file__).resolve().parent
BUNDLE = load_bundle(BASE_DIR)
app = FastAPI(title="Chooser Option Pricing API", version="1.0.0")


class PriceRequest(BaseModel):
    spot: float = Field(..., gt=0)
    strike: float = Field(..., gt=0)
    rf_rate: float
    dividend_yield: float = 0.02
    sigma: float = Field(..., gt=0)
    choose_time: float = Field(..., gt=0)
    maturity: float = Field(..., gt=0)
    vix: float = 20.0
    news_sent_ema7: float = 0.0


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": BUNDLE is not None}


@app.post("/price")
def price(req: PriceRequest) -> dict:
    bsm_price = chooser_bsm_closed_form(
        req.spot,
        req.strike,
        req.rf_rate,
        req.dividend_yield,
        req.sigma,
        req.choose_time,
        req.maturity,
    )
    hist = pd.DataFrame({"date": pd.date_range(end=pd.Timestamp.today(), periods=30), "close": [req.spot] * 30})
    out = predict_residual_price(
        BUNDLE,
        hist,
        chooser_bsm_price=bsm_price,
        vix=req.vix,
        rf_rate=req.rf_rate,
        news_sent_ema7=req.news_sent_ema7,
    )
    return {
        "bsm_price": bsm_price,
        **out,
    }
