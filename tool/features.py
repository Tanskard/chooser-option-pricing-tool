from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd


DEFAULT_NEWS_SENT_EMA7 = 0.0


def safe_pct_change(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


def enrich_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date").reset_index(drop=True)

    if "return" not in df.columns:
        if "close" not in df.columns:
            raise ValueError("History dataframe must contain close to build returns.")
        df["return"] = np.log(df["close"] / df["close"].shift(1))

    for w in (5, 20, 60):
        vol_col = f"vol_{w}"
        if vol_col not in df.columns:
            df[vol_col] = df["return"].rolling(w).std()
    if "rv_20" not in df.columns:
        df["rv_20"] = np.sqrt((df["return"] ** 2).rolling(20).mean())
    if "ret_kurt_10" not in df.columns:
        df["ret_kurt_10"] = df["return"].rolling(10).kurt()
    if "ma_5" not in df.columns:
        df["ma_5"] = df["close"].rolling(5).mean()
    if "ma_20" not in df.columns:
        df["ma_20"] = df["close"].rolling(20).mean()
    if "rf_daily" not in df.columns and "rf_rate" in df.columns:
        df["rf_daily"] = df["rf_rate"] / 252.0
    if "news_sent_ema7" not in df.columns:
        df["news_sent_ema7"] = DEFAULT_NEWS_SENT_EMA7
    if "open" not in df.columns:
        df["open"] = df["close"]
    if "high" not in df.columns:
        df["high"] = df[[c for c in ["open", "close"] if c in df.columns]].max(axis=1)
    if "low" not in df.columns:
        df["low"] = df[[c for c in ["open", "close"] if c in df.columns]].min(axis=1)
    return df


def latest_feature_row(
    history_df: pd.DataFrame,
    *,
    chooser_bsm_price: float,
    vix: float,
    rf_rate: float,
    news_sent_ema7: float = DEFAULT_NEWS_SENT_EMA7,
) -> Dict[str, Any]:
    df = enrich_history(history_df)
    if len(df) < 25:
        raise ValueError("At least 25 rows of history are recommended to build rolling features.")

    row = df.iloc[-1].copy()
    bear_flag = float(df["return"].rolling(20).sum().iloc[-1] <= 0)
    highvol_flag = float(df["vol_20"].iloc[-1] > df["vol_20"].median(skipna=True))

    features = {
        "chooser_bsm_price": float(chooser_bsm_price),
        "bsm_x_highvol": float(chooser_bsm_price) * highvol_flag,
        "bsm_x_bear": float(chooser_bsm_price) * bear_flag,
        "vix": float(vix),
        "ret_kurt_10": float(row.get("ret_kurt_10", 0.0) if pd.notna(row.get("ret_kurt_10", np.nan)) else 0.0),
        "vol_20": float(row.get("vol_20", 0.0) if pd.notna(row.get("vol_20", np.nan)) else 0.0),
        "close": float(row.get("close", 0.0)),
        "open": float(row.get("open", row.get("close", 0.0))),
        "vol_60": float(row.get("vol_60", 0.0) if pd.notna(row.get("vol_60", np.nan)) else 0.0),
        "news_sent_ema7": float(news_sent_ema7),
        "rv_20": float(row.get("rv_20", 0.0) if pd.notna(row.get("rv_20", np.nan)) else 0.0),
        "return": float(row.get("return", 0.0) if pd.notna(row.get("return", np.nan)) else 0.0),
        "low": float(row.get("low", row.get("close", 0.0))),
        "rf_daily": float(rf_rate / 252.0),
        "vol_5": float(row.get("vol_5", 0.0) if pd.notna(row.get("vol_5", np.nan)) else 0.0),
        "high": float(row.get("high", row.get("close", 0.0))),
        "ma_5": float(row.get("ma_5", row.get("close", 0.0)) if pd.notna(row.get("ma_5", np.nan)) else row.get("close", 0.0)),
        "ma_20": float(row.get("ma_20", row.get("close", 0.0)) if pd.notna(row.get("ma_20", np.nan)) else row.get("close", 0.0)),
    }
    return features
