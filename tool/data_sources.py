from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd


def fetch_market_snapshot(symbol: str = "JPM", period: str = "6mo") -> Tuple[pd.DataFrame, Dict[str, float], Optional[pd.DataFrame]]:
    history = None
    option_chain = None
    spot = float("nan")
    open_px = high_px = low_px = float("nan")
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period, auto_adjust=False)
        if hist.empty:
            raise ValueError("No history returned from yfinance.")
        hist = hist.reset_index().rename(columns={"Date": "date"})
        hist.columns = [c.lower() for c in hist.columns]
        history = hist[[c for c in ["date", "open", "high", "low", "close", "volume"] if c in hist.columns]].copy()
        last = history.iloc[-1]
        spot = float(last["close"])
        open_px = float(last.get("open", spot))
        high_px = float(last.get("high", spot))
        low_px = float(last.get("low", spot))

        expiries = list(getattr(ticker, "options", []) or [])
        if expiries:
            nearest = expiries[0]
            chain = ticker.option_chain(nearest)
            calls = chain.calls.copy()
            puts = chain.puts.copy()
            calls["option_type"] = "call"
            puts["option_type"] = "put"
            option_chain = pd.concat([calls, puts], ignore_index=True)
            option_chain["expiry"] = nearest
    except Exception:
        pass

    snapshot = {
        "spot": spot,
        "open": open_px,
        "high": high_px,
        "low": low_px,
    }

    snapshot["vix"] = fetch_vix()
    snapshot["rf_rate"] = fetch_rf_rate()
    return history, snapshot, option_chain


def fetch_vix() -> float:
    try:
        import yfinance as yf
        vix = yf.Ticker("^VIX").history(period="7d")
        if not vix.empty:
            return float(vix["Close"].dropna().iloc[-1])
    except Exception:
        pass

    try:
        from pandas_datareader import data as web
        end = datetime.today()
        start = end - timedelta(days=14)
        df = web.DataReader("VIXCLS", "fred", start, end)
        s = df.iloc[:, 0].dropna()
        if not s.empty:
            return float(s.iloc[-1])
    except Exception:
        pass
    return 20.0


def fetch_rf_rate() -> float:
    try:
        from pandas_datareader import data as web
        end = datetime.today()
        start = end - timedelta(days=14)
        df = web.DataReader("DGS1", "fred", start, end)
        s = df.iloc[:, 0].dropna()
        if not s.empty:
            return float(s.iloc[-1]) / 100.0
    except Exception:
        pass
    return 0.04
