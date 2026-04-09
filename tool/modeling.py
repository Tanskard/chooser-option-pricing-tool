from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .features import latest_feature_row

ARTIFACT_DIRNAME = "artifacts"
DEFAULT_FEATURES = [
    "chooser_bsm_price",
    "bsm_x_highvol",
    "bsm_x_bear",
    "vix",
    "ret_kurt_10",
    "vol_20",
    "close",
    "open",
    "vol_60",
    "news_sent_ema7",
    "rv_20",
    "return",
    "low",
    "rf_daily",
    "vol_5",
]


@dataclass
class ModelBundle:
    model: Pipeline
    features: List[str]
    metrics: Dict[str, float]
    interval_low: float
    interval_high: float


def build_residual_rf(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _prepare_training_frame(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    date_col = "date" if "date" in df.columns else "trade_date" if "trade_date" in df.columns else None
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col).reset_index(drop=True)
    if "market_price" not in df.columns or "chooser_bsm_price" not in df.columns:
        raise ValueError("Training csv must contain market_price and chooser_bsm_price.")

    if "return" not in df.columns and "close" in df.columns:
        df["return"] = np.log(df["close"] / df["close"].shift(1))
    for w in (5, 20, 60):
        vol_col = f"vol_{w}"
        if vol_col not in df.columns and "return" in df.columns:
            df[vol_col] = df["return"].rolling(w).std()
    if "rv_20" not in df.columns and "return" in df.columns:
        df["rv_20"] = np.sqrt((df["return"] ** 2).rolling(20).mean())
    if "ret_kurt_10" not in df.columns and "return" in df.columns:
        df["ret_kurt_10"] = df["return"].rolling(10).kurt()
    if "vix" not in df.columns:
        df["vix"] = 20.0
    if "rf_rate" not in df.columns:
        df["rf_rate"] = 0.04
    if "rf_daily" not in df.columns:
        df["rf_daily"] = df["rf_rate"] / 252.0
    if "news_sent_ema7" not in df.columns:
        df["news_sent_ema7"] = 0.0
    if "open" not in df.columns:
        df["open"] = df["close"]
    if "high" not in df.columns:
        df["high"] = df[[c for c in ["open", "close"] if c in df.columns]].max(axis=1)
    if "low" not in df.columns:
        df["low"] = df[[c for c in ["open", "close"] if c in df.columns]].min(axis=1)

    ret20 = df["return"].rolling(20).sum() if "return" in df.columns else pd.Series(0.0, index=df.index)
    df["bear"] = (ret20 <= 0).astype(float)
    vol20_median = df["vol_20"].median(skipna=True) if "vol_20" in df.columns else 0.0
    df["highvol"] = (df["vol_20"] > vol20_median).astype(float) if "vol_20" in df.columns else 0.0
    df["bsm_x_highvol"] = df["chooser_bsm_price"] * df["highvol"]
    df["bsm_x_bear"] = df["chooser_bsm_price"] * df["bear"]
    df["residual_target"] = df["market_price"] - df["chooser_bsm_price"]
    return df


def train_and_save_model(
    csv_path: str | Path,
    output_dir: str | Path,
    features: Optional[Iterable[str]] = None,
    split_ratio: float = 0.7,
) -> Dict[str, float]:
    df = _prepare_training_frame(csv_path)
    feature_list = [f for f in (features or DEFAULT_FEATURES) if f in df.columns]
    if "chooser_bsm_price" not in feature_list:
        feature_list = ["chooser_bsm_price"] + feature_list

    model_df = df.dropna(subset=feature_list + ["residual_target"]).copy()
    split_idx = int(len(model_df) * split_ratio)
    train_df = model_df.iloc[:split_idx].copy()
    valid_df = model_df.iloc[split_idx:].copy()
    if len(valid_df) < 20:
        raise ValueError("Validation set is too small. Please use a longer history file.")

    X_train = train_df[feature_list]
    y_train = train_df["residual_target"]
    X_valid = valid_df[feature_list]
    y_valid = valid_df["residual_target"]

    pipe = build_residual_rf()
    pipe.fit(X_train, y_train)
    pred_resid = pipe.predict(X_valid)
    pred_price = valid_df["chooser_bsm_price"].values + pred_resid
    true_price = valid_df["market_price"].values

    abs_err = pred_price - true_price
    metrics = {
        "valid_mae": float(mean_absolute_error(true_price, pred_price)),
        "valid_rmse": float(mean_squared_error(true_price, pred_price) ** 0.5),
        "valid_r2": float(r2_score(true_price, pred_price)),
        "interval_low": float(np.quantile(abs_err, 0.05)),
        "interval_high": float(np.quantile(abs_err, 0.95)),
        "n_train": int(len(train_df)),
        "n_valid": int(len(valid_df)),
    }

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    artifact_dir = outdir / ARTIFACT_DIRNAME
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, artifact_dir / "residual_rf_screened.joblib")
    (artifact_dir / "features.json").write_text(json.dumps(feature_list, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def load_bundle(base_dir: str | Path) -> Optional[ModelBundle]:
    artifact_dir = Path(base_dir) / ARTIFACT_DIRNAME
    model_path = artifact_dir / "residual_rf_screened.joblib"
    feat_path = artifact_dir / "features.json"
    metric_path = artifact_dir / "metrics.json"
    if not (model_path.exists() and feat_path.exists() and metric_path.exists()):
        return None
    model = joblib.load(model_path)
    features = json.loads(feat_path.read_text(encoding="utf-8"))
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    return ModelBundle(
        model=model,
        features=features,
        metrics=metrics,
        interval_low=float(metrics.get("interval_low", -metrics.get("valid_rmse", 1.0))),
        interval_high=float(metrics.get("interval_high", metrics.get("valid_rmse", 1.0))),
    )


def predict_residual_price(
    bundle: Optional[ModelBundle],
    history_df: pd.DataFrame,
    *,
    chooser_bsm_price: float,
    vix: float,
    rf_rate: float,
    news_sent_ema7: float = 0.0,
) -> Dict[str, float]:
    if bundle is None:
        return {
            "residual_pred": 0.0,
            "ml_price": chooser_bsm_price,
            "interval_low": chooser_bsm_price,
            "interval_high": chooser_bsm_price,
        }

    feature_row = latest_feature_row(
        history_df,
        chooser_bsm_price=chooser_bsm_price,
        vix=vix,
        rf_rate=rf_rate,
        news_sent_ema7=news_sent_ema7,
    )
    x = pd.DataFrame([{f: feature_row.get(f, np.nan) for f in bundle.features}])
    resid_pred = float(bundle.model.predict(x)[0])
    ml_price = float(chooser_bsm_price + resid_pred)
    return {
        "residual_pred": resid_pred,
        "ml_price": ml_price,
        "interval_low": ml_price + bundle.interval_low,
        "interval_high": ml_price + bundle.interval_high,
    }
