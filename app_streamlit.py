import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from pandas_datareader import data as web


# =========================
# 基础路径
# =========================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


# =========================
# 数学工具
# =========================
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# =========================
# BSM 及 Chooser Option 定价
# =========================
def bsm_d1_d2(S: float, K: float, r: float, q: float, sigma: float, T: float):
    if S <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        return np.nan, np.nan
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def bsm_call(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0:
        return math.exp(-r * T) * max(S * math.exp((r - q) * T) - K, 0.0)
    d1, d2 = bsm_d1_d2(S, K, r, q, sigma, T)
    return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def bsm_put(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    if T <= 0:
        return max(K - S, 0.0)
    if sigma <= 0:
        return math.exp(-r * T) * max(K - S * math.exp((r - q) * T), 0.0)
    d1, d2 = bsm_d1_d2(S, K, r, q, sigma, T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)


def chooser_bsm_price(S: float, K: float, r: float, q: float, sigma: float, Tc: float, T: float) -> float:
    """
    演示版 chooser 近似：
    chooser ≈ call(T) + put(Tc)
    """
    if S <= 0 or K <= 0 or sigma <= 0 or Tc <= 0 or T <= 0 or Tc > T:
        return np.nan
    call_val = bsm_call(S, K, r, q, sigma, T)
    put_tc = bsm_put(S, K, r, q, sigma, Tc)
    return call_val + put_tc


def chooser_greeks_fd(S: float, K: float, r: float, q: float, sigma: float, Tc: float, T: float):
    base = chooser_bsm_price(S, K, r, q, sigma, Tc, T)
    if np.isnan(base):
        return {"price": np.nan, "delta": np.nan, "gamma": np.nan, "vega": np.nan, "rho": np.nan, "theta": np.nan}

    ds = max(1e-3, 0.01 * S)
    dv = 1e-4
    dr = 1e-4
    dt = 1 / 365

    up = chooser_bsm_price(S + ds, K, r, q, sigma, Tc, T)
    down = chooser_bsm_price(max(1e-6, S - ds), K, r, q, sigma, Tc, T)

    delta = (up - down) / (2 * ds)
    gamma = (up - 2 * base + down) / (ds ** 2)

    v_up = chooser_bsm_price(S, K, r, q, sigma + dv, Tc, T)
    v_down = chooser_bsm_price(S, K, r, q, max(1e-6, sigma - dv), Tc, T)
    vega = (v_up - v_down) / (2 * dv)

    r_up = chooser_bsm_price(S, K, r + dr, q, sigma, Tc, T)
    r_down = chooser_bsm_price(S, K, r - dr, q, sigma, Tc, T)
    rho = (r_up - r_down) / (2 * dr)

    Tc2 = max(1e-6, Tc - dt)
    T2 = max(Tc2 + 1e-6, T - dt)
    theta_forward = chooser_bsm_price(S, K, r, q, sigma, Tc2, T2)
    theta = (theta_forward - base) / dt

    return {
        "price": base,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "rho": rho,
        "theta": theta,
    }


# =========================
# 模型工件加载
# =========================
def get_model_expected_features(model):
    """
    优先从模型自身读取 feature_names_in_
    """
    if model is None:
        return []

    # pipeline 本身
    if hasattr(model, "feature_names_in_"):
        try:
            return list(model.feature_names_in_)
        except Exception:
            pass

    # pipeline 里的最终 estimator
    if hasattr(model, "named_steps"):
        for _, step in model.named_steps.items():
            if hasattr(step, "feature_names_in_"):
                try:
                    return list(step.feature_names_in_)
                except Exception:
                    pass

    return []


@st.cache_resource
def load_artifacts():
    artifacts = {
        "model": None,
        "feature_columns": [],
        "metrics": {},
        "interval_low": None,
        "interval_high": None,
        "model_path": None,
        "load_note": "",
    }

    if not ARTIFACT_DIR.exists():
        artifacts["load_note"] = "artifacts 目录不存在"
        return artifacts

    # 1. 先加载模型
    for p in ARTIFACT_DIR.iterdir():
        if p.suffix.lower() in [".joblib", ".pkl"]:
            try:
                artifacts["model"] = joblib.load(p)
                artifacts["model_path"] = str(p)
                break
            except Exception as e:
                artifacts["load_note"] = f"模型加载失败: {e}"

    # 2. metrics
    metrics_file = ARTIFACT_DIR / "metrics.json"
    if metrics_file.exists():
        try:
            artifacts["metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    # 3. 优先取模型自身的 feature_names_in_
    model_features = get_model_expected_features(artifacts["model"])
    if model_features:
        artifacts["feature_columns"] = model_features
    else:
        feature_file = ARTIFACT_DIR / "feature_columns.json"
        if feature_file.exists():
            try:
                artifacts["feature_columns"] = json.loads(feature_file.read_text(encoding="utf-8"))
            except Exception:
                pass

    # 4. interval
    interval_file = ARTIFACT_DIR / "interval.json"
    if interval_file.exists():
        try:
            interval_data = json.loads(interval_file.read_text(encoding="utf-8"))
            artifacts["interval_low"] = interval_data.get("interval_low")
            artifacts["interval_high"] = interval_data.get("interval_high")
        except Exception:
            pass

    # 兼容 interval 写在 metrics.json
    if artifacts["interval_low"] is None:
        artifacts["interval_low"] = artifacts["metrics"].get("interval_low")
    if artifacts["interval_high"] is None:
        artifacts["interval_high"] = artifacts["metrics"].get("interval_high")

    return artifacts


# =========================
# 市场快照抓取
# =========================
def fetch_latest_spot(ticker: str):
    try:
        hist = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        if hist is not None and len(hist) > 0:
            s = hist["Close"].dropna()
            if len(s) > 0:
                return float(s.iloc[-1])
    except Exception:
        pass
    return None


def fetch_latest_vix():
    try:
        hist = yf.Ticker("^VIX").history(period="5d", interval="1d", auto_adjust=False)
        if hist is not None and len(hist) > 0:
            s = hist["Close"].dropna()
            if len(s) > 0:
                return float(s.iloc[-1])
    except Exception:
        pass
    return None


def fetch_latest_r():
    try:
        df = web.DataReader("DGS1", "fred", "2025-01-01")
        df = df.dropna()
        if len(df) > 0:
            return float(df.iloc[-1, 0]) / 100.0
    except Exception:
        pass
    return None


def get_market_snapshot(ticker: str):
    return {
        "ticker": ticker,
        "spot": fetch_latest_spot(ticker),
        "vix": fetch_latest_vix(),
        "r": fetch_latest_r(),
    }


# =========================
# 特征构造
# =========================
def raw_feature_pool(
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    Tc: float,
    T: float,
    vix: float,
    news_sent_ema7: float,
    bsm_price: float,
):
    d1, d2 = bsm_d1_d2(S, K, r, q, sigma, max(T, 1e-6))

    feature_dict = {
        "spot": S,
        "S": S,
        "close": S,
        "open": S,
        "high": S,
        "low": S,
        "strike": K,
        "K": K,
        "rf_rate": r,
        "rf_daily": r / 252.0,
        "q": q,
        "sigma": sigma,
        "vol_20": sigma,
        "vol_60": sigma,
        "vol_5": sigma,
        "rv_20": sigma,
        "rv_10": sigma,
        "rv_5": sigma,
        "vix": vix,
        "vix_change": 0.0,
        "news_sent_ema7": news_sent_ema7,
        "news_sent_mean": news_sent_ema7,
        "news_sent_std": 0.0,
        "chooser_bsm_price": bsm_price,
        "return": 0.0,
        "jump_size": abs(sigma * S * 0.1),
        "jump_count_5": 0.0,
        "jump_flag": 1.0 if sigma >= 0.35 else 0.0,
        "ret_kurt_20": 0.0,
        "ret_kurt_10": 0.0,
        "ret_skew_20": 0.0,
        "ret_skew_10": 0.0,
        "ma_5": S,
        "ma_20": S,
        "vol_20_lag1": sigma,
        "vix_lag1": vix,
        "rf_rate_lag1": r,
        "highvol": 1.0 if sigma >= 0.3 else 0.0,
        "bear": 0.0,
        "T": T,
        "Tc": Tc,
        "tau": T,
        "tc": Tc,
        "d1": d1 if not np.isnan(d1) else 0.0,
        "d2": d2 if not np.isnan(d2) else 0.0,
        "moneyness": S / K if K > 0 else 0.0,
        "log_moneyness": math.log(S / K) if S > 0 and K > 0 else 0.0,
    }

    feature_dict["bsm_x_bear"] = feature_dict["chooser_bsm_price"] * feature_dict["bear"]
    feature_dict["bsm_x_highvol"] = feature_dict["chooser_bsm_price"] * feature_dict["highvol"]

    return feature_dict


def build_feature_row(
    expected_columns: list[str],
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    Tc: float,
    T: float,
    vix: float,
    news_sent_ema7: float,
    bsm_price: float,
) -> pd.DataFrame:
    pool = raw_feature_pool(S, K, r, q, sigma, Tc, T, vix, news_sent_ema7, bsm_price)

    if not expected_columns:
        return pd.DataFrame([pool])

    row = {}
    for col in expected_columns:
        row[col] = pool.get(col, 0.0)

    X = pd.DataFrame([row], columns=expected_columns)
    return X


def predict_residual_adjustment(
    model,
    expected_columns: list[str],
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    Tc: float,
    T: float,
    vix: float,
    news_sent_ema7: float,
    bsm_price: float,
):
    if model is None:
        return 0.0, None

    X = build_feature_row(
        expected_columns=expected_columns,
        S=S,
        K=K,
        r=r,
        q=q,
        sigma=sigma,
        Tc=Tc,
        T=T,
        vix=vix,
        news_sent_ema7=news_sent_ema7,
        bsm_price=bsm_price,
    )

    try:
        pred = model.predict(X)[0]
        return float(pred), None
    except Exception as e:
        return 0.0, str(e)


# =========================
# 可视化
# =========================
def build_price_sensitivity_heatmap(K, r, q, Tc, T, vix, news_sent_ema7, artifacts):
    spot_grid = np.linspace(0.8 * K, 1.2 * K, 20)
    sigma_grid = np.linspace(0.10, 0.60, 20)

    z = []
    for sig in sigma_grid:
        row = []
        for s in spot_grid:
            bsm_val = chooser_bsm_price(s, K, r, q, sig, Tc, T)
            residual, _ = predict_residual_adjustment(
                artifacts["model"],
                artifacts["feature_columns"],
                s, K, r, q, sig, Tc, T, vix, news_sent_ema7, bsm_val
            )
            row.append(bsm_val + residual)
        z.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            x=spot_grid,
            y=sigma_grid,
            z=z,
            colorscale="Viridis",
            colorbar_title="Price",
        )
    )
    fig.update_layout(
        title="参数敏感性热图（Spot × Sigma）",
        xaxis_title="Spot",
        yaxis_title="Sigma",
        height=500,
    )
    return fig


def build_price_trend_chart(S, K, r, q, sigma, Tc, T, vix, news_sent_ema7, artifacts):
    spot_range = np.linspace(0.8 * S, 1.2 * S, 40)
    bsm_vals = []
    ml_vals = []

    for s in spot_range:
        bsm_val = chooser_bsm_price(s, K, r, q, sigma, Tc, T)
        residual, _ = predict_residual_adjustment(
            artifacts["model"],
            artifacts["feature_columns"],
            s, K, r, q, sigma, Tc, T, vix, news_sent_ema7, bsm_val
        )
        bsm_vals.append(bsm_val)
        ml_vals.append(bsm_val + residual)

    df = pd.DataFrame({
        "Spot": spot_range,
        "BSM": bsm_vals,
        "BSM + Residual RF": ml_vals,
    })

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Spot"], y=df["BSM"], mode="lines", name="BSM"))
    fig.add_trace(go.Scatter(x=df["Spot"], y=df["BSM + Residual RF"], mode="lines", name="BSM + Residual RF"))
    fig.update_layout(
        title="价格趋势（随 Spot 变化）",
        xaxis_title="Spot",
        yaxis_title="Option Price",
        height=500,
    )
    return fig


def build_metrics_panel(metrics: dict):
    if not metrics:
        return pd.DataFrame({"metric": [], "value": []})
    return pd.DataFrame([{"metric": k, "value": v} for k, v in metrics.items()])


# =========================
# Session 初始化
# =========================
def init_state():
    if "ticker" not in st.session_state:
        st.session_state["ticker"] = "JPM"
    if "spot" not in st.session_state:
        st.session_state["spot"] = 150.0
    if "strike" not in st.session_state:
        st.session_state["strike"] = 150.0
    if "r" not in st.session_state:
        st.session_state["r"] = 0.04
    if "q" not in st.session_state:
        st.session_state["q"] = 0.02
    if "sigma" not in st.session_state:
        st.session_state["sigma"] = 0.25
    if "tc" not in st.session_state:
        st.session_state["tc"] = 0.50
    if "t" not in st.session_state:
        st.session_state["t"] = 1.00
    if "vix" not in st.session_state:
        st.session_state["vix"] = 20.0
    if "news_sent_ema7" not in st.session_state:
        st.session_state["news_sent_ema7"] = 0.0
    if "snapshot_debug" not in st.session_state:
        st.session_state["snapshot_debug"] = {}
    if "predict_debug" not in st.session_state:
        st.session_state["predict_debug"] = ""
    if "ml_error" not in st.session_state:
        st.session_state["ml_error"] = ""


# =========================
# 页面
# =========================
st.set_page_config(page_title="Chooser Pricing Tool", layout="wide")
init_state()
artifacts = load_artifacts()

st.title("Chooser Option 双模型定价工具")
st.caption("基于 BSM 理论基准 + Residual RF 修正模型的可部署定价工具")

# 侧边栏
with st.sidebar:
    st.header("市场数据与模型管理")

    ticker_map = {"摩根大通": "JPM"}
    ticker_label = st.selectbox("标的股票", list(ticker_map.keys()))
    st.session_state["ticker"] = ticker_map[ticker_label]

    if st.button("刷新市场快照"):
        snapshot = get_market_snapshot(st.session_state["ticker"])
        st.session_state["snapshot_debug"] = snapshot

        if snapshot["spot"] is not None:
            st.session_state["spot"] = float(snapshot["spot"])
            st.session_state["strike"] = float(snapshot["spot"])
        if snapshot["vix"] is not None:
            st.session_state["vix"] = float(snapshot["vix"])
        if snapshot["r"] is not None:
            st.session_state["r"] = float(snapshot["r"])

        st.success("市场快照已更新")
        st.write("最新快照：", snapshot)
        st.rerun()

    st.markdown("---")
    uploaded = st.file_uploader("上传训练数据 CSV（可选，用于重新训练残差模型）", type=["csv"])
    if st.button("基于上传 CSV 训练/覆盖本地残差模型"):
        if uploaded is None:
            st.warning("请先上传 CSV。")
        else:
            save_path = BASE_DIR / "_uploaded_train.csv"
            with open(save_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.info("CSV 已上传。请在命令行中运行训练脚本重新生成 artifacts。")

    st.markdown("---")
    st.subheader("模型状态")
    if artifacts["model"] is not None:
        st.success("已加载本地残差模型")
        if artifacts["model_path"]:
            st.caption(f"模型文件：{artifacts['model_path']}")
    else:
        st.warning("未发现本地残差模型，将仅使用 BSM 定价。")

    if artifacts["feature_columns"]:
        st.caption(f"模型期望特征数：{len(artifacts['feature_columns'])}")

    if st.session_state["snapshot_debug"]:
        st.caption("调试快照（最近一次刷新结果）")
        st.json(st.session_state["snapshot_debug"])

    if st.session_state["ml_error"]:
        st.caption("ML 预测调试信息")
        st.error(st.session_state["ml_error"])


# 参数输入区
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("1. 实时数据接入与参数输入")
    spot = st.number_input("Spot (S0)", min_value=0.01, step=1.0, key="spot")
    strike = st.number_input("Strike (K)", min_value=0.01, step=1.0, key="strike")
    sigma = st.number_input("年化波动率 sigma", min_value=0.0001, max_value=5.0, step=0.01, key="sigma")

with c2:
    st.write("")
    r = st.number_input("无风险利率 r", min_value=-0.10, max_value=1.0, step=0.005, key="r")
    q = st.number_input("股息率 q", min_value=0.0, max_value=1.0, step=0.005, key="q")
    vix = st.number_input("VIX", min_value=0.0, max_value=200.0, step=0.1, key="vix")

with c3:
    st.write("")
    tc = st.number_input("选择时点 Tc（年）", min_value=0.0001, max_value=10.0, step=0.05, key="tc")
    t = st.number_input("到期时间 T（年）", min_value=0.0001, max_value=10.0, step=0.05, key="t")
    news_sent_ema7 = st.number_input("新闻情绪 EMA7（可选）", min_value=-1.0, max_value=1.0, step=0.01, key="news_sent_ema7")

# 合法性检查
valid_input = True
error_msg = None
if tc >= t:
    valid_input = False
    error_msg = "必须满足 Tc < T。"
if spot <= 0 or strike <= 0 or sigma <= 0:
    valid_input = False
    error_msg = "Spot、Strike、sigma 必须为正。"

if not valid_input:
    st.error(error_msg)
    st.stop()

# 定价
bsm_price = chooser_bsm_price(spot, strike, r, q, sigma, tc, t)
residual_adj, ml_error = predict_residual_adjustment(
    artifacts["model"],
    artifacts["feature_columns"],
    spot, strike, r, q, sigma, tc, t, vix, news_sent_ema7, bsm_price
)
st.session_state["ml_error"] = ml_error or ""

ml_price = bsm_price + residual_adj

interval_low = artifacts["interval_low"]
interval_high = artifacts["interval_high"]
if interval_low is None:
    interval_low = -0.50
if interval_high is None:
    interval_high = 0.50

ml_low = ml_price + interval_low
ml_high = ml_price + interval_high

greeks = chooser_greeks_fd(spot, strike, r, q, sigma, tc, t)

# 输出区
st.markdown("---")
o1, o2, o3, o4 = st.columns(4)
o1.metric("BSM Chooser 价格", f"{bsm_price:.4f}")
o2.metric("Residual RF 修正后价格", f"{ml_price:.4f}", delta=f"{ml_price - bsm_price:+.4f}")
o3.metric("误差区间下界", f"{ml_low:.4f}")
o4.metric("误差区间上界", f"{ml_high:.4f}")

st.info(
    f"说明：BSM 为理论基准价格；Residual RF 为局部误差修正价格；"
    f"当前修正幅度为 {ml_price - bsm_price:+.4f}。"
)

# Greeks
st.subheader("Greeks（有限差分）")
greek_df = pd.DataFrame([greeks])
st.dataframe(greek_df, width="stretch", hide_index=True)

# 可视化
st.markdown("---")
st.header("3. 可视化")
tab1, tab2, tab3 = st.tabs(["价格趋势", "参数敏感性热图", "模型性能仪表盘"])

with tab1:
    fig_trend = build_price_trend_chart(spot, strike, r, q, sigma, tc, t, vix, news_sent_ema7, artifacts)
    st.plotly_chart(fig_trend, width="stretch")

with tab2:
    fig_heat = build_price_sensitivity_heatmap(strike, r, q, tc, t, vix, news_sent_ema7, artifacts)
    st.plotly_chart(fig_heat, width="stretch")

with tab3:
    st.subheader("模型性能指标")
    metrics_df = build_metrics_panel(artifacts["metrics"])
    if len(metrics_df) > 0:
        st.dataframe(metrics_df, width="stretch", hide_index=True)
        plot_df = metrics_df[metrics_df["metric"].isin(["valid_mae", "valid_rmse", "valid_r2"])].copy()
        if len(plot_df) > 0:
            fig_metrics = px.bar(plot_df, x="metric", y="value", title="验证集性能指标")
            st.plotly_chart(fig_metrics, width="stretch")
    else:
        st.warning("未找到 metrics.json，暂时无法展示模型性能指标。")