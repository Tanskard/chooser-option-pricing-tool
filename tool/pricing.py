from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _validate_inputs(S: float, K: float, sigma: float, T: float, Tc: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError(f"S and K must be > 0, got S={S}, K={K}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got sigma={sigma}")
    if not (0 < Tc < T):
        raise ValueError(f"Need 0 < Tc < T, got Tc={Tc}, T={T}")


def bsm_d1_d2(S: float, K: float, r: float, q: float, sigma: float, T: float) -> tuple[float, float]:
    if T <= 0 or sigma <= 0:
        return float("inf"), float("inf")
    vol_sqrt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt
    d2 = d1 - vol_sqrt
    return d1, d2


def bsm_call(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0:
        ST = S * math.exp((r - q) * T)
        return math.exp(-r * T) * max(ST - K, 0.0)
    d1, d2 = bsm_d1_d2(S, K, r, q, sigma, T)
    return S * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)


def bsm_put(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    if T <= 0:
        return max(K - S, 0.0)
    if sigma <= 0:
        ST = S * math.exp((r - q) * T)
        return math.exp(-r * T) * max(K - ST, 0.0)
    d1, d2 = bsm_d1_d2(S, K, r, q, sigma, T)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * math.exp(-q * T) * _norm_cdf(-d1)


def chooser_bsm_closed_form(S0: float, K: float, r: float, q: float, sigma: float, Tc: float, T: float) -> float:
    _validate_inputs(S0, K, sigma, T, Tc)
    if sigma == 0:
        ST = S0 * math.exp((r - q) * T)
        payoff = max(ST - K, K - ST)
        return math.exp(-r * T) * payoff

    s_star = K * math.exp(-(r - q) * (T - Tc))
    d1s, d2s = bsm_d1_d2(S0, s_star, r, q, sigma, Tc)
    p0 = bsm_put(S0, K, r, q, sigma, T)
    return p0 + S0 * math.exp(-q * T) * _norm_cdf(d1s) - K * math.exp(-r * T) * _norm_cdf(d2s)


def finite_diff_greeks(S0: float, K: float, r: float, q: float, sigma: float, Tc: float, T: float) -> Dict[str, float]:
    base = chooser_bsm_closed_form(S0, K, r, q, sigma, Tc, T)
    ds = max(0.01 * S0, 0.1)
    dv = 1e-4
    dr = 1e-4
    dt = 1 / 365

    up_s = chooser_bsm_closed_form(S0 + ds, K, r, q, sigma, Tc, T)
    down_s = chooser_bsm_closed_form(max(S0 - ds, 1e-8), K, r, q, sigma, Tc, T)
    delta = (up_s - down_s) / (2 * ds)
    gamma = (up_s - 2 * base + down_s) / (ds ** 2)

    up_v = chooser_bsm_closed_form(S0, K, r, q, sigma + dv, Tc, T)
    down_v = chooser_bsm_closed_form(S0, K, r, q, max(sigma - dv, 1e-8), Tc, T)
    vega = (up_v - down_v) / (2 * dv)

    up_r = chooser_bsm_closed_form(S0, K, r + dr, q, sigma, Tc, T)
    down_r = chooser_bsm_closed_form(S0, K, r - dr, q, sigma, Tc, T)
    rho = (up_r - down_r) / (2 * dr)

    shorter_T = max(T - dt, Tc + 1e-6)
    shorter_Tc = min(Tc, shorter_T - 1e-6)
    theta = (chooser_bsm_closed_form(S0, K, r, q, sigma, shorter_Tc, shorter_T) - base) / dt

    return {
        "price": base,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "rho": rho,
        "theta": theta,
    }


def sensitivity_grid(
    *,
    K: float,
    r: float,
    q: float,
    sigma_values: Iterable[float],
    spot_values: Iterable[float],
    Tc: float,
    T: float,
) -> np.ndarray:
    sigmas = list(sigma_values)
    spots = list(spot_values)
    grid = np.zeros((len(sigmas), len(spots)))
    for i, sig in enumerate(sigmas):
        for j, s0 in enumerate(spots):
            grid[i, j] = chooser_bsm_closed_form(s0, K, r, q, sig, Tc, T)
    return grid


@dataclass
class ChooserInputs:
    spot: float
    strike: float
    rf_rate: float
    dividend_yield: float
    sigma: float
    choose_time: float
    maturity: float
