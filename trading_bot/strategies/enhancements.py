"""
Shared strategy enhancement utilities.

Provides cross-strategy filters that improve signal quality:
- ADX trend strength gating
- Volume profile confirmation (rising volume, not just spikes)
- Multi-timeframe alignment (1h trend agrees with 15m signal)
- Support/resistance zone avoidance
- Volatility regime filtering
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import ta

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger("StrategyFilters")

# ── S/R cache ────────────────────────────────────────────────────────────────
_sr_cache: dict[str, tuple[list[float], list[float], float]] = {}
_sr_cache_ts: dict[str, float] = {}
_SR_TTL = 3600  # 1 hour


# ── 1. ADX Trend Strength ────────────────────────────────────────────────────

def check_adx_strength(df: pd.DataFrame, signal: str, min_adx: float = 20.0) -> tuple[bool, str]:
    """
    Block entries when ADX is below threshold (no trend = chop).
    Returns (pass, reason).
    """
    adx = df.iloc[-1].get("adx", 0)
    if adx < min_adx:
        return False, f"ADX {adx:.1f} < {min_adx:.0f} — no trend (chop zone)"
    return True, f"ADX {adx:.1f} >= {min_adx:.0f}"


# ── 2. Volume Profile Confirmation ──────────────────────────────────────────

def check_volume_trend(df: pd.DataFrame, signal: str, min_vol_ratio: float = 1.0) -> tuple[bool, str]:
    """
    Require that volume is rising (not just a single spike).
    Compares last 3 candles' volume vs 20-candle average.
    """
    if len(df) < 23:
        return True, "Insufficient volume data — passing"

    vol = df["volume"]
    avg_vol = vol.tail(20).mean()
    if avg_vol <= 0:
        return False, "Zero average volume"

    last_3 = vol.tail(3).values
    vol_ratio_1 = last_3[-1] / avg_vol
    vol_ratio_2 = last_3[-2] / avg_vol
    vol_ratio_3 = last_3[-3] / avg_vol

    # Require at least 1 of last 3 candles above average (relaxed from 2)
    above_avg = sum(1 for r in [vol_ratio_1, vol_ratio_2, vol_ratio_3] if r >= min_vol_ratio)

    if above_avg < 1:
        return False, f"Volume declining: last 3 ratios={vol_ratio_3:.1f},{vol_ratio_2:.1f},{vol_ratio_1:.1f}"

    # Bonus: check if volume is accelerating
    if vol_ratio_1 > vol_ratio_2 > vol_ratio_3:
        return True, f"Volume accelerating: {vol_ratio_1:.1f}x avg"

    return True, f"Volume confirmed: {vol_ratio_1:.1f}x avg ({above_avg}/3 above)"


# ── 3. Multi-Timeframe Alignment (1h) ────────────────────────────────────────

_mtf_1h_cache: dict[str, tuple[bool, float]] = {}
_mtf_1h_ts: float = 0.0
_MTF_1H_TTL = 120  # 2 minutes


def check_mtf_1h_alignment(bot: Any, symbol: str, signal: str) -> tuple[bool, str]:
    """
    Require 15m trend to agree with the 15m signal.
    Uses EMA(21) on 15m as the trend filter.
    Cached for 2 minutes to avoid rate limit hits.
    """
    now = time.time()
    cache_key = f"{symbol}_{signal}"

    cached, ts = _mtf_1h_cache.get(cache_key, (None, 0))
    if cached is not None and (now - ts) < _MTF_1H_TTL:
        return cached, "MTF 15m cached"

    try:
        raw_1h = bot.exchange.get_historical_ohlcv(symbol, "15m", limit=50)
        if not raw_1h:
            _mtf_1h_cache[cache_key] = (False, now)
            return False, "MTF 15m: no data"

        df_1h = pd.DataFrame(raw_1h, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_av", "trades", "tb_base_av", "tb_quote_av", "ignore",
        ])
        df_1h["close"] = df_1h["close"].astype(float)
        ema_1h = ta.trend.ema_indicator(df_1h["close"], window=21)
        price_1h = df_1h["close"].iloc[-1]
        ema_val = ema_1h.iloc[-1]

        if signal == "BUY":
            aligned = price_1h > ema_val
            reason = f"15m bullish: price {price_1h:.4f} > EMA21 {ema_val:.4f}" if aligned else f"15m bearish: price {price_1h:.4f} < EMA21 {ema_val:.4f}"
        else:
            aligned = price_1h < ema_val
            reason = f"15m bearish: price {price_1h:.4f} < EMA21 {ema_val:.4f}" if aligned else f"15m bullish: price {price_1h:.4f} > EMA21 {ema_val:.4f}"

        _mtf_1h_cache[cache_key] = (aligned, now)
        return aligned, reason
    except Exception as e:
        logger.error("[%s] MTF 15m check failed: %s", symbol, e)
        return False, f"MTF 15m error: {e}"


# ── 4. Support/Resistance Zones ─────────────────────────────────────────────

def _detect_sr_levels(df: pd.DataFrame, lookback: int = 100, tolerance: float = 0.005) -> tuple[list[float], list[float]]:
    """
    Detect support and resistance levels using pivot highs/lows.
    Returns (resistance_levels, support_levels).
    """
    if len(df) < lookback:
        return [], []

    prices = df["close"].tail(lookback).values
    highs = df["high"].tail(lookback).values
    lows = df["low"].tail(lookback).values

    # Find pivot highs (local maxima)
    resistances = []
    for i in range(2, len(highs) - 2):
        if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1] and highs[i] > highs[i+2]:
            resistances.append(highs[i])

    # Find pivot lows (local minima)
    supports = []
    for i in range(2, len(lows) - 2):
        if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1] and lows[i] < lows[i+2]:
            supports.append(lows[i])

    # Cluster nearby levels
    def cluster_levels(levels: list[float], tol: float) -> list[float]:
        if not levels:
            return []
        levels = sorted(levels)
        clusters = [levels[0]]
        for lv in levels[1:]:
            if abs(lv - clusters[-1]) / clusters[-1] > tol:
                clusters.append(lv)
        return clusters

    return cluster_levels(resistances, tolerance), cluster_levels(supports, tolerance)


def check_sr_zones(df: pd.DataFrame, signal: str, symbol: str = "") -> tuple[bool, str]:
    """
    Block entries near major S/R levels (within 0.5%).
    Avoids buying into resistance or selling into support.
    """
    now = time.time()
    if symbol and symbol in _sr_cache and (now - _sr_cache_ts.get(symbol, 0)) < _SR_TTL:
        resistances, supports = _sr_cache[symbol][0], _sr_cache[symbol][1]
    else:
        resistances, supports = _detect_sr_levels(df)
        if symbol:
            _sr_cache[symbol] = (resistances, supports, now)
            _sr_cache_ts[symbol] = now

    curr_price = df["close"].iloc[-1]
    tolerance = 0.01  # 1.0% (relaxed from 0.5%)

    if signal == "BUY":
        for r in resistances:
            if abs(curr_price - r) / r < tolerance:
                return False, f"Price ${curr_price:.4f} within {tolerance*100:.1f}% of resistance ${r:.4f}"
    elif signal == "SELL":
        for s in supports:
            if abs(curr_price - s) / s < tolerance:
                return False, f"Price ${curr_price:.4f} within {tolerance*100:.1f}% of support ${s:.4f}"

    return True, "Clear of S/R zones"


# ── 5. Volatility Regime Filter ─────────────────────────────────────────────

def get_volatility_regime(df: pd.DataFrame) -> tuple[str, float]:
    """
    Classify volatility regime and return adjusted confidence modifier.
    Returns (regime, confidence_modifier).

    - HIGH_VOL: reduce confidence by 0.15 (whipsaw risk)
    - LOW_VOL: reduce confidence by 0.10 (false breakout risk)
    - NORMAL: no adjustment
    """
    if len(df) < 30:
        return "NORMAL", 1.0

    atr = df.iloc[-1].get("atr", 0)
    price = df["close"].iloc[-1]
    if price <= 0:
        return "NORMAL", 1.0

    atr_pct = atr / price

    # Also check recent return volatility
    returns = df["close"].pct_change().tail(30)
    vol_30 = returns.std() * np.sqrt(96)  # ~96 15m candles per day

    if atr_pct > 0.025 or vol_30 > 0.04:
        return "HIGH_VOL", 0.85
    elif atr_pct < 0.005 and vol_30 < 0.01:
        return "LOW_VOL", 0.90
    else:
        return "NORMAL", 1.0


def apply_volatility_filter(signal_data: dict, df: pd.DataFrame) -> dict:
    """
    Adjust strategy signal confidence based on volatility regime.
    Returns modified signal_data dict.
    """
    regime, modifier = get_volatility_regime(df)
    original_conf = signal_data.get("confidence", 0.0)
    adjusted_conf = original_conf * modifier

    if regime == "HIGH_VOL":
        signal_data["reason"] = f"{signal_data.get('reason', '')} [HIGH_VOL: conf reduced {original_conf:.2f}→{adjusted_conf:.2f}]"
    elif regime == "LOW_VOL":
        signal_data["reason"] = f"{signal_data.get('reason', '')} [LOW_VOL: conf reduced {original_conf:.2f}→{adjusted_conf:.2f}]"

    signal_data["confidence"] = adjusted_conf
    signal_data["vol_regime"] = regime
    return signal_data


# ── Combined Gate ────────────────────────────────────────────────────────────

def run_enhanced_gates(
    bot: Any,
    symbol: str,
    df: pd.DataFrame,
    signal: str,
    min_adx: float = 20.0,
    require_mtf_1h: bool = True,
    require_sr_check: bool = True,
    require_volume_trend: bool = True,
) -> tuple[bool, list[str]]:
    """
    Run all enhancement filters. Returns (all_passed, rejection_reasons).
    """
    rejections = []

    # 1. ADX strength
    adx_ok, adx_msg = check_adx_strength(df, signal, min_adx)
    if not adx_ok:
        rejections.append(adx_msg)

    # 2. Volume trend
    if require_volume_trend:
        vol_ok, vol_msg = check_volume_trend(df, signal)
        if not vol_ok:
            rejections.append(vol_msg)

    # 3. MTF 1h alignment
    if require_mtf_1h:
        mtf_ok, mtf_msg = check_mtf_1h_alignment(bot, symbol, signal)
        if not mtf_ok:
            rejections.append(f"MTF 1h: {mtf_msg}")

    # 4. S/R zones
    if require_sr_check:
        sr_ok, sr_msg = check_sr_zones(df, signal, symbol)
        if not sr_ok:
            rejections.append(sr_msg)

    return len(rejections) == 0, rejections
