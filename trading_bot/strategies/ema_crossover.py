import pandas as pd
import ta
from trading_bot.core.strategy import Strategy
from trading_bot.config import settings
from trading_bot.strategies.enhancements import get_volatility_regime

class EMACrossover(Strategy):
    def __init__(self):
        super().__init__("EMA Crossover")

    def generate_signal(self, df: pd.DataFrame) -> dict:
        if len(df) < 50: # Need enough for 5m resample and indicators
            return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'Insufficient data'}

        # 1. Reuse or calculate indicators
        ema_fast = df['ema_fast'] if 'ema_fast' in df else ta.trend.ema_indicator(df['close'], window=settings.EMA_FAST)
        ema_slow = df['ema_slow'] if 'ema_slow' in df else ta.trend.ema_indicator(df['close'], window=settings.EMA_SLOW)
        rsi = df['rsi'] if 'rsi' in df else ta.momentum.rsi(df['close'], window=settings.RSI_PERIOD)
        
        # MACD
        if 'macd' in df:
            macd_hist = df['macd']
        else:
            macd_hist = ta.trend.macd_diff(df['close'], window_fast=settings.MACD_FAST, window_slow=settings.MACD_SLOW, window_sign=settings.MACD_SIGNAL)
        
        # Bollinger Bands
        if 'bb_upper' in df and 'bb_lower' in df:
            bb_upper = df['bb_upper']
            bb_lower = df['bb_lower']
        else:
            bb_upper = ta.volatility.bollinger_hband(df['close'], window=settings.BB_PERIOD, window_dev=settings.BB_STD)
            bb_lower = ta.volatility.bollinger_lband(df['close'], window=settings.BB_PERIOD, window_dev=settings.BB_STD)

        # Latest values
        curr_price = df['close'].iloc[-1]
        curr_fast = ema_fast.iloc[-1]
        prev_fast = ema_fast.iloc[-2]
        curr_slow = ema_slow.iloc[-1]
        prev_slow = ema_slow.iloc[-2]
        curr_rsi = rsi.iloc[-1]
        curr_macd_hist = macd_hist.iloc[-1]
        curr_bb_upper = bb_upper.iloc[-1]
        curr_bb_lower = bb_lower.iloc[-1]

        # Volatility regime adjustment
        vol_regime, vol_modifier = get_volatility_regime(df)

        # 3. Signal Logic with Multi-Confluence
        
        # --- CALL (BUY) ---
        # Rule: Fast crosses above Slow
        if prev_fast <= prev_slow and curr_fast > curr_slow:
            # Confirmations
            if not (settings.EMA_BUY_RSI_MIN <= curr_rsi <= settings.EMA_BUY_RSI_MAX):
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': f'CALL cross but RSI={curr_rsi:.1f} (want {settings.EMA_BUY_RSI_MIN:.0f}-{settings.EMA_BUY_RSI_MAX:.0f})'}
            if settings.REQUIRE_MACD_CONFIRMATION and curr_macd_hist <= 0:
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'CALL cross but MACD momentum is bearish'}
            if settings.REQUIRE_BB_FILTER and curr_price >= curr_bb_upper:
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'CALL cross but price at upper Bollinger band'}
            
            conf = 0.85 * vol_modifier
            return {'signal': 'BUY', 'confidence': conf, 'reason': f'EMA cross setup aligned with trend and RSI filter [{vol_regime}]'}

        # Strict Crossover Logic: No continuation or pullback entries. 
        # Only fresh crossovers are allowed to ensure high-discipline entries.

        # --- PUT (SELL) ---
        # Rule: Fast crosses below Slow
        if prev_fast >= prev_slow and curr_fast < curr_slow:
            # Confirmations
            if not (settings.EMA_SELL_RSI_MIN <= curr_rsi <= settings.EMA_SELL_RSI_MAX):
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': f'PUT cross but RSI={curr_rsi:.1f} (want {settings.EMA_SELL_RSI_MIN:.0f}-{settings.EMA_SELL_RSI_MAX:.0f})'}
            if settings.REQUIRE_MACD_CONFIRMATION and curr_macd_hist >= 0:
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'PUT cross but MACD momentum is bullish'}
            if settings.REQUIRE_BB_FILTER and curr_price <= curr_bb_lower:
                return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'PUT cross but price at lower Bollinger band'}

            conf = 0.85 * vol_modifier
            return {'signal': 'SELL', 'confidence': conf, 'reason': f'EMA cross setup aligned with trend and RSI filter [{vol_regime}]'}

        return {'signal': 'HOLD', 'confidence': 0.0, 'reason': 'No confluence crossover'}
