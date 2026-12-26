import pandas as pd
import numpy as np
import ta
from trading_bot.config import settings

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add core technical indicators for AI features."""
    df = df.copy()
    
    # Trend
    df['ema_fast'] = ta.trend.ema_indicator(df['close'], window=settings.EMA_FAST)
    df['ema_slow'] = ta.trend.ema_indicator(df['close'], window=settings.EMA_SLOW)
    df['macd'] = ta.trend.macd_diff(df['close'])
    df['adx'] = ta.trend.adx(df['high'], df['low'], df['close'])
    
    # Momentum
    df['rsi'] = ta.momentum.rsi(df['close'], window=settings.RSI_PERIOD)
    df['roc'] = ta.momentum.roc(df['close'], window=10)
    
    # Volatility
    df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=settings.RSI_PERIOD)
    df['bb_width'] = ta.volatility.bollinger_wband(df['close'])
    
    # Volume
    df['volume_mfi'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['volume'])
    
    return df

def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features and rolling statistics."""
    df = df.copy()
    
    # Lag features (previous 1-5 candles)
    for i in range(1, 6):
        df[f'close_lag_{i}'] = df['close'].shift(i)
        df[f'rsi_lag_{i}'] = df['rsi'].shift(i)
    
    # Rolling stats
    df['rolling_mean_20'] = df['close'].rolling(window=20).mean()
    df['rolling_std_20'] = df['close'].rolling(window=20).std()
    
    # Volatility measures
    df['daily_return'] = df['close'].pct_change()
    df['volatility_30'] = df['daily_return'].rolling(window=30).std() * np.sqrt(252) # Annualized simplified
    
    # Target variable (for training) - REMOVED for live inference to avoid data leak (dropna)
    # df['target'] = (df['close'].shift(-5) > df['close']).astype(int)
    
    return df

def detect_regime(df: pd.DataFrame) -> str:
    """
    Detect market regime based on ADX and ATR.
    Returns: 'TRENDING', 'RANGING', 'HIGH_VOLATILITY'

    Defensively accesses indicator columns — the SL monitor may call this
    before ``add_technical_indicators`` has enriched the DataFrame.
    """
    if df is None or len(df) < 20:
        return "RANGING"

    last_row = df.iloc[-1]

    # Safe column access — columns may be missing or NaN
    adx = last_row.get('adx', None) if hasattr(last_row, 'get') else last_row['adx'] if 'adx' in df.columns else None
    atr = last_row.get('atr', None) if hasattr(last_row, 'get') else last_row['atr'] if 'atr' in df.columns else None
    close = last_row.get('close', None) if hasattr(last_row, 'get') else last_row['close'] if 'close' in df.columns else None

    # If indicators are missing, try computing them inline (lightweight)
    if adx is None or pd.isna(adx):
        try:
            adx_series = ta.trend.adx(df['high'], df['low'], df['close'])
            adx = adx_series.iloc[-1] if adx_series is not None and len(adx_series) > 0 else None
        except Exception:
            adx = None

    if atr is None or pd.isna(atr):
        try:
            atr_series = ta.volatility.average_true_range(df['high'], df['low'], df['close'])
            atr = atr_series.iloc[-1] if atr_series is not None and len(atr_series) > 0 else None
        except Exception:
            atr = None

    # Fallback if computation still failed
    if adx is None or pd.isna(adx):
        adx = 20.0  # neutral default — triggers RANGING
    if atr is None or pd.isna(atr) or close is None or pd.isna(close) or close == 0:
        atr_norm = 0.0
    else:
        atr_norm = float(atr) / float(close)

    if float(adx) > 25:
        return 'TRENDING'
    elif atr_norm > 0.02:  # Threshold for high volatility (2%)
        return 'HIGH_VOLATILITY'
    else:
        return 'RANGING'
