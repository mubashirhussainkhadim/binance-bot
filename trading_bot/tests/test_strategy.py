import pytest
import pandas as pd
import numpy as np

from trading_bot.config import settings
from trading_bot.main import TradingBot
from trading_bot.strategies.ema_crossover import EMACrossover


def create_crossover_frame(direction: str = "up", n: int = 60, base: float = 100.0, shock: float = 20.0):
    closes = np.full(n, base, dtype=float)
    closes[-1] = base + shock if direction == "up" else base - shock

    data = {
        "timestamp": pd.date_range(start="2024-01-01", periods=n, freq="15min"),
        "open": closes.copy(),
        "high": closes * 1.01,
        "low": closes * 0.99,
        "close": closes,
        "volume": np.full(n, 100.0),
    }
    return pd.DataFrame(data)


def configure_ema_strategy(monkeypatch):
    monkeypatch.setattr(settings, "EMA_FAST", 10)
    monkeypatch.setattr(settings, "EMA_SLOW", 25)
    monkeypatch.setattr(settings, "EMA_BUY_RSI_MIN", 0.0)
    monkeypatch.setattr(settings, "EMA_BUY_RSI_MAX", 100.0)
    monkeypatch.setattr(settings, "EMA_SELL_RSI_MIN", 0.0)
    monkeypatch.setattr(settings, "EMA_SELL_RSI_MAX", 100.0)
    monkeypatch.setattr(settings, "REQUIRE_MACD_CONFIRMATION", False)
    monkeypatch.setattr(settings, "REQUIRE_BB_FILTER", False)


def test_ema_crossover_buy_signal_uses_10_25_periods(monkeypatch):
    configure_ema_strategy(monkeypatch)
    strategy = EMACrossover()
    signal = strategy.generate_signal(create_crossover_frame("up"))

    assert signal["signal"] == "BUY"
    assert signal["confidence"] > 0.0
    assert "EMA cross" in signal["reason"]


def test_ema_crossover_sell_signal_uses_10_25_periods(monkeypatch):
    configure_ema_strategy(monkeypatch)
    strategy = EMACrossover()
    signal = strategy.generate_signal(create_crossover_frame("down"))

    assert signal["signal"] == "SELL"
    assert signal["confidence"] > 0.0
    assert "EMA cross" in signal["reason"]


def test_extract_fill_price_uses_fills_when_available():
    order = {
        "fills": [
            {"price": "100.0", "qty": "1.0"},
            {"price": "110.0", "qty": "1.0"},
        ]
    }
    assert TradingBot._extract_fill_price(order, 0.0) == pytest.approx(105.0)


def test_extract_fill_price_falls_back_to_order_totals():
    order = {
        "executedQty": "2.0",
        "cummulativeQuoteQty": "210.0",
    }
    assert TradingBot._extract_fill_price(order, 0.0) == pytest.approx(105.0)


def test_fixed_sl_tp_prices_use_settings_values():
    sl, tp = TradingBot._fixed_sl_tp_prices(100.0, "BUY")
    assert sl == pytest.approx(97.0)
    assert tp == pytest.approx(118.0)
