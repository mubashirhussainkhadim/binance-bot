from trading_bot.config import settings
from trading_bot.core.risk_manager import RiskManager


class DummyDB:
    def __init__(self, daily_trade_count: int):
        self._daily_trade_count = daily_trade_count

    def get_daily_trade_count(self) -> int:
        return self._daily_trade_count


def test_daily_trade_limit_disabled_when_set_to_zero(monkeypatch):
    monkeypatch.setattr(settings, "MAX_TRADES_PER_DAY", 0)

    risk_manager = RiskManager(DummyDB(daily_trade_count=999))
    triggered, reason = risk_manager.check_circuit_breakers(
        daily_pnl=0.0,
        balance=1000.0,
        peak_balance=1000.0,
    )

    assert triggered is False
    assert reason == ""


def test_daily_trade_limit_triggers_when_enabled(monkeypatch):
    monkeypatch.setattr(settings, "MAX_TRADES_PER_DAY", 8)

    risk_manager = RiskManager(DummyDB(daily_trade_count=8))
    triggered, reason = risk_manager.check_circuit_breakers(
        daily_pnl=0.0,
        balance=1000.0,
        peak_balance=1000.0,
    )

    assert triggered is True
    assert reason == "Max daily trades reached"
