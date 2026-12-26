#!/usr/bin/env python3
"""
Test harness for verifying Signal Hardening, AI Fallbacks, Leverage Cold-Start,
and Verbose Execution Logging.
"""

import sys
import os
import time
import pandas as pd
import numpy as np
import requests

# Mock binance client before importing Exchange or TradingBot
import binance.client
def mock_client_init(self, *args, **kwargs):
    self.testnet = False
    self.demo = False
    self._requests_params = {}
    self.session = requests.Session()
    self.API_URL = "https://api.binance.com"
    self.timestamp_offset = 0
binance.client.Client.__init__ = mock_client_init
binance.client.Client.ping = lambda self: None
binance.client.Client.get_server_time = lambda self: {"serverTime": int(time.time() * 1000)}
binance.client.Client.futures_change_position_mode = lambda *args, **kwargs: {}
binance.client.Client.futures_account = lambda *args, **kwargs: {}
binance.client.Client.get_account = lambda *args, **kwargs: {}

# Ensure trading_bot module can be imported
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from trading_bot.config.settings import settings
from trading_bot.main import TradingBot
from trading_bot.core.signal_processor import process_signal
from trading_bot.core.risk_manager import RiskManager

class DummyStrategy:
    def __init__(self):
        self.name = "EMA_CROSSOVER"

def run_test():
    print("==================================================")
    print("=== STARTING BOT SIGNAL & EXECUTION HARNESS ===")
    print("==================================================")
    
    # Configure test environment
    settings.TRADING_MODE = "TEST"
    settings.WATCH_ONLY = True  # Do not place actual orders
    settings.MAX_PAIRS = 10
    
    # Initialize bot instance
    print("[1] Initializing TradingBot instance...")
    bot = TradingBot()
    
    # Mock exchange calls to avoid remote network dependencies during test
    print("[2] Stubbing Exchange methods to run offline...")
    bot.exchange.get_balance = lambda: 1000.0
    bot.exchange.get_position = lambda sym: None
    bot.can_trade = lambda sym: True
    
    # Mock Database closed count to 0 to trigger the cold-start leverage logic
    print("[3] Stubbing Database to simulate cold-start (0 closed trades)...")
    bot.db.get_closed_trade_count = lambda: 0
    bot.db.get_overall_win_rate = lambda: 0.0
    
    # Verify leverage cold-start calculation
    lev = bot.risk_manager.get_leverage()
    print(f"-> Cold-start Leverage resolved: {lev}x (Expected: {settings.FUTURES_LEVERAGE}x)")
    assert lev == settings.FUTURES_LEVERAGE, "Error: Leverage cold-start did not bypass conservative 10x limit!"
    
    # Mock Database to simulate 3 closed trades (still < MIN_CLOSED_TRADES_FOR_HIGH_LEVERAGE = 5)
    # and win rate < FUTURES_LEVERAGE_WIN_RATE_THRESHOLD_PCT = 45%
    bot.db.get_closed_trade_count = lambda: 3
    bot.db.get_overall_win_rate = lambda: 35.0
    lev_conservative = bot.risk_manager.get_leverage()
    print(f"-> Post-cold-start (3 trades, 35% WR) Leverage resolved: {lev_conservative}x (Expected: {settings.FUTURES_LEVERAGE_CONSERVATIVE}x)")
    
    # Simulate a fake candle dataframe for STORJUSDT
    print("[4] Generating mock market data for STORJUSDT...")
    dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='15min')
    df = pd.DataFrame({
        "open": np.random.uniform(0.5, 0.6, 100),
        "high": np.random.uniform(0.6, 0.7, 100),
        "low": np.random.uniform(0.4, 0.5, 100),
        "close": np.random.uniform(0.5, 0.6, 100),
        "volume": np.random.uniform(10000, 50000, 100),
    }, index=dates)
    
    # Mock a NIM evaluator failure to verify fallback logic
    print("[5] Injecting mock NIM failure...")
    ai_data = {
        "symbol": "STORJUSDT",
        "signal": "BUY",
        "confidence": 70,  # Strategy confidence
        "timeframe": "15m",
    }
    
    # Standard AI error response
    mock_failed_eval = {
        "decision": "WAIT",
        "confidence": 0,
        "reason": "AI Error: Connection timed out after 30s",
        "risk_level": "HIGH"
    }
    
    bot._run_ai_eval = lambda data: mock_failed_eval
    
    # Run the AI evaluator for the signal (already_open=False)
    eval_res, ran_cloud = bot._run_ai_eval_for_signal("STORJUSDT", ai_data, already_open=False)
    print(f"-> NIM Failure Fallback decision: {eval_res.get('decision')} | Confidence: {eval_res.get('confidence')} | Reason: {eval_res.get('reason')}")
    assert eval_res.get("decision") == "APPROVE", "Error: Fallback did not approve on strategy signal!"
    assert eval_res.get("confidence") == int(70 * 0.8), f"Error: Fallback confidence was not decayed! Expected: 56, Got: {eval_res.get('confidence')}"
    
    # Mock a stale NIM response
    print("[6] Injecting mock NIM stale response...")
    ai_data_stale = {
        "symbol": "STORJUSDT",
        "signal": "BUY",
        "confidence": 75,
        "timeframe": "15m",
        "_eval_start_ts": time.time() - 300  # 5 minutes ago (stale!)
    }
    
    eval_res_stale, ran_cloud_stale = bot._run_ai_eval_for_signal("STORJUSDT", ai_data_stale, already_open=False)
    print(f"-> NIM Stale Fallback decision: {eval_res_stale.get('decision')} | Confidence: {eval_res_stale.get('confidence')} | Reason: {eval_res_stale.get('reason')}")
    assert eval_res_stale.get("decision") == "APPROVE", "Error: Stale Fallback did not approve on strategy signal!"
    assert eval_res_stale.get("confidence") == int(75 * 0.8), f"Error: Stale Fallback confidence not decayed!"
    
    # Trigger execute_buy directly to verify the gorgeous attempt logs
    print("[7] Triggering direct execute_buy to test visible execution attempt logs...")
    # Stub order manager methods to prevent live orders
    bot.order_manager.place_futures_order = lambda *args, **kwargs: {"orderId": 9999, "status": "FILLED"}
    bot.order_manager.place_futures_stop_loss = lambda *args, **kwargs: True
    bot.order_manager.place_futures_take_profit = lambda *args, **kwargs: True
    
    # Trigger execution BUY
    bot._execute_buy(
        symbol="STORJUSDT",
        strategy_name="EMA_CROSSOVER",
        df=df,
        ai_confidence=0.56,  # 56%
        regime="TRENDING",
        ai_quality="MEDIUM",
        ai_risk_level="MEDIUM"
    )
    
    # Trigger execution SHORT
    bot._execute_short(
        symbol="STORJUSDT",
        strategy_name="EMA_CROSSOVER",
        df=df,
        ai_confidence=0.56,  # 56%
        regime="TRENDING",
        ai_quality="MEDIUM",
        ai_risk_level="MEDIUM"
    )
    
    print("\n==================================================")
    print("=== HARNESS VERIFICATION COMPLETE: SUCCESS ===")
    print("==================================================")

if __name__ == "__main__":
    run_test()
