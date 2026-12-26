import asyncio
import sys
import os

# Ensure the workspace directory is in the path
workspace_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, workspace_dir)

from trading_bot.dashboard_api import get_klines, get_equity_history, get_futures_snapshot, get_memory_report

async def test_endpoints():
    print("=== Testing /api/klines ===")
    try:
        res_klines = await get_klines(symbol="BTCUSDT", interval="15m", limit=120)
        print("Success calling get_klines!")
        print(f"Response type: {type(res_klines)}")
        print(f"Response keys: {res_klines.keys() if isinstance(res_klines, dict) else 'N/A'}")
        klines = res_klines.get("klines", [])
        print(f"Candles count: {len(klines)}")
        if len(klines) > 0:
            print("First candle sample:")
            print(klines[0])
            # Check length of the individual candle list (Binance format is 12 items)
            print(f"Candle fields count: {len(klines[0])}")
            assert len(klines[0]) == 12, "Candle must contain exactly 12 fields matching Binance OHLCV schema."
        else:
            raise AssertionError("Klines response must not be empty!")
    except Exception as e:
        print(f"Error testing get_klines: {e}")
        sys.exit(1)

    print("\n=== Testing /api/equity-history ===")
    try:
        res_equity = await get_equity_history()
        print("Success calling get_equity_history!")
        print(f"Response type: {type(res_equity)}")
        print(f"Points count: {len(res_equity)}")
        if len(res_equity) > 0:
            print("First point sample:")
            print(res_equity[0])
            assert "ts" in res_equity[0], "Equity point must have timestamp 'ts'"
            assert "equity" in res_equity[0], "Equity point must have 'equity' field"
        else:
            raise AssertionError("Equity history response must not be empty!")
    except Exception as e:
        print(f"Error testing get_equity_history: {e}")
        sys.exit(1)

    print("\n=== Testing /api/memory-report (Self-Learning Insights) ===")
    try:
        res_memory = await get_memory_report()
        print("Success calling get_memory_report!")
        print(f"Response type: {type(res_memory)}")
        print(f"Response keys: {res_memory.keys()}")
        recs = res_memory.get("recommendations", [])
        print(f"Recommendations count: {len(recs)}")
        if len(recs) > 0:
            print("First recommendation sample:")
            print(recs[0])
            assert "title" in recs[0], "Recommendation must have a 'title'"
            assert "text" in recs[0], "Recommendation must have 'text'"
            assert "type" in recs[0], "Recommendation must have a 'type'"
        else:
            raise AssertionError("Recommendations list must not be empty!")
    except Exception as e:
        print(f"Error testing get_memory_report: {e}")
        sys.exit(1)

    print("\n=== Testing /api/futures-snapshot ===")
    try:
        res_snapshot = await get_futures_snapshot(symbol="BTCUSDT")
        print("Success calling get_futures_snapshot!")
        print(f"Response type: {type(res_snapshot)}")
        print(f"Response keys: {res_snapshot.keys() if isinstance(res_snapshot, dict) else 'N/A'}")
        if isinstance(res_snapshot, dict):
            assert "symbol" in res_snapshot, "Snapshot response must include a symbol"
        else:
            raise AssertionError("Snapshot response must be a dictionary")
    except Exception as e:
        print(f"Error testing get_futures_snapshot: {e}")
        sys.exit(1)

    print("\n🎉 ALL TESTS PASSED SUCCESSFULLY! The chart and self-learning endpoints are highly robust and ready to populate the UI.")

if __name__ == "__main__":
    asyncio.run(test_endpoints())
