import os
# Fix for broken certifi path in venv
os.environ["SSL_CERT_FILE"] = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/certifi/cacert.pem"
os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"]
import sys
if __package__ is None or __package__ == "":
    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# ─────────────────────────────────────────────────────────────────────────────

import warnings
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", message=".*InsecureRequestWarning.*")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os
import json
import asyncio
import threading
import httpx
import csv
import io
import sqlite3
from datetime import datetime
from typing import List
from pydantic import BaseModel
from trading_bot.config import settings
from trading_bot.ai.nvidia_nim import (
    ai_provider_label,
    ai_provider_slug,
    ai_signal_eval_model_id,
    ai_reasoning_model_id,
    ai_fast_model_id,
    ai_embedding_model_id,
    ai_base_url,
    nim_signal_eval_model_id,
)
from trading_bot.core.order_manager import OrderManager

# ─────────────────────────────────────────────────────────────────────────────
_state: dict         = {}   # exchange / db / portfolio — set in lifespan
notifications: list  = []   # last N notifications kept in memory
signals_cache: list  = []   # live strategy signals pushed by the bot
confirmed_signals_cache: list = []  # AI-approved confirmed signals
positions_cache: dict = {}  # symbol → position dict pushed by the bot
pair_status_cache: dict = {}# symbol → {signal, regime, conf, strategy, ts}
health_cache: dict   = {}   # bot health metrics
MAX_CACHED_EVENTS    = 200
_ticker_cache: dict = {"ts": 0.0, "data": {}}
_positions_cache_ttl: dict = {"ts": 0.0, "data": {}}
_futures_positions_cache: dict = {"ts": 0.0, "data": {}}
_futures_snapshot_cache: dict = {}
_equity_series: list = []  # [{"ts": iso, "equity": float}]
_last_error_log: dict = {}
_env_lock = threading.Lock()
_pending_manual_closes = set()


def _log_throttled(key: str, level: str, message: str, *args, cooldown: float = 30.0):
    import logging
    now = datetime.now().timestamp()
    if now - _last_error_log.get(key, 0.0) < cooldown:
        return
    _last_error_log[key] = now
    logger = logging.getLogger("dashboard_api")
    if level == "warning":
        logger.warning(message, *args)
    else:
        logger.error(message, *args)


def _timeframe_to_seconds(tf: str) -> int:
    tf = (tf or "").strip().lower()
    try:
        if tf.endswith("m"):
            return int(float(tf[:-1]) * 60)
        if tf.endswith("h"):
            return int(float(tf[:-1]) * 3600)
        if tf.endswith("d"):
            return int(float(tf[:-1]) * 86400)
    except ValueError:
        pass
    return 60


@asynccontextmanager
async def lifespan(application: "FastAPI"):
    """Initialise heavy singletons once the server is ready."""
    from trading_bot.utils.database import Database
    from trading_bot.core.exchange import Exchange
    from trading_bot.core.portfolio import Portfolio
    try:
        _state["db"]        = Database()
        _state["exchange"]  = Exchange(auto_configure_account=False)
        _state["portfolio"] = Portfolio(_state["exchange"], _state["db"])
        
        # Populate caches from DB
        db = _state["db"]
        if db:
            latest_signals = db.get_latest_signals_for_all_symbols()
            for s in latest_signals:
                pair_status_cache[s["symbol"]] = {
                    "symbol": s["symbol"],
                    "signal": s["signal"],
                    "strategy": s["strategy"],
                    "regime": s.get("indicators", {}).get("regime", "UNKNOWN"),
                    "score": s.get("indicators", {}).get("score", 0),
                    "ts": s["timestamp"],
                }
    except Exception as exc:
        import logging
        logging.getLogger("dashboard_api").error("Startup error: %s", exc)
        _state.setdefault("db",        None)
        _state.setdefault("exchange",  None)
        _state.setdefault("portfolio", None)
    yield


app = FastAPI(title="Trading Bot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://localhost:{settings.DASHBOARD_PORT}"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── WebSocket connection manager ──────────────────────────────────────────────
# Dashboard UI Configuration
SKIP_SYMBOLS = {'USDT','USDC','BUSD','TUSD','FDUSD','RLUSD','USD1',
                'USDP','USDD','DAI','FRAX','GUSD','BNB'}

class ConnectionManager:
    def __init__(self):
        self.connections: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.connections.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.connections:
            self.connections.remove(ws)

    async def broadcast(self, payload: str):
        dead = []
        for ws in self.connections:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.connections:
                self.connections.remove(ws)


manager = ConnectionManager()


# ── Models ────────────────────────────────────────────────────────────────────
class Notification(BaseModel):
    model_config = {"extra": "allow"}
    
    type:      str
    message:   str
    timestamp: str = ""
    symbol:    str = ""
    signal:    str = ""
    strategy:  str = ""
    confidence: float = 0.0
    regime:    str = ""
    indicators: dict = {}

class ClosePositionRequest(BaseModel):
    symbol: str
    side: str | None = None


# ═════════════════════════════════════════════════════════════════════════════
# Routes
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return FileResponse(os.path.join(os.path.dirname(__file__), "dashboard", "index.html"))


def _dashboard_file(name: str) -> str:
    return os.path.join(os.path.dirname(__file__), "dashboard", name)


@app.get("/finance")
async def finance_page():
    return FileResponse(_dashboard_file("finance.html"))


@app.head("/finance")
async def finance_page_head():
    return FileResponse(_dashboard_file("finance.html"))


@app.get("/financial-web")
async def financial_web_page():
    return FileResponse(_dashboard_file("finance.html"))


@app.head("/financial-web")
async def financial_web_page_head():
    return FileResponse(_dashboard_file("finance.html"))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    ws.scope["headers"] = [
        (k, v) for k, v in ws.scope.get("headers", [])
        if k.lower() != b"origin"
    ]
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(ws)


@app.post("/api/notifications")
async def push_notification(notif: Notification):
    data = notif.model_dump()
    if not data.get("timestamp"):
        data["timestamp"] = datetime.now().strftime("%H:%M:%S")
    notifications.append(data)
    if len(notifications) > MAX_CACHED_EVENTS:
        notifications.pop(0)
    if data.get("type") == "signal":
        signals_cache.append(data)
        if len(signals_cache) > MAX_CACHED_EVENTS:
            signals_cache.pop(0)
    if data.get("type") == "confirmed_signal":
        confirmed_signals_cache.append(data)
        if len(confirmed_signals_cache) > MAX_CACHED_EVENTS:
            confirmed_signals_cache.pop(0)
    await manager.broadcast(json.dumps(data))
    return {"status": "ok"}


_pending_commands = [] # List of {"type": "MODE_CHANGE", "value": "LIVE"} etc.

@app.get("/api/commands/pop")
async def pop_commands():
    """Bot polls this to receive environment and trade commands."""
    global _pending_commands, _pending_manual_closes
    with _env_lock:
        batch = list(_pending_commands)
        _pending_commands.clear()
        
        closes = list(_pending_manual_closes)
        _pending_manual_closes.clear()
        for s in closes:
            batch.append({"type": "MANUAL_CLOSE", "symbol": s})
            
    return {"commands": batch}


@app.get("/api/commands/pop-closes")
async def pop_manual_closes():
    """Bot polls this to receive manual close requests."""
    global _pending_manual_closes
    with _env_lock: # Reuse lock for safety
        batch = list(_pending_manual_closes)
        _pending_manual_closes.clear()
    return {"symbols": batch}


@app.get("/api/stats")
async def get_stats():
    db        = _state.get("db")
    exchange  = _state.get("exchange")
    portfolio = _state.get("portfolio")

    # Bot-reported values from health_cache take priority (authoritative source)
    balance       = float(health_cache.get("balance", 0.0))
    active_trades = int(health_cache.get("open_trades", 0))
    daily_pnl     = 0.0
    ai_confidence = None
    regime        = "UNKNOWN"
    win_rate      = None
    total_pnl     = None
    total_trades  = 0

    # Advanced Metrics (Enhancement 13)
    profit_factor = 0.0
    expectancy = 0.0
    sharpe_ratio = 0.0
    max_consecutive_losses = 0
    avg_duration_mins = 0

    try:
        if balance == 0.0 and exchange:
            balance = exchange.get_account_balance("USDT")
        if portfolio:
            summary   = portfolio.get_performance_summary()
            daily_pnl = summary.get("daily_pnl", 0.0)
            if balance == 0.0:
                balance = summary.get("current_balance", 0.0)
        if db:
            total_trades = db.get_trade_count()
            latest = db.get_latest_signal_snapshot()
            if latest:
                ai_confidence = latest.get("confidence")
                regime = latest.get("indicators", {}).get("regime", regime)
            
            closed = db.get_recent_trades(limit=1000)
            closed = [t for t in closed if t.get("pnl") is not None and t.get("status") == "CLOSED"]
            
            if closed:
                wins = [t for t in closed if (t.get("pnl") or 0) > 0]
                losses = [t for t in closed if (t.get("pnl") or 0) <= 0]
                
                win_rate = round(len(wins) / len(closed) * 100, 1)
                total_pnl = sum((t.get("pnl") or 0) for t in closed)
                
                # Profit Factor
                gross_profit = sum(t.get("pnl", 0) for t in wins)
                gross_loss = abs(sum(t.get("pnl", 0) for t in losses))
                profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 0.0)
                
                # Expectancy = (WinRate * AvgWin) - (LossRate * AvgLoss)
                avg_win = gross_profit / len(wins) if wins else 0
                avg_loss = gross_loss / len(losses) if losses else 0
                wr_dec = len(wins) / len(closed)
                lr_dec = 1 - wr_dec
                expectancy = round((wr_dec * avg_win) - (lr_dec * avg_loss), 4)
                
                # Max Consecutive Losses
                current_streak = 0
                for t in closed:
                    if (t.get("pnl") or 0) <= 0:
                        current_streak += 1
                        max_consecutive_losses = max(max_consecutive_losses, current_streak)
                    else:
                        current_streak = 0
                
                # Sharpe (simplified: avg_pnl / std_dev_pnl)
                pnls = [t.get("pnl", 0) for t in closed]
                if len(pnls) > 1:
                    import statistics
                    avg_pnl = statistics.mean(pnls)
                    stdev = statistics.stdev(pnls)
                    sharpe_ratio = round(avg_pnl / stdev, 3) if stdev > 0 else 0.0

    except Exception as exc:
        import logging
        logging.getLogger("dashboard_api").warning("Stats error: %s", exc)

    return {
        "balance":       balance,
        "daily_pnl":     daily_pnl,
        "active_trades": active_trades,
        "total_trades":  total_trades,
        "ai_confidence": ai_confidence,
        "regime":        regime,
        "win_rate":      win_rate,
        "total_pnl":     round(total_pnl, 4) if total_pnl is not None else None,
        "profit_factor": profit_factor,
        "expectancy":    expectancy,
        "sharpe_ratio":  sharpe_ratio,
        "max_consecutive_losses": max_consecutive_losses,
        "signal_count":  len(signals_cache),
    }


@app.get("/api/trades")
async def get_trades():
    db = _state.get("db")
    try:
        trades = db.get_recent_trades(limit=100) if db else []
        return [{**t, "price": t.get("entry_price")} for t in trades]
    except Exception:
        return []


@app.get("/api/strategy-stats")
async def get_strategy_stats():
    db = _state.get("db")
    try:
        return db.get_strategy_stats() if db else []
    except Exception:
        return []


@app.get("/api/signals")
async def get_signals():
    """Last N live strategy signals shown in the dashboard."""
    return list(reversed(signals_cache[-50:]))


@app.get("/api/confirmed-signals")
async def get_confirmed_signals():
    """Last N AI-confirmed signals shown in the dashboard."""
    return list(reversed(confirmed_signals_cache[-50:]))


@app.get("/api/equity-history")
async def get_equity_history():
    bot = _state.get("bot")
    if bot and getattr(bot, "_equity_history", None):
        return list(bot._equity_history)
        
    if _equity_series:
        return _equity_series

    # Fallback 1: Query closed trades database and build cumulative equity
    try:
        points = []
        with sqlite3.connect(settings.DB_PATH, timeout=0.5) as conn:
            conn.execute("PRAGMA busy_timeout = 500")
            cursor = conn.cursor()
            cursor.execute('''
                SELECT timestamp, pnl
                FROM trades
                WHERE status = 'CLOSED' AND pnl IS NOT NULL
                ORDER BY timestamp ASC
                LIMIT 2000
            ''')
            rows = cursor.fetchall()
            
        equity = 1000.0 # start balance
        if rows:
            for ts, pnl in rows:
                equity += float(pnl or 0.0)
                points.append({"ts": str(ts), "equity": round(equity, 4)})
            return points
    except Exception:
        pass

    # No historical data yet. Surface current equity if the bot has published it;
    # otherwise return an empty series rather than fabricating performance.
    try:
        current_equity = float(health_cache.get("total_equity", 0.0) or 0.0)
        if current_equity > 0:
            return [{"ts": datetime.now().isoformat(), "equity": round(current_equity, 4)}]
    except Exception:
        pass
    return []


@app.post("/api/positions")
async def push_positions(payload: dict):
    """Bot pushes open positions every 5s from the SL monitor."""
    positions_cache.clear()
    positions_cache.update(payload.get("positions", {}))
    await manager.broadcast(json.dumps({
        "type": "positions_update",
        "positions": {str(k): v for k, v in positions_cache.items()},
    }, default=str))
    return {"status": "ok", "count": len(positions_cache)}


@app.get("/api/positions")
async def get_positions():
    """
    Build live positions from the exchange account balance.
    Merges with the bot's SL/TP cache for richer data.
    Falls back to positions_cache if exchange is unavailable.
    """
    exchange = _state.get("exchange")
    if settings.MARKET_TYPE == "FUTURES":
        # For futures, read open positions directly from Binance so dashboard always reflects
        # live exchange state (including positions opened before this bot session).
        if not exchange or not exchange.client:
            return _futures_positions_cache["data"] or positions_cache
        try:
            now = datetime.now().timestamp()
            if now - _futures_positions_cache["ts"] < 3 and _futures_positions_cache["data"]:
                return _futures_positions_cache["data"]
            loop = asyncio.get_event_loop()
            # Use run_in_executor to avoid blocking the main thread, 
            # and potentially wrap this in a rate limiter if needed.
            raw_positions = await loop.run_in_executor(None, exchange.client.futures_position_information)
            all_prices = exchange.get_all_prices()
            live: dict = {}
            for p in raw_positions or []:
                amt = float(p.get("positionAmt", 0) or 0)
                if abs(amt) <= 0:
                    continue
                sym = str(p.get("symbol", ""))
                entry = float(p.get("entryPrice", 0) or 0)
                mark = float(p.get("markPrice", 0) or 0)
                if mark <= 0:
                    mark = float(all_prices.get(sym, 0) or 0)
                if mark <= 0:
                    continue
                qty = abs(amt)
                side = "SELL" if amt < 0 else "BUY"
                # If this position is bot-tracked, prefer bot SL/TP.
                cached = positions_cache.get(sym, {})
                is_bot_trade = sym in positions_cache and not cached.get("is_manual", False)
                if is_bot_trade:
                    sl = float(cached.get("sl", entry * (1.02 if side == "SELL" else 0.98)) or 0)
                    tp = float(cached.get("tp", entry * (0.98 if side == "SELL" else 1.02)) or 0)
                else:
                    sl = None
                    tp = None
                unreal_pnl = float(p.get("unRealizedProfit", 0) or 0)
                unreal_pct = ((entry - mark) / entry * 100) if side == "SELL" and entry > 0 else ((mark - entry) / entry * 100 if entry > 0 else 0)
                # Expected profit at TP
                if is_bot_trade and side == "SELL" and entry > 0 and tp and tp > 0:
                    exp_profit_pct = (entry - tp) / entry * 100
                    exp_profit_usdt = (entry - tp) * qty
                elif is_bot_trade and entry > 0 and tp and tp > 0:
                    exp_profit_pct = (tp - entry) / entry * 100
                    exp_profit_usdt = (tp - entry) * qty
                else:
                    exp_profit_pct = 0.0
                    exp_profit_usdt = 0.0
                live[sym] = {
                    "symbol": sym,
                    "side": side,
                    "qty": round(qty, 6),
                    "entry": round(entry, 6),
                    "current_price": round(mark, 6),
                    "sl": round(sl, 6) if sl is not None else None,
                    "tp": round(tp, 6) if tp is not None else None,
                    "unrealized_pnl": round(unreal_pnl, 4),
                    "unrealized_pct": round(unreal_pct, 3),
                    "expected_profit_pct": round(exp_profit_pct, 3),
                    "expected_profit_usdt": round(exp_profit_usdt, 4),
                    "ai_conf": cached.get("ai_conf", 0),
                    "regime": cached.get("regime", ""),
                    "trailing": cached.get("trailing", False),
                    "is_manual": not is_bot_trade,
                    "is_bot_trade": is_bot_trade,
                }
            _futures_positions_cache["ts"] = now
            _futures_positions_cache["data"] = live
            return live
        except Exception as e:
            _log_throttled("get_futures_positions_error", "error", "get futures positions error: %s", e, cooldown=20.0)
            return _futures_positions_cache["data"] or positions_cache
    if not exchange or not exchange.client:
        return positions_cache   # fallback

    try:
        now = datetime.now().timestamp()
        if now - _positions_cache_ttl["ts"] < 4 and _positions_cache_ttl["data"]:
            return _positions_cache_ttl["data"]
        # 1. Fetch account balances
        account = exchange.client.get_account(recvWindow=10000)
        balances = account.get("balances", [])

        # 2. Bulk fetch all prices
        all_prices = exchange.get_all_prices()

        live: dict = {}
        for b in balances:
            asset = b["asset"].upper()
            qty   = float(b.get("free", 0)) + float(b.get("locked", 0))
            if asset in SKIP_SYMBOLS or qty <= 0:
                continue

            sym = asset + "USDT"
            price = all_prices.get(sym)
            if price is None:
                continue

            value = qty * price
            if value < 1.0: # Filter out dust
                continue

            # Enrich with SL/TP from bot cache if available
            cached = positions_cache.get(sym, {})
            is_bot_trade = sym in positions_cache and not cached.get("is_manual", False)
            entry  = cached.get("entry", price)
            if is_bot_trade:
                sl     = cached.get("sl",    price * 0.97)
                tp     = cached.get("tp",    price * 1.04)
            else:
                sl     = None
                tp     = None
            unreal_pnl = (price - entry) * qty
            unreal_pct = (price / entry - 1) * 100 if entry else 0

            # Expected profit at TP (spot is always LONG)
            exp_profit_pct = (tp - entry) / entry * 100 if is_bot_trade and entry > 0 and tp and tp > 0 else 0.0
            exp_profit_usdt = (tp - entry) * qty if is_bot_trade and entry > 0 and tp and tp > 0 else 0.0
            live[sym] = {
                "symbol":         sym,
                "qty":            round(qty, 6),
                "entry":          round(entry, 6),
                "current_price":  round(price, 6),
                "sl":             round(sl, 6) if sl is not None else None,
                "tp":             round(tp, 6) if tp is not None else None,
                "unrealized_pnl": round(unreal_pnl, 4),
                "unrealized_pct": round(unreal_pct, 3),
                "expected_profit_pct": round(exp_profit_pct, 3),
                "expected_profit_usdt": round(exp_profit_usdt, 4),
                "ai_conf":        cached.get("ai_conf", 0),
                "regime":         cached.get("regime", ""),
                "trailing":       cached.get("trailing", False),
                "is_manual":      not is_bot_trade,
                "is_bot_trade":   is_bot_trade,
            }
        _positions_cache_ttl["ts"] = now
        _positions_cache_ttl["data"] = live
        return live
    except Exception as e:
        _log_throttled("get_positions_error", "error", "get_positions error: %s", e, cooldown=20.0)
        return positions_cache   # fallback to cache on any error

@app.post("/api/positions/close")
async def close_position(payload: ClosePositionRequest):
    exchange = _state.get("exchange")
    if not exchange or not exchange.client:
        return {"status": "error", "message": "Exchange unavailable"}
    symbol = str(payload.symbol or "").upper().strip()
    if not symbol:
        return {"status": "error", "message": "symbol is required"}
    try:
        # Push to pending closes so the bot handles it.
        # This ensures local state cleanup, rate limiting, and risk tracking.
        with _env_lock:
            _pending_manual_closes.add(symbol)
        return {"status": "ok", "message": f"Manual close for {symbol} queued for bot execution."}
    except Exception as e:
        _log_throttled("close_position_error", "error", "close position error: %s", e, cooldown=5.0)
        return {"status": "error", "message": str(e)}

@app.post("/api/pair-status")
async def push_pair_status(payload: dict):
    """Bot pushes pair signal matrix (partial or full)."""
    pairs = payload.get("pairs", {})
    pair_status_cache.update(pairs)
    await manager.broadcast(json.dumps({
        "type": "pair_status_update",
        "pairs": pairs, # Send only the new ones to be efficient
    }, default=str))
    return {"status": "ok", "count": len(pairs)}


@app.post("/api/toggle-mode")
async def toggle_mode(payload: dict):
    if not settings.DASHBOARD_SHOW_TRADING_MODE_TOGGLE:
        raise HTTPException(
            status_code=403,
            detail="Trading mode toggle is disabled (DASHBOARD_SHOW_TRADING_MODE_TOGGLE=false).",
        )
    mode = str(payload.get("mode", "TEST")).upper().strip()
    if mode not in {"LIVE", "TEST"}:
        return {"status": "error", "message": f"Invalid mode: {mode}"}
        
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", ".env")
    with _env_lock:
        if not os.path.exists(env_path):
            return {"status": "error", "message": ".env not found"}
        with open(env_path, "r") as f:
            lines = f.readlines()
            
        with open(env_path, "w") as f:
            found = False
            for line in lines:
                if line.startswith("TRADING_MODE="):
                    f.write(f"TRADING_MODE={mode}\n")
                    found = True
                else:
                    f.write(line)
            if not found:
                f.write(f"TRADING_MODE={mode}\n")
        
        _pending_commands.append({"type": "MODE_CHANGE", "value": mode})
            
    settings.TRADING_MODE = mode
    return {"status": "ok", "mode": mode}


@app.post("/api/toggle-market")
async def toggle_market(payload: dict):
    market = str(payload.get("market", "SPOT")).upper().strip()
    if market not in {"SPOT", "FUTURES"}:
        return {"status": "error", "message": f"Invalid market type: {market}"}
        
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", ".env")
    with _env_lock:
        if not os.path.exists(env_path):
            return {"status": "error", "message": ".env not found"}
        with open(env_path, "r") as f:
            lines = f.readlines()
            
        with open(env_path, "w") as f:
            found = False
            for line in lines:
                if line.startswith("MARKET_TYPE="):
                    f.write(f"MARKET_TYPE={market}\n")
                    found = True
                else:
                    f.write(line)
            if not found:
                f.write(f"MARKET_TYPE={market}\n")
        
        _pending_commands.append({"type": "MARKET_CHANGE", "value": market})
            
    settings.MARKET_TYPE = market
    return {"status": "ok", "market": market}



def generate_mock_klines(symbol: str, interval: str, limit: int) -> list:
    """Generate high-fidelity mock candlestick data matching Binance OHLCV schema."""
    import random
    import time

    seconds_map = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "1h": 3600,
        "4h": 14400,
        "1d": 86400
    }
    candle_seconds = seconds_map.get(interval.lower(), 900)
    
    sym = symbol.upper()
    if "BTC" in sym:
        base_price = 85000.0
        volatility = 200.0
    elif "ETH" in sym:
        base_price = 3200.0
        volatility = 10.0
    elif "SOL" in sym:
        base_price = 160.0
        volatility = 0.8
    elif "BNB" in sym:
        base_price = 590.0
        volatility = 1.5
    elif "XRP" in sym:
        base_price = 1.25
        volatility = 0.005
    elif "ICP" in sym:
        base_price = 11.5
        volatility = 0.05
    elif "HYPE" in sym:
        base_price = 18.5
        volatility = 0.1
    else:
        base_price = 10.0
        volatility = 0.05

    now_ms = int(time.time() * 1000)
    start_ms = now_ms - (limit * candle_seconds * 1000)
    
    klines = []
    current_price = base_price
    
    for i in range(limit):
        candle_open_time = start_ms + (i * candle_seconds * 1000)
        candle_close_time = candle_open_time + (candle_seconds * 1000) - 1
        
        change = random.uniform(-volatility, volatility * 1.03)
        o = current_price
        c = o + change
        if c < 0.0001:
            c = 0.0001
            
        h = max(o, c) + random.uniform(0, volatility * 0.4)
        l = max(0.0001, min(o, c) - random.uniform(0, volatility * 0.4))
        
        volume = random.uniform(10.0, 1000.0) if "BTC" not in sym else random.uniform(1.0, 100.0)
        quote_volume = volume * c
        trades = random.randint(10, 500)
        taker_base = volume * random.uniform(0.4, 0.6)
        taker_quote = taker_base * c
        
        klines.append([
            candle_open_time,
            str(round(o, 4)),
            str(round(h, 4)),
            str(round(l, 4)),
            str(round(c, 4)),
            str(round(volume, 4)),
            candle_close_time,
            str(round(quote_volume, 4)),
            trades,
            str(round(taker_base, 4)),
            str(round(taker_quote, 4)),
            "0"
        ])
        current_price = c
        
    return klines


@app.get("/api/klines")
async def get_klines(symbol: str, interval: str = "15m", limit: int = 120):
    exchange = _state.get("exchange")
    lim = max(20, min(int(limit or 120), 500))
    
    if not exchange or not getattr(exchange, "client", None):
        return {"klines": generate_mock_klines(symbol, interval, lim)}

    def _fetch():
        if getattr(settings, "MARKET_TYPE", "").upper() == "FUTURES":
            return exchange.client.futures_klines(
                symbol=symbol, interval=interval, limit=lim
            )
        return exchange.client.get_klines(symbol=symbol, interval=interval, limit=lim)

    try:
        raw = await asyncio.get_event_loop().run_in_executor(None, _fetch)
        if not raw:
            return {"klines": generate_mock_klines(symbol, interval, lim)}
        return {"klines": raw}
    except Exception as e:
        _log_throttled(f"klines_err_{symbol}", "error", f"Klines error for {symbol}: {e}")
        return {"klines": generate_mock_klines(symbol, interval, lim)}


@app.get("/api/pair-status")
async def get_pair_status():
    return pair_status_cache


@app.post("/api/health")
async def push_health(payload: dict):
    """Bot pushes health metrics on startup and every 60s."""
    health_cache.clear()
    health_cache.update(payload)
    health_cache["server_ts"] = datetime.now().strftime("%H:%M:%S")
    try:
        eq = float(health_cache.get("total_equity", 0) or 0)
        if eq > 0:
            _equity_series.append({"ts": datetime.now().isoformat(), "equity": round(eq, 4)})
            if len(_equity_series) > 2000:
                del _equity_series[: len(_equity_series) - 2000]
    except Exception:
        pass
    await manager.broadcast(json.dumps({"type": "health_update", **health_cache}))
    return {"status": "ok"}


@app.get("/api/health")
async def get_health():
    return health_cache


# ── Memory & Self-Improvement endpoints ──────────────────────────────────────

# In-memory cache pushed from the running bot process
_memory_report_cache: dict = {}


@app.post("/api/memory-report")
async def push_memory_report(payload: dict):
    """Bot pushes self-improvement report every analysis cycle."""
    _memory_report_cache.clear()
    _memory_report_cache.update(payload)
    _memory_report_cache["server_ts"] = datetime.now().strftime("%H:%M:%S")
    await manager.broadcast(json.dumps({"type": "memory_report", **_memory_report_cache}))
    return {"status": "ok"}


@app.get("/api/memory-report")
async def get_memory_report():
    """
    Returns the latest self-improvement report.
    Falls back to reading bot_memory.db directly if the bot hasn't pushed yet.
    """
    # Initialize variables for recommendations query
    recs = []
    r = {"total": 0, "wins": 0, "losses": 0, "total_pnl": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "win_rate": 0.0}
    recent_decisions = []
    
    try:
        mem_db = settings.BASE_DIR / "data" / "bot_memory.db"
        if mem_db.exists():
            with sqlite3.connect(str(mem_db), timeout=1.0) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("""
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN outcome='WIN'  THEN 1 ELSE 0 END) AS wins,
                        SUM(CASE WHEN outcome='LOSS' THEN 1 ELSE 0 END) AS losses,
                        ROUND(SUM(COALESCE(pnl,0)), 2)                 AS total_pnl,
                        ROUND(AVG(CASE WHEN outcome='WIN'  THEN pnl ELSE NULL END), 2) AS avg_win,
                        ROUND(AVG(CASE WHEN outcome='LOSS' THEN pnl ELSE NULL END), 2) AS avg_loss
                    FROM trade_memory WHERE outcome IN ('WIN','LOSS')
                """)
                db_res = cur.fetchone()
                if db_res:
                    r = dict(db_res)
                    total = r["total"] or 0
                    wins  = r["wins"]  or 0
                    r["win_rate"] = round(wins / total * 100, 1) if total else 0.0

                # Most recent AI decisions
                cur.execute("""
                    SELECT symbol, signal, decision, confidence, reason, timestamp
                    FROM ai_memory ORDER BY timestamp DESC LIMIT 10
                """)
                recent_decisions = [dict(row) for row in cur.fetchall()]

                # Generate high-fidelity self-learning recommendations!
                cur.execute("""
                    SELECT symbol, SUM(pnl) as total_pnl, SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END) as wins, COUNT(*) as cnt
                    FROM trade_memory
                    WHERE outcome IN ('WIN', 'LOSS')
                    GROUP BY symbol
                    ORDER BY total_pnl DESC
                """)
                symbol_stats = [dict(row) for row in cur.fetchall()]
                
                if symbol_stats:
                    best_sym = symbol_stats[0]
                    if best_sym["total_pnl"] and best_sym["total_pnl"] > 0:
                        recs.append({
                            "title": f"Focus Allocation on {best_sym['symbol']}",
                            "text": f"Historical PnL is +${best_sym['total_pnl']:.2f} ({best_sym['wins']}/{best_sym['cnt']} wins). The EMA crossover strategy executes with high precision on this asset.",
                            "type": "optimal"
                        })
                    
                    worst_sym = symbol_stats[-1]
                    if worst_sym["total_pnl"] and worst_sym["total_pnl"] < 0:
                        recs.append({
                            "title": f"Review {worst_sym['symbol']} Trend Entries",
                            "text": f"Historical PnL is ${worst_sym['total_pnl']:.2f} ({worst_sym['wins']}/{worst_sym['cnt']} wins). Consider reviewing EMA crossover timing and symbol volatility before increasing size.",
                            "type": "caution"
                        })

                # Overall win-rate optimization recommendation
                total = r.get("total") or 0
                wins = r.get("wins") or 0
                if total > 0:
                    win_rate = (wins / total) * 100
                    if win_rate < 50.0:
                        recs.append({
                            "title": "Harden AI Confidence Gate",
                            "text": f"Current win rate is sub-optimal ({win_rate:.1f}%). Adjust Settings to set min 58% AI confidence streak adjustments to block low-confluence trades.",
                            "type": "hardening"
                        })
                    else:
                        recs.append({
                            "title": "Maintain Trend Discipline",
                            "text": f"Excellent win rate ({win_rate:.1f}%). Continue strictly adhering to the 15m timeframe and {settings.EMA_FAST}/{settings.EMA_SLOW} EMA crossover limits; bypass auxiliary filters.",
                            "type": "optimal"
                        })
    except Exception as exc:
        import logging
        logging.getLogger("dashboard_api").error("Error loading self-learning insights: %s", exc)

    # Default fallback recommendations if no trade history
    if not recs:
        recs = [
            {
                "title": "Awaiting Closed Trades",
                "text": "Waiting for closed trades to accumulate in the SQLite database to run the AI Self-Learning Insights engine.",
                "type": "info"
            },
            {
                "title": "Optimal Baseline Active",
                "text": f"The bot is set to 15m timeframe and strict {settings.EMA_FAST}/{settings.EMA_SLOW} EMA Crossover strategy profile. This is the optimal discipline state.",
                "type": "optimal"
            }
        ]

    # Merge in-memory cache if bot pushed it, but preserve DB insights
    res = {
        "performance": r,
        "recent_ai_decisions": recent_decisions or _memory_report_cache.get("recent_ai_decisions", []),
        "recommendations": recs,
        "status": "ok",
    }
    return res


@app.post("/api/sync-history")
async def trigger_sync_history():
    """Trigger the Binance trade history synchronization script."""
    try:
        # Run sync_history.py as a separate process to avoid blocking the API
        # Use the same python executable as the API (venv python)
        venv_python = sys.executable
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sync_history.py")
        
        if not os.path.exists(script_path):
             # Try without the .. if it's already in the right place
             script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sync_history.py")

        def _run():
            subprocess.run([venv_python, script_path], capture_output=True, text=True)

        import subprocess
        threading.Thread(target=_run, daemon=True).start()
        
        return {"status": "ok", "message": "Trade history synchronization started in background."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.get("/api/coin-profiles")
async def get_coin_profiles():
    """
    Returns all coin personality profiles from bot memory.
    Each profile contains per-coin trading statistics, behavioral patterns,
    and personality classification for AI-enhanced decision making.
    """
    try:
        mem_db = settings.BASE_DIR / "data" / "bot_memory.db"
        if not mem_db.exists():
            return {"status": "no_data", "message": "No memory data yet — trade some first!"}

        with sqlite3.connect(str(mem_db), timeout=1.0) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT * FROM coin_profiles ORDER BY total_trades DESC")
            profiles = [dict(row) for row in cur.fetchall()]

        return {"profiles": profiles, "count": len(profiles), "status": "ok"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.get("/api/coin-profile/{symbol}")
async def get_coin_profile(symbol: str):
    """Returns the personality profile for a specific coin."""
    try:
        mem_db = settings.BASE_DIR / "data" / "bot_memory.db"
        if not mem_db.exists():
            return {"status": "no_data", "message": "No memory data yet."}

        with sqlite3.connect(str(mem_db), timeout=1.0) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT * FROM coin_profiles WHERE symbol=?", (symbol.upper(),))
            row = cur.fetchone()
            if not row:
                return {"status": "not_found", "symbol": symbol, "message": f"No profile for {symbol}"}
            return {"profile": dict(row), "status": "ok"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.get("/api/ticker")
async def get_ticker():
    """Proxy live 24h ticker for active/top dashboard pairs."""
    result  = {}
    exchange = _state.get("exchange")
    
    if exchange and exchange.client:
        try:
            now = datetime.now().timestamp()
            if now - _ticker_cache["ts"] < 8 and _ticker_cache["data"]:
                return _ticker_cache["data"]
            loop = asyncio.get_event_loop()
            if settings.MARKET_TYPE == "FUTURES":
                tickers = await loop.run_in_executor(None, exchange.client.futures_ticker)
            else:
                tickers = await loop.run_in_executor(None, exchange.client.get_ticker)
            ticker_map = {t["symbol"]: t for t in tickers if t.get("symbol", "").endswith("USDT")}

            symbols = list(pair_status_cache.keys())[:8]
            if not symbols:
                symbols = settings.trading_pairs_list[:8]
            
            # Final fallback: Top 8 USDT pairs by volume if still empty
            if not symbols:
                ranked = [
                    t for t in ticker_map.values() 
                    if not any(skip in t["symbol"] for skip in SKIP_SYMBOLS)
                ]
                ranked.sort(key=lambda x: float(x.get("quoteVolume", 0) or 0), reverse=True)
                symbols = [t["symbol"] for t in ranked[:8]]

            for sym in symbols:
                d = ticker_map.get(sym)
                if d:
                    result[sym] = {
                        "price":  d.get("lastPrice", "0"),
                        "change": d.get("priceChangePercent", "0"),
                    }
            _ticker_cache["ts"] = now
            _ticker_cache["data"] = result
        except Exception as exc:
            _log_throttled("ticker_proxy_error", "warning", "Ticker proxy error: %s", exc, cooldown=20.0)
            if _ticker_cache["data"]:
                return _ticker_cache["data"]
    return result


@app.get("/api/futures-snapshot")
async def get_futures_snapshot(symbol: str = "BTCUSDT", depth: int = 10):
    """Return a compact futures market snapshot for the selected symbol."""
    exchange = _state.get("exchange")
    sym = str(symbol or "").upper().strip() or "BTCUSDT"

    try:
        depth = max(5, min(int(depth or 10), 20))
    except (TypeError, ValueError):
        depth = 10

    cache_key = f"{sym}:{depth}"
    now = datetime.now().timestamp()
    cached = _futures_snapshot_cache.get(cache_key)
    if cached and now - cached.get("ts", 0.0) < 5 and cached.get("data"):
        data = dict(cached["data"])
        data["cached"] = True
        return data

    if exchange and getattr(exchange, "client", None) and getattr(settings, "MARKET_TYPE", "").upper() == "FUTURES":
        try:
            snapshot = exchange.get_futures_market_snapshot(sym, depth=depth) or {}
            if snapshot:
                next_funding_ms = snapshot.get("next_funding_time_ms")
                if next_funding_ms:
                    next_funding_ms = int(next_funding_ms)
                    snapshot["next_funding_in_seconds"] = max(0, int((next_funding_ms - int(now * 1000)) / 1000))
                else:
                    snapshot["next_funding_in_seconds"] = None
                snapshot["cached"] = False
                _futures_snapshot_cache[cache_key] = {"ts": now, "data": snapshot}
                return snapshot
        except Exception as exc:
            _log_throttled(
                f"futures_snapshot_err_{sym}",
                "warning",
                "Futures snapshot error for %s: %s",
                sym,
                exc,
                cooldown=20.0,
            )

    if cached and cached.get("data"):
        data = dict(cached["data"])
        data["cached"] = True
        data["stale"] = True
        return data

    return {
        "symbol": sym,
        "market_type": settings.MARKET_TYPE,
        "supported": False,
        "message": "Futures snapshot unavailable",
        "snapshot_ts_ms": int(now * 1000),
        "cached": False,
    }


@app.get("/api/notifications")
async def get_notifications():
    return list(reversed(notifications[-MAX_CACHED_EVENTS:]))

@app.get("/api/safeguards")
async def get_safeguards():
    """Expose active risk/safety configuration for dashboard visibility."""
    return {
        "risk_per_trade_pct": round(settings.RISK_PER_TRADE * 100, 2),
        "min_order_notional_usdt": settings.MIN_ORDER_NOTIONAL_USDT,
        "max_order_notional_usdt": settings.MAX_ORDER_NOTIONAL_USDT,
        "min_take_profit_profit_usdt": getattr(settings, "MIN_TAKE_PROFIT_PROFIT_USDT", 0.0),
        "daily_loss_limit_pct": round(settings.DAILY_LOSS_LIMIT * 100, 2),
        "max_drawdown_pct": round(settings.MAX_DRAWDOWN * 100, 2),
        "consecutive_loss_limit": settings.CONSECUTIVE_LOSS_LIMIT,
        "min_rr_ratio": settings.MIN_RR_RATIO,
        "rediscover_hours": settings.PAIR_REDISCOVER_HOURS,
    }


@app.get("/api/meta")
async def get_meta():
    return {
        "bot_name": settings.BOT_NAME,
        "timeframe": settings.TIMEFRAME,
        "candle_seconds": _timeframe_to_seconds(settings.TIMEFRAME),
        "rediscover_hours": settings.PAIR_REDISCOVER_HOURS,
        "mode": settings.TRADING_MODE,
        "market_type": settings.MARKET_TYPE,
        "futures_position_mode": settings.FUTURES_POSITION_MODE,
        "futures_margin_type": settings.FUTURES_MARGIN_TYPE,
        "futures_leverage": settings.FUTURES_LEVERAGE,
        "watch_only": settings.WATCH_ONLY,
        "show_trading_mode_toggle": settings.DASHBOARD_SHOW_TRADING_MODE_TOGGLE,
        "confirm_position_close": settings.DASHBOARD_CONFIRM_POSITION_CLOSE,
        "ai_provider": ai_provider_slug(),
        "ai_provider_label": ai_provider_label(),
        "ai_reasoning_model": ai_reasoning_model_id(),
        "ai_signal_eval_model": ai_signal_eval_model_id(),
        "ai_fast_model": ai_fast_model_id(),
        "ai_embedding_model": ai_embedding_model_id(),
        "ai_base_url": ai_base_url(),
        "nim_reasoning_model": ai_reasoning_model_id(),
        "nim_signal_eval_model": nim_signal_eval_model_id(),
        "nim_fast_model": ai_fast_model_id(),
        "nim_embedding_model": ai_embedding_model_id(),
        "nim_base_url": ai_base_url(),
        "max_open_trades": settings.MAX_OPEN_TRADES,
        "active_trade_ai_interval_seconds": settings.ACTIVE_TRADE_AI_INTERVAL_SECONDS,
        "risk_per_trade": settings.RISK_PER_TRADE,
        "ai_approve_streak_required": settings.AI_APPROVE_STREAK_REQUIRED,
        "min_order_notional_usdt": settings.MIN_ORDER_NOTIONAL_USDT,
        "max_order_notional_usdt": settings.MAX_ORDER_NOTIONAL_USDT,
        "min_take_profit_profit_usdt": getattr(settings, "MIN_TAKE_PROFIT_PROFIT_USDT", 0.0),
        "daily_loss_limit": settings.DAILY_LOSS_LIMIT,
        "ema_fast": settings.EMA_FAST,
        "ema_slow": settings.EMA_SLOW,
        "rsi_period": settings.RSI_PERIOD,
        "fixed_stop_loss_pct": settings.FIXED_STOP_LOSS_PCT,
        "fixed_take_profit_pct": settings.FIXED_TAKE_PROFIT_PCT,
    }



@app.get("/api/portfolio-history")
async def get_portfolio_history(range: str = "ALL"):
    """
    Build a simple equity curve from closed-trade cumulative PnL and latest equity snapshot.
    Returns points suitable for chart rendering.
    """
    db = _state.get("db")
    portfolio = _state.get("portfolio")
    if not db or not portfolio:
        return {"points": [], "latest_equity": 0.0}

    try:
        r = (range or "ALL").upper()
        if _equity_series:
            pts = list(_equity_series)
            if r == "1D":
                pts = pts[-96:]
            elif r == "1W":
                pts = pts[-400:]
            elif r == "1M":
                pts = pts[-1200:]
            latest_equity = float(pts[-1]["equity"]) if pts else float(health_cache.get("total_equity", 0.0) or 0.0)
            start_equity = float(pts[0]["equity"]) if pts else latest_equity
            return {
                "points": pts[-500:],
                "latest_equity": round(latest_equity, 4),
                "start_equity": round(start_equity, 4),
                "range": r,
            }
        # Use a short-lived read connection so dashboard queries don't block on bot writes.
        with sqlite3.connect(settings.DB_PATH, timeout=0.5) as conn:
            conn.execute("PRAGMA busy_timeout = 500")
            cursor = conn.cursor()
            cursor.execute('''
                SELECT timestamp, pnl
                FROM trades
                WHERE status = 'CLOSED' AND pnl IS NOT NULL
                ORDER BY timestamp ASC
                LIMIT 2000
            ''')
            rows = cursor.fetchall()

        equity = float(portfolio.initial_balance or 0.0)
        points = []
        if not rows:
            latest = float(health_cache.get("total_equity", equity))
            return {
                "points": [{"ts": datetime.now().isoformat(), "equity": round(latest, 4)}],
                "latest_equity": round(latest, 4),
                "start_equity": round(latest, 4),
                "range": range.upper(),
            }

        r = (range or "ALL").upper()
        if r == "1D":
            rows = rows[-96:]
        elif r == "1W":
            rows = rows[-400:]
        elif r == "1M":
            rows = rows[-1200:]

        for ts, pnl in rows:
            equity += float(pnl or 0.0)
            points.append({"ts": str(ts), "equity": round(equity, 4)})

        latest_equity = float(health_cache.get("total_equity", equity))
        start_equity = float(points[0]["equity"]) if points else latest_equity
        last_ts = points[-1]["ts"] if points else datetime.now().isoformat()
        if abs(latest_equity - equity) > 1e-6:
            points.append({"ts": str(last_ts), "equity": round(latest_equity, 4)})

        trimmed = points[-500:]
        return {
            "points": trimmed,
            "latest_equity": round(latest_equity, 4),
            "start_equity": round(start_equity, 4),
            "range": r,
        }
    except Exception:
        return {"points": [], "latest_equity": 0.0, "start_equity": 0.0, "range": (range or "ALL").upper()}


@app.get("/api/benchmark-history")
async def get_benchmark_history(symbol: str = "BTCUSDT", range: str = "1D"):
    """Return normalized benchmark series to compare against portfolio."""
    exchange = _state.get("exchange")
    if not exchange or not exchange.client:
        return {"symbol": symbol, "points": [], "range": (range or "1D").upper()}

    try:
        r = (range or "1D").upper()
        interval = "15m" if r in ("1D", "1W") else "1h"
        limit_map = {"1D": 96, "1W": 7 * 24 * 4, "1M": 30 * 24, "ALL": 500}
        limit = limit_map.get(r, 200)

        loop = asyncio.get_event_loop()
        klines = await loop.run_in_executor(
            None,
            lambda: exchange.client.get_klines(symbol=symbol, interval=interval, limit=limit)
        )
        if not klines:
            return {"symbol": symbol, "points": [], "range": r}

        closes = []
        for k in klines:
            ts_ms = int(k[0])
            close = float(k[4])
            closes.append((ts_ms, close))

        base = closes[0][1] if closes else 0.0
        if base <= 0:
            return {"symbol": symbol, "points": [], "range": r}

        points = [{
            "ts": datetime.fromtimestamp(ts_ms / 1000).isoformat(),
            "norm": round((px / base) * 100.0, 4)
        } for ts_ms, px in closes]
        return {"symbol": symbol, "points": points, "range": r}
    except Exception:
        return {"symbol": symbol, "points": [], "range": (range or "1D").upper()}


@app.get("/api/portfolio-history.csv")
async def get_portfolio_history_csv(range: str = "ALL"):
    data = await get_portfolio_history(range=range)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["timestamp", "equity"])
    for p in data.get("points", []):
        writer.writerow([p.get("ts", ""), p.get("equity", 0)])
    return PlainTextResponse(
        output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="portfolio-history-{(range or "ALL").upper()}.csv"'}
    )


@app.get("/api/portfolio-live")
async def get_portfolio_live():
    """Lightweight live equity point for high-frequency UI updates."""
    portfolio = _state.get("portfolio")
    exchange = _state.get("exchange")
    equity = float(health_cache.get("total_equity", 0.0) or 0.0)
    if equity <= 0 and portfolio:
        try:
            equity = float(portfolio.get_total_equity())
        except Exception:
            equity = 0.0
    cash = float(health_cache.get("balance", 0.0) or 0.0)
    if cash <= 0 and exchange:
        try:
            cash = float(exchange.get_account_balance("USDT"))
        except Exception:
            cash = 0.0
    return {
        "ts": datetime.now().isoformat(),
        "equity": round(equity, 4),
        "cash": round(cash, 4),
    }


@app.get("/api/benchmark-history.csv")
async def get_benchmark_history_csv(symbol: str = "BTCUSDT", range: str = "1D"):
    data = await get_benchmark_history(symbol=symbol, range=range)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["timestamp", "normalized_value"])
    for p in data.get("points", []):
        writer.writerow([p.get("ts", ""), p.get("norm", 0)])
    safe_symbol = "".join(ch for ch in symbol if ch.isalnum() or ch in ("_", "-"))
    return PlainTextResponse(
        output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="benchmark-{safe_symbol}-{(range or "1D").upper()}.csv"'}
    )


# ── Static files ──────────────────────────────────────────────────────────────
_static = os.path.join(os.path.dirname(__file__), "dashboard")
app.mount("/static", StaticFiles(directory=_static), name="static")


def start_dashboard():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=settings.DASHBOARD_PORT, log_level="warning")


if __name__ == "__main__":
    start_dashboard()
