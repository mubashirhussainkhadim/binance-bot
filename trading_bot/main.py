"""
Trading Bot — Production Entry Point
"""
import signal
import sys
import time
import asyncio
import os
import threading
import queue
import requests
from collections import deque
from datetime import datetime, timezone
import httpx
from concurrent.futures import ThreadPoolExecutor

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_bot.config import settings, get_binance_api_key, get_binance_api_secret
from trading_bot.core.exchange import Exchange
from trading_bot.core.data_feed import DataFeed
from trading_bot.core.risk_manager import RiskManager
from trading_bot.core.order_manager import OrderManager
from trading_bot.core.portfolio import Portfolio
from trading_bot.utils.database import Database
from trading_bot.utils.notifier import Notifier
from trading_bot.utils.logger import setup_logger
from trading_bot.strategies.ema_crossover import EMACrossover
from trading_bot.ai.sentiment_analyzer import MarketInsightAI
from trading_bot.ai.nvidia_nim import nim_connectivity_probe_sync, ai_provider_label, ai_provider_slug
from trading_bot.ai.memory import BotMemory
from trading_bot.ai.rag_engine import RAGEngine
from trading_bot.utils.report_generator import ReportGenerator
from trading_bot.core.health import HealthMonitor
from trading_bot.core.signal_processor import process_signal
from trading_bot.core.dashboard_pusher import push_pair_statuses, push_health, push_memory_report

logger = setup_logger("TradingBot")

DASHBOARD_URL = f"http://127.0.0.1:{settings.DASHBOARD_PORT}"


def _pair_discovery_from_exchange() -> bool:
    """Use Binance volume-ranked symbols (not a fixed CSV list)."""
    raw = (settings.TRADING_PAIRS or "").strip().upper()
    if raw == "AUTO":
        return True
    if settings.AUTO_DISCOVER_PAIRS:
        return True
    if not (settings.TRADING_PAIRS or "").strip():
        return True
    return False


# ── Async event loop running in a dedicated thread ──────────────────────────
_loop = asyncio.new_event_loop()

def _start_loop(loop):
    asyncio.set_event_loop(loop)
    loop.run_forever()

threading.Thread(target=_start_loop, args=(_loop,), daemon=True, name="AsyncLoop").start()


def run_async(coro, timeout: float | None = None):
    """Run a coroutine on the dedicated async loop from any thread."""
    future = asyncio.run_coroutine_threadsafe(coro, _loop)
    try:
        t = float(timeout) if timeout is not None else float(settings.NIM_EVAL_TIMEOUT_SECONDS)
        res = future.result(timeout=max(30.0, t))
        # Ensure we ALWAYS return a dict for AI responses
        if isinstance(res, dict):
            return res
        return {
            "decision": "WAIT",
            "confidence": 0,
            "reason": f"AI returned non-dict response: {type(res)}",
            "risk_level": "HIGH",
        }
    except Exception as exc:
        logger.error("Async call failed: %s", exc)
        return {
            "decision": "WAIT",
            "confidence": 0,
            "reason": f"Async execution failed: {exc}",
            "risk_level": "HIGH",
        }

def _validate_live_safety_settings():
    """Fail fast if critical live-trading protections are misconfigured."""
    if settings.TRADING_MODE != "LIVE" or settings.WATCH_ONLY:
        return

    issues = []
    if settings.DEMO_MODE or settings.TESTNET_MODE:
        issues.append("LIVE mode cannot run with DEMO_MODE/TESTNET_MODE enabled.")
    if not get_binance_api_key() or not get_binance_api_secret():
        issues.append("LIVE_API_KEY and LIVE_API_SECRET must be configured.")
    if settings.RISK_PER_TRADE > 0.05:
        issues.append(f"RISK_PER_TRADE={settings.RISK_PER_TRADE:.3f} is too high for live mode (max 0.05).")
    if settings.DAILY_LOSS_LIMIT > 0.10:
        issues.append(f"DAILY_LOSS_LIMIT={settings.DAILY_LOSS_LIMIT:.3f} is too high for live mode (max 0.10).")
    if settings.MAX_DRAWDOWN > 0.20:
        issues.append(f"MAX_DRAWDOWN={settings.MAX_DRAWDOWN:.3f} is too high for live mode (max 0.20).")
    if settings.MARKET_TYPE not in ("FUTURES", "SPOT"):
        issues.append(f"MARKET_TYPE must be FUTURES or SPOT, got '{settings.MARKET_TYPE}'.")
    if settings.FUTURES_POSITION_MODE not in ("HEDGE", "ONE_WAY"):
        issues.append(f"FUTURES_POSITION_MODE must be HEDGE or ONE_WAY, got '{settings.FUTURES_POSITION_MODE}'.")
    if settings.FUTURES_LEVERAGE < 1 or settings.FUTURES_LEVERAGE > 20:
        issues.append(f"FUTURES_LEVERAGE={settings.FUTURES_LEVERAGE} is out of safe range (1-20x).")
    if settings.FUTURES_LEVERAGE_CONSERVATIVE > settings.FUTURES_LEVERAGE:
        issues.append(
            f"FUTURES_LEVERAGE_CONSERVATIVE ({settings.FUTURES_LEVERAGE_CONSERVATIVE}x) "
            f"must not exceed FUTURES_LEVERAGE ({settings.FUTURES_LEVERAGE}x)."
        )

    if issues:
        raise RuntimeError("Live safety preflight failed: " + " | ".join(issues))

def _log_startup_safety_summary():
    """Print an explicit startup safety checklist before bot initialization."""
    if settings.DEMO_MODE:
        endpoint = "BINANCE_DEMO"
    elif settings.TESTNET_MODE:
        endpoint = "BINANCE_TESTNET"
    else:
        endpoint = "BINANCE_LIVE"

    mode = settings.TRADING_MODE
    market_type = settings.MARKET_TYPE
    execution_state = "WATCH_ONLY" if settings.WATCH_ONLY else "EXECUTION_ENABLED"
    from_exchange = _pair_discovery_from_exchange()
    auto_pairs = "ON" if from_exchange else "OFF"
    if from_exchange:
        pairs_label = "AUTO" if (settings.TRADING_PAIRS or "").strip().upper() == "AUTO" else "volume-ranked"
    else:
        tpl = settings.trading_pairs_list
        pairs_label = ",".join(tpl[:10]) if tpl else "NONE"
        if len(tpl) > 10:
            pairs_label = f"{pairs_label},..."

    logger.info("=== Startup Safety Checklist ===")
    logger.info("Mode: %s | Market: %s | Execution: %s | Endpoint: %s", mode, market_type, execution_state, endpoint)
    if getattr(settings, "DISCIPLINE_STRICT", False):
        logger.info(
            "Discipline: STRICT — tighter R:R, smaller size, MTF on entries, AI min confidence, "
            "no HIGH-risk entries, approve streak≥3, no HOLD AI explore"
        )
    if market_type == "FUTURES":
        logger.info(
            "Futures Config: position_mode=%s | margin_type=%s | leverage_cap=%dx (conservative=%dx until WR≥%.1f%% & ≥%d closes)",
            settings.FUTURES_POSITION_MODE,
            settings.FUTURES_MARGIN_TYPE,
            settings.FUTURES_LEVERAGE,
            settings.FUTURES_LEVERAGE_CONSERVATIVE,
            settings.FUTURES_LEVERAGE_WIN_RATE_THRESHOLD_PCT,
            settings.MIN_CLOSED_TRADES_FOR_HIGH_LEVERAGE,
        )
        if getattr(settings, "FUTURES_LEVERAGE_RAMP_DISABLED", False):
            logger.info(
                "Futures leverage ramp disabled — orders will use %dx (FUTURES_LEVERAGE) on each symbol set-leverage call.",
                settings.FUTURES_LEVERAGE,
            )
    daily_limit_label = "DISABLED" if float(getattr(settings, "DAILY_LOSS_LIMIT", 0.0) or 0.0) <= 0 else f"{settings.DAILY_LOSS_LIMIT:.3f}"
    trade_limit = int(getattr(settings, "MAX_TRADES_PER_DAY", 0) or 0)
    trade_limit_label = "DISABLED" if trade_limit <= 0 else str(trade_limit)
    logger.info(
        "Risk Limits: risk_per_trade=%.3f | daily_loss_limit=%s | max_drawdown=%.3f | consecutive_loss_limit=%d | daily_trade_limit=%s",
        settings.RISK_PER_TRADE,
        daily_limit_label,
        settings.MAX_DRAWDOWN,
        settings.CONSECUTIVE_LOSS_LIMIT,
        trade_limit_label,
    )
    logger.info(
        "Pairs: auto_discovery=%s | configured_pairs=%s | max_open_trades=%d | timeframe=%s",
        auto_pairs, pairs_label, settings.MAX_OPEN_TRADES, settings.TIMEFRAME
    )
    logger.info(
        "Credentials: api_key=%s | api_secret=%s",
        "SET" if get_binance_api_key() else "MISSING",
        "SET" if get_binance_api_secret() else "MISSING",
    )
    logger.info(
        "Data Store: active_db=%s",
        str(settings.DB_PATH),
    )
    logger.info("================================")


def check_connectivity() -> bool:
    ok = True
    logger.info("=== Pre-flight connectivity checks ===")
    try:
        ex = Exchange(auto_configure_account=False)
        # Exchange.sync_time() is called in Exchange.__init__; verify authenticated access.
        # get_account() returns None when auth/permissions fail.
        acct = ex.get_account()
        if not acct:
            ok = False
            logger.error("[FAIL] Binance REST connectivity: authenticated account access failed")
        else:
            logger.info("[PASS] Binance REST connectivity")
    except Exception as exc:
        ok = False
        logger.error("[FAIL] Binance REST connectivity: %s", exc)

    provider = ai_provider_slug()
    provider_label = ai_provider_label(provider)
    if provider == "bedrock":
        active_key = (
            os.getenv("BEDROCK_API_KEY")
            or os.getenv("bedrock_API_KEY")
            or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
            or getattr(settings, "BEDROCK_API_KEY", "")
        )
    else:
        active_key = getattr(settings, "NVIDIA_API_KEY", "")

    if active_key:
        if nim_connectivity_probe_sync():
            logger.info("[PASS] %s API probe", provider_label)
        else:
            ok = False
            logger.error("[FAIL] %s API key rejected or auth error", provider_label)
    else:
        logger.info("[SKIP] %s - no API key (signal AI will WAIT until configured)", provider_label)

    if settings.TELEGRAM_BOT_TOKEN and settings.TELEGRAM_CHAT_ID:
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/getMe",
                timeout=5,
            )
            if resp.ok and (resp.json() or {}).get("ok"):
                bot_name = ((resp.json() or {}).get("result") or {}).get("username", "?")
                logger.info("[PASS] Telegram token validation (@%s)", bot_name)
                ping = requests.post(
                    f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage",
                    json={
                        "chat_id": str(settings.TELEGRAM_CHAT_ID).strip(),
                        "text": f"✅ {settings.BOT_NAME} connected — signals and alerts will arrive here.",
                        "disable_web_page_preview": True,
                    },
                    timeout=10,
                )
                ping_data = ping.json() if ping.content else {}
                if ping.ok and ping_data.get("ok"):
                    logger.info("[PASS] Telegram chat delivery (@%s → chat %s)", bot_name, settings.TELEGRAM_CHAT_ID)
                else:
                    ok = False
                    logger.error(
                        "[FAIL] Telegram chat delivery: %s (send /start to your bot, then set TELEGRAM_CHAT_ID)",
                        ping_data.get("description") or ping.text[:200],
                    )
            else:
                ok = False
                logger.error("[FAIL] Telegram token validation: invalid response")
        except Exception as exc:
            ok = False
            logger.error("[FAIL] Telegram validation: %s", exc)
    elif settings.TELEGRAM_BOT_TOKEN:
        logger.warning("[WARN] TELEGRAM_BOT_TOKEN set but TELEGRAM_CHAT_ID missing — Telegram disabled")
    else:
        logger.info("[SKIP] Telegram validation (no token)")

    if getattr(settings, "MAIL_ENABLED", False) and settings.MAIL_HOST:
        from trading_bot.utils.email_sender import verify_smtp_login

        mail_ok, mail_detail = verify_smtp_login()
        if mail_ok:
            rcpts = ", ".join(settings.email_recipients_list) or "(none)"
            logger.info("[PASS] SMTP login (%s:%s) → %s", settings.MAIL_HOST, settings.MAIL_PORT, rcpts)
        else:
            ok = False
            logger.error("[FAIL] SMTP login: %s", mail_detail)
    else:
        logger.info("[SKIP] Email validation (disabled or not configured)")

    logger.info("======================================")
    return ok


# ════════════════════════════════════════════════════════════════════════════
class TradingBot:

    def __init__(self):
        self.settings = settings
        self.DASHBOARD_URL = DASHBOARD_URL
        self.db            = Database()
        self.notifier      = Notifier()
        self.exchange      = Exchange()
        self.exchange.bot_instance = self
        self.data_feed     = DataFeed(self.exchange)
        self.risk_manager  = RiskManager(self.db)
        self.order_manager = OrderManager(self.exchange)
        self.portfolio     = Portfolio(self.exchange, self.db)

        # ── Memory + RAG + Self-Improvement ──────────────────────────────
        self.bot_memory    = BotMemory()
        self.rag_engine    = RAGEngine(self.bot_memory)
        self.ai_insight = MarketInsightAI(rag_engine=self.rag_engine)
        logger.info("[VERSION] TradingBot v1.1 initialised")
        self.report_gen = ReportGenerator(self.bot_memory)
        self.health     = HealthMonitor(self.exchange, self.ai_insight)
        from trading_bot.ai.self_learner import SelfLearnRunner
        self.self_learner = SelfLearnRunner(self)

        self.ema_strategy      = EMACrossover()

        self._trades_lock  = threading.Lock()   # protects active_trades
        self._signals_lock = threading.Lock()   # protects _signals_proc
        self._near_miss_lock = threading.Lock() # protects _near_miss_count
        self.active_trades: dict = {}
        self.active_pairs:  list = []
        self.exchange_position_snapshot: dict = {}
        # symbol → memory row ID so we can close the episode on exit
        self._memory_ids:   dict = {}

        self._running      = True
        self._last_hb      = 0.0
        self._last_memory_push = 0.0
        self._last_db_cleanup = 0.0
        self._dashboard_health_cache: dict = {}
        self._dashboard_health_cache_ts: float = 0.0
        self._dashboard_health_cache_lock = threading.Lock()
        self._start_time   = time.time()      # for uptime reporting
        self._desync_start_time = None
        self._desync_breaker_triggered = False
        self._exchange_snapshot_lock = threading.Lock()
        self._pair_statuses: dict = {}        # symbol → latest signal/regime/conf
        self._status_lock  = threading.Lock() # protects _pair_statuses
        self._exit_retry_seconds = 20         # cooldown between failed exit retries per symbol
        self._near_miss_count = 0
        self._near_miss_last_reason = ""
        self._near_miss_last_symbol = ""
        self._runtime_watch_only = False
        self._critical_error_times = []
        self._executor = ThreadPoolExecutor(max_workers=10, thread_name_prefix="Signal")
        self._aux_executor = ThreadPoolExecutor(max_workers=5, thread_name_prefix="BotAux")
        self._notify_queue: queue.Queue[dict] = queue.Queue(maxsize=200)
        self._notify_worker = threading.Thread(target=self._notification_worker, daemon=True, name="NotifyWorker")
        self._notify_worker.start()
        self._shutdown_lock = threading.Lock()
        self._strategy_perf_cache: dict[str, dict] = {}
        self._strategy_perf_cache_ts: float = 0.0
        self._signals_proc = 0                # total signals processed (protected by _signals_lock)

        self._gate_state_lock = threading.Lock()
        self._symbol_cooldown_until: dict[str, float] = {}
        self._ai_decision_history: dict[str, deque] = {}
        self._ai_hist_maxlen = max(12, settings.AI_CONSISTENCY_HISTORY_LEN + 8)

        # Cached Binance hedge-mode probe (futures entries use positionSide).
        self._futures_hedge_ok: bool = False
        self._futures_hedge_ok_ts: float = 0.0
        self._futures_leg_status_cache: dict[str, tuple[float, float]] = {}

        # ── Stablecoins/cash tokens to skip during position recovery
        self._CASH_TOKENS = {'USDT','USDC','BUSD','TUSD','FDUSD','RLUSD','USD1',
                             'USDP','USDD','DAI','FRAX','GUSD','BNB'}

        # Real-time SL/TP monitor runs in its own thread
        self._sl_thread = threading.Thread(
            target=self._sl_monitor_loop, daemon=True, name="SLMonitor"
        )

        # Cache for market-cap proxy lookups: {symbol: (proxy_value_or_None, ts)}
        self._market_cap_cache = {}

    @staticmethod
    def _fixed_sl_tp_prices(entry_price: float, side: str) -> tuple[float, float]:
        """Derive SL/TP strictly from the configured fixed percentage settings."""
        entry = float(entry_price)
        sl_pct = max(1e-9, float(getattr(settings, "FIXED_STOP_LOSS_PCT", 0.06) or 0.06))
        tp_pct = max(1e-9, float(getattr(settings, "FIXED_TAKE_PROFIT_PCT", 0.18) or 0.18))
        is_short = str(side or "BUY").strip().upper() in ("SELL", "SHORT")
        if is_short:
            return entry * (1.0 + sl_pct), entry * (1.0 - tp_pct)
        return entry * (1.0 - sl_pct), entry * (1.0 + tp_pct)

    def _record_exchange_position_snapshot(
        self,
        symbol: str,
        *,
        side: str,
        qty: float,
        entry: float | None = None,
        mark: float | None = None,
        source: str = "exchange",
        is_manual: bool = False,
    ) -> None:
        snapshot = {
            "symbol": symbol,
            "side": str(side).upper(),
            "qty": float(qty),
            "entry": float(entry) if entry is not None else None,
            "mark": float(mark) if mark is not None else None,
            "source": source,
            "is_manual": bool(is_manual),
            "is_bot_trade": not bool(is_manual),
            "updated_ts": time.time(),
        }
        with self._exchange_snapshot_lock:
            self.exchange_position_snapshot[symbol] = snapshot

    def _purge_exchange_position_snapshot(self, symbol: str) -> None:
        with self._exchange_snapshot_lock:
            self.exchange_position_snapshot.pop(symbol, None)

    def _bot_active_trades_snapshot(self) -> dict:
        with self._trades_lock:
            return {
                sym: dict(trade)
                for sym, trade in self.active_trades.items()
                if not trade.get("is_manual")
            }

    def _manual_trade_block_reason(self, symbol: str) -> str | None:
        """
        Return a reason when the symbol should be treated as manual / read-only.

        The bot will not manage or open trades for symbols that are:
        - already tracked locally as manual, or
        - present in the latest exchange snapshot without a non-manual bot trade.
        """
        sym = str(symbol or "").upper().strip()
        if not sym:
            return None

        with self._trades_lock:
            trade = self.active_trades.get(sym)
            if trade and trade.get("is_manual"):
                side = str(trade.get("side", "BUY")).upper()
                return f"tracked manual {side} position"
            has_bot_trade = bool(trade and not trade.get("is_manual"))

        if has_bot_trade:
            return None

        with self._exchange_snapshot_lock:
            snap = dict(self.exchange_position_snapshot.get(sym) or {})

        qty = float(snap.get("qty", 0) or 0)
        if qty <= 1e-12:
            return None

        source = str(snap.get("source", "exchange"))
        side = str(snap.get("side", "BUY")).upper()
        return f"live {side} position detected ({source}, qty={qty:.4f})"

    def get_market_cap(self, symbol: str) -> float | None:
        """
        Estimate a market-cap proxy for the symbol.
        Binance does not expose true market cap, so we use 24h ticker volume when
        available and fall back to known majors. Returns None if the proxy cannot
        be obtained.
        """
        symbol = symbol.upper()
        ttl = float(getattr(settings, "MARKET_CAP_CACHE_TTL_SECONDS", 300) or 300)
        now = time.time()
        cached = self._market_cap_cache.get(symbol)
        if cached:
            cap, ts = cached
            if now - float(ts or 0.0) < ttl:
                return cap

        try:
            if symbol in {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"}:
                cap = 500_000_000_000.0
            else:
                tickers = self.exchange._api_call(
                    self.exchange.client.futures_ticker if self._is_futures_mode() else self.exchange.client.get_ticker,
                    weight=2,
                ) or []
                row = next((t for t in tickers if t.get("symbol") == symbol), None)
                quote_volume = float(row.get("quoteVolume", 0) or 0) if row else 0.0
                cap = quote_volume * 10.0 if quote_volume > 0 else 100_000_000.0 if row else None
            self._market_cap_cache[symbol] = (cap, now)
            return cap
        except Exception:
            self._market_cap_cache[symbol] = (None, now)
            return None

    def can_trade(self, symbol: str) -> bool:
        """BLOCK TRADE if market cap < MIN_MARKET_CAP."""
        market_cap = self.get_market_cap(symbol)
        if market_cap is None:
            logger.warning("[%s] Market cap proxy unavailable; allowing trade instead of blocking on unknown data.", symbol)
            return True
        if market_cap < settings.MIN_MARKET_CAP:
            logger.warning("[%s] BLOCK TRADE: Market cap $%.0f < $%.0f (MIN_MARKET_CAP)", 
                           symbol, market_cap, settings.MIN_MARKET_CAP)
            return False
        return True

    def _is_watch_only(self) -> bool:
        network_tripped = False
        if hasattr(self, 'exchange') and getattr(self.exchange, 'network_circuit_breaker_tripped', False):
            network_tripped = True
        return settings.WATCH_ONLY or self._runtime_watch_only or network_tripped

    def _futures_hedge_ok_for_new_entry(self) -> bool:
        """
        When FUTURES_POSITION_MODE=HEDGE, entries use LONG/SHORT positionSide.
        Without Binance dual-side (hedge) mode, those orders must not run.
        Also verifies no conflicting opposite-side position exists on the same symbol.
        """
        if not self._is_futures_mode():
            return True
        if not getattr(settings, "REQUIRE_VERIFIED_FUTURES_HEDGE", True):
            return True
        if str(settings.FUTURES_POSITION_MODE).strip().upper() != "HEDGE":
            return True
        now = time.time()
        if self._futures_hedge_ok and (now - self._futures_hedge_ok_ts) < 180.0:
            return True
        self.exchange.ensure_futures_account_config()
        time.sleep(0.2)
        live = self.exchange.get_futures_dual_side_mode()
        if live is None:
            live = self.exchange.get_futures_dual_side_mode()
        if live is True:
            self._futures_hedge_ok_ts = now
            self._futures_hedge_ok = True
            return True
        self._futures_hedge_ok = False
        if live is False:
            logger.error(
                "New trades blocked: Binance USD-M is One-Way but FUTURES_POSITION_MODE=HEDGE. "
                "Enable Hedge (dual-side) in Futures settings or set REQUIRE_VERIFIED_FUTURES_HEDGE=false.",
            )
            self._enqueue_notification(
                "ERROR",
                "Trades blocked: enable USD-M Hedge (dual-side) mode on Binance to match your bot config.",
            )
            return False
        logger.warning(
            "Could not verify USD-M position mode (API). Not opening new trades until hedge mode is confirmed."
        )
        self._enqueue_notification(
            "alert",
            "⏸ New entry skipped: could not verify Binance futures hedge (dual-side) mode.",
        )
        return False

    def _check_hedge_side_conflict(self, symbol: str, desired_side: str) -> bool:
        """
        In hedge mode, verify that opening the desired side won't conflict with
        an existing opposite-side position. Returns True if safe to proceed.
        """
        if not self._is_futures_mode():
            return True
        if str(settings.FUTURES_POSITION_MODE).strip().upper() != "HEDGE":
            return True
        opposite = "SHORT" if desired_side == "LONG" else "LONG"
        try:
            opp_qty = self.exchange.get_futures_hedge_position_qty(symbol, opposite)
            if opp_qty is not None and opp_qty > 1e-12:
                logger.warning(
                    "[%s] Hedge conflict: existing %s position (qty=%.4f) — blocking new %s entry",
                    symbol, opposite, opp_qty, desired_side,
                )
                self._enqueue_notification(
                    "alert",
                    f"⚠️ {symbol}: Cannot open {desired_side} — existing {opposite} position ({opp_qty:.4f}) in hedge mode",
                )
                return False
        except Exception:
            pass
        return True

    def _make_json_serializable(self, obj):
        """Recursively convert NumPy/Pandas types and other non-standard objects to standard Python types."""
        try:
            import numpy as np
            import pandas as pd
        except ImportError:
            np = None
            pd = None

        if isinstance(obj, dict):
            return {str(k): self._make_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [self._make_json_serializable(x) for x in obj]
        
        # NumPy/Pandas specific types
        if np is not None:
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return self._make_json_serializable(obj.tolist())
        
        if pd is not None:
            if isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            if isinstance(obj, (pd.Series, pd.DataFrame)):
                return self._make_json_serializable(obj.to_dict())
            if pd.isna(obj):
                return None
        
        # Standard types
        if isinstance(obj, bool):
            return bool(obj)
        if isinstance(obj, int):
            return int(obj)
        if isinstance(obj, float):
            return float(obj)
        
        if hasattr(obj, "item"): # Handle other numpy/pandas scalars
            return obj.item()
            
        return str(obj) if obj is not None else None

    def _notification_worker(self) -> None:
        while True:
            try:
                item = self._notify_queue.get(timeout=1)
            except queue.Empty:
                if not self._running:
                    break
                continue
            if item.get("__shutdown__"):
                self._notify_queue.task_done()
                break
            try:
                if item.get("endpoint") == "positions":
                    payload = self._make_json_serializable(item.get("payload", {}))
                    httpx.post(f"{DASHBOARD_URL}/api/positions", json=payload, timeout=5.0)
                elif item.get("endpoint") == "pair_status":
                    payload = self._make_json_serializable(item.get("payload", {}))
                    httpx.post(f"{DASHBOARD_URL}/api/pair-status", json=payload, timeout=5.0)
                else:
                    from datetime import datetime
                    payload = {
                        "type": item.get("type", "alert"),
                        "message": item.get("message", ""),
                        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    }
                    # Forward any other fields (symbol, signal, etc.)
                    for k, v in item.items():
                        if k not in payload and k != "endpoint":
                            payload[k] = v
                            
                    httpx.post(
                        f"{DASHBOARD_URL}/api/notifications",
                        json=self._make_json_serializable(payload),
                        timeout=2,
                    )
                    try:
                        self.notifier.dispatch_notification(item)
                    except Exception as notify_exc:
                        logger.debug("Outbound notification dispatch skipped: %s", notify_exc)
            except Exception as exc:
                ep = item.get("endpoint")
                if ep in ("pair_status", "positions"):
                    logger.warning("Dashboard push failed (%s): %s", ep or "?", exc)
            finally:
                self._notify_queue.task_done()

    def _enqueue_notification(self, msg_type: str, message: str, extra: dict = None):
        item = {"type": msg_type, "message": message}
        if extra:
            item.update(extra)
        try:
            self._notify_queue.put_nowait(item)
        except queue.Full:
            logger.warning("Notification queue full; dropping message.")

    def _enqueue_positions_push(self, snapshot: dict):
        try:
            self._notify_queue.put_nowait({"endpoint": "positions", "payload": {"positions": snapshot}})
        except queue.Full:
            logger.warning("Notification queue full; dropping positions push.")

    def _submit_aux(self, fn, *args, **kwargs):
        try:
            self._aux_executor.submit(fn, *args, **kwargs)
        except Exception:
            logger.exception("Aux executor submit failed")

    def _record_critical_failure(self, reason: str):
        now = time.time()
        window = settings.DEGRADE_ERROR_WINDOW_SECONDS
        self._critical_error_times = [t for t in self._critical_error_times if now - t <= window]
        self._critical_error_times.append(now)
        if self._runtime_watch_only:
            return
        if len(self._critical_error_times) >= settings.DEGRADE_MAX_CRITICAL_ERRORS:
            self._runtime_watch_only = True
            logger.error(
                "Safety degrade activated: switching to WATCH_ONLY behavior after %d critical errors in %ds. Last=%s",
                len(self._critical_error_times), window, reason
            )
            self._enqueue_notification(
                "alert",
                f"🛑 Safety mode enabled (WATCH_ONLY runtime): {len(self._critical_error_times)} critical errors/{window}s. Last: {reason}"
            )

    # ── Strategy selector ───────────────────────────────────────────────────
    def _refresh_strategy_perf_cache(self, ttl_seconds: float = 30.0) -> None:
        now = time.time()
        if now - self._strategy_perf_cache_ts < ttl_seconds and self._strategy_perf_cache:
            return
        try:
            rows = self.db.get_strategy_stats()
            self._strategy_perf_cache = {str(r.get("strategy", "")): r for r in rows}
            self._strategy_perf_cache_ts = now
        except Exception:
            self._strategy_perf_cache = {}
            self._strategy_perf_cache_ts = now

    def _is_strategy_profitable(self, strategy_name: str, min_trades: int = 2) -> bool | None:
        self._refresh_strategy_perf_cache()
        row = self._strategy_perf_cache.get(strategy_name)
        if not row:
            return None  # unknown yet, no stats
        trade_count = int(row.get("trade_count", 0) or 0)
        total_pnl = float(row.get("total_pnl", 0.0) or 0.0)
        if trade_count < min_trades:
            return None  # not enough evidence
        return total_pnl > 0

    def _select_strategy(self, regime: str):
        # Force EMA Crossover strategy as requested
        return self.ema_strategy

    # ── Dashboard health/pair-status push helpers ────────────────────────────
    def _push_pair_statuses(self):
        with self._status_lock:
            push_pair_statuses(self)

    def _recover_positions(self):
        """
        On startup, scan the exchange for any crypto balances > $1 and reconstruct
        them in active_trades so the SL monitor, equity calc, and dashboard track them.
        Spot mode: only restore if a matching open trade exists in the DB (prevents
        phantom trades from manual holdings).
        """
        if self._is_futures_mode():
            self._recover_futures_positions()
            return
        try:
            account = self.exchange.get_account() or {}
            balances = account.get('balances', [])
            recovered = []
            for b in balances:
                asset = b['asset'].upper()
                qty   = float(b.get('free', 0)) + float(b.get('locked', 0))
                if asset in self._CASH_TOKENS or qty <= 0:
                    continue
                sym = asset + 'USDT'
                try:
                    ticker = self.exchange.get_symbol_ticker(symbol=sym)
                    if not ticker:
                        continue
                    price  = float(ticker['price'])
                except Exception:
                    continue
                value = qty * price
                if value < 1.0:   # skip dust < $1
                    continue
                # Validate against DB: only restore if there's an open trade for this symbol
                db_trade = self.db.get_open_trade(sym)
                if not db_trade:
                    logger.info(
                        "[Recovery] Skipping %s (qty=%.4f, value=$%.2f) — no open trade in DB (likely manual holding)",
                        sym, qty, value,
                    )
                    continue
                entry    = db_trade['entry_price']
                sl = None
                tp = None
                cached_df = self.data_feed.ohlcv_data.get(sym)
                ai_rec = float(db_trade.get('ai_confidence', 0.5)) if db_trade else 0.5
                reg_rec = str(db_trade.get('regime', 'UNKNOWN')) if db_trade else 'UNKNOWN'
                df_use = cached_df if cached_df is not None and not cached_df.empty else None
                if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
                    sl, tp = self._fixed_sl_tp_prices(entry, "BUY")
                elif df_use is not None and len(df_use) >= 14:
                    try:
                        sl, tp = self.risk_manager.build_entry_sl_tp(df_use, entry, "BUY", ai_rec, reg_rec)
                    except Exception:
                        sl = tp = None
                if sl is None or tp is None:
                    sl, tp = self._fixed_sl_tp_prices(entry, "BUY")
                trade_id = db_trade['id'] if db_trade else None
                with self._trades_lock:
                    self.active_trades[sym] = {
                        'trade_id':    trade_id,
                        'qty':         qty,
                        'entry':       entry,
                        'sl':          sl,
                        'tp':          tp,
                        'side':        'BUY',
                        'ai_conf':     db_trade.get('ai_confidence', 0.5) if db_trade else 0.5,
                        'regime':      db_trade.get('regime', 'UNKNOWN')  if db_trade else 'UNKNOWN',
                        'strategy':    db_trade.get('strategy', 'RECOVERY') if db_trade else 'RECOVERY',
                        'opened_ts':   time.time(),
                        'original_sl': sl,
                    }
                logger.info("[Recovery] Restored position: %s qty=%.4f entry=%.6f value=$%.2f",
                            sym, qty, entry, value)
            if recovered:
                self._enqueue_notification("alert",
                    f"🔄 Recovered {len(recovered)} open positions: {', '.join(recovered)}")
            else:
                logger.info("[Recovery] No open positions found on exchange.")
        except Exception:
            logger.exception("Position recovery error")

    def _recover_futures_positions(self):
        """
        On startup in futures mode, reconstruct non-zero USD-M positions.
        """
        try:
            positions = self.exchange._api_call(self.exchange.client.futures_position_information, weight=5)
            if positions is None:
                logger.error("[Recovery] Failed to fetch positions from exchange (API Error). Aborting recovery to avoid state desync.")
                return
                
            recovered = []
            for pos in positions:
                symbol = str(pos.get("symbol", "")).upper()
                # 1. Monitor all USDT pairs with active positions on the exchange
                if not symbol.endswith("USDT"):
                    continue
                amt = float(pos.get("positionAmt", 0) or 0)
                if not symbol or amt == 0:
                    continue
                entry = float(pos.get("entryPrice", 0) or 0)
                if entry <= 0:
                    continue
                mark = float(pos.get("markPrice", entry) or entry)
                # 2. Ignore position notional value less than 1.0 USDT (dust filter)
                if abs(amt) * mark < 1.0:
                    continue

                # 3. Check DB to see if this trade was opened by the bot
                db_trade = self.db.get_open_trade(symbol)
                if db_trade:
                    is_manual = False
                    trade_id = db_trade.get("id")
                    strategy = db_trade.get("strategy", "RECOVERY")
                    ai_conf = float(db_trade.get("ai_confidence", 0.5))
                    regime = str(db_trade.get("regime", "UNKNOWN"))
                else:
                    is_manual = True
                    trade_id = None
                    strategy = "MANUAL"
                    ai_conf = 0.0
                    regime = "UNKNOWN"

                qty = abs(amt)
                side = "BUY" if amt > 0 else "SELL"
                df_sym = self.data_feed.ohlcv_data.get(symbol)
                df_use = df_sym if df_sym is not None and not df_sym.empty else None
                sl = None
                tp = None
                if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
                    sl, tp = self._fixed_sl_tp_prices(entry, side)
                elif df_use is not None and len(df_use) >= 14:
                    try:
                        sl, tp = self.risk_manager.build_entry_sl_tp(df_use, entry, side, ai_conf, regime)
                    except Exception:
                        sl = tp = None
                if sl is None or tp is None:
                    sl, tp = self._fixed_sl_tp_prices(entry, side)
                if is_manual:
                    sl = None
                    tp = None

                with self._trades_lock:
                    self.active_trades[symbol] = {
                        "trade_id": trade_id,
                        "qty": qty,
                        "entry": entry,
                        "sl": sl,
                        "tp": tp,
                        "side": side,
                        "positionSide": "LONG" if side == "BUY" else "SHORT",
                        "ai_conf": ai_conf,
                        "regime": regime,
                        "indicators": {
                            "rsi": 50.0,
                            "adx": 0.0,
                            "mfi": 50.0,
                        },
                        "original_sl": sl,
                        "strategy": strategy,
                        "opened_ts": time.time(),
                        "is_manual": is_manual,
                    }
                self._record_exchange_position_snapshot(
                    symbol,
                    side=side,
                    qty=qty,
                    entry=entry,
                    mark=mark,
                    source="recovery_manual" if is_manual else "recovery",
                    is_manual=is_manual,
                )
                recovered.append(f"{symbol}({side} {qty:.4f}@${mark:.4f})")
                logger.info(
                    "[Recovery:Futures] Restored position: %s side=%s qty=%.4f entry=%.6f mark=%.6f is_manual=%s",
                    symbol, side, qty, entry, mark, is_manual
                )
                if (not is_manual) and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
                    self._schedule_futures_exchange_stop_loss(symbol, sl)

            if recovered:
                self._enqueue_notification(
                    "alert",
                    f"🔄 Recovered {len(recovered)} futures positions: {', '.join(recovered)}",
                )
            else:
                logger.info("[Recovery:Futures] No open futures positions found on exchange.")
        except Exception:
            logger.exception("Futures position recovery error")

    def _push_health(self):
        push_health(self)

    def _push_memory_report(self):
        push_memory_report(self)

    def _run_ai_eval(self, ai_data: dict):
        sym = ai_data.get("symbol", "?")
        sig = ai_data.get("signal", "?")
        mode = "position_review" if ai_data.get("position_review") else "entry_or_manage"
        ai_data["_eval_start_ts"] = time.time()
        logger.info("[AI] %s cloud eval | %s | signal=%s | mode=%s", getattr(self.ai_insight, "provider_label", "AI"), sym, sig, mode)
        return run_async(self.ai_insight.evaluate_signal(ai_data), timeout=float(settings.NIM_EVAL_TIMEOUT_SECONDS))

    def _is_ai_response_stale(self, ai_data: dict, df) -> bool:
        """
        Reject AI responses if the underlying market data is older than the latest candle.
        Prevents whipsaw exits based on stale price information after long AI latency.
        """
        start_ts = ai_data.get("_eval_start_ts", 0)
        if start_ts <= 0:
            return False
        elapsed = time.time() - start_ts
        max_latency = float(getattr(settings, "NIM_MAX_ACCEPTABLE_LATENCY_SECONDS", 120))
        if elapsed > max_latency:
            logger.warning(
                "[AI] Response stale: %.0fs elapsed > %.0fs max — rejecting",
                elapsed, max_latency,
            )
            return True
        return False

    def _effective_futures_leverage(self) -> int:
        """Single policy with ``RiskManager.get_leverage`` (DB closed trades + win rate)."""
        return self.risk_manager.get_leverage()

    def _symbol_entry_cooldown_active(self, symbol: str) -> bool:
        with self._gate_state_lock:
            until = float(self._symbol_cooldown_until.get(symbol, 0.0) or 0.0)
        return time.time() < until

    def _apply_symbol_cooldown_after_entry(self, symbol: str) -> None:
        with self._gate_state_lock:
            until = time.time() + settings.SYMBOL_ENTRY_COOLDOWN_MINUTES * 60
            prev = float(self._symbol_cooldown_until.get(symbol, 0.0) or 0.0)
            self._symbol_cooldown_until[symbol] = max(prev, until)

    def _apply_symbol_cooldown_after_close(self, symbol: str, pnl: float, reason: str) -> None:
        if settings.SIGNAL_FLIP_SKIPS_EXIT_COOLDOWN and reason == "signal_flip":
            return
        with self._gate_state_lock:
            if pnl < 0:
                until = time.time() + settings.SYMBOL_LOSS_COOLDOWN_HOURS * 3600
            else:
                until = time.time() + settings.SYMBOL_ENTRY_COOLDOWN_MINUTES * 60
            prev = float(self._symbol_cooldown_until.get(symbol, 0.0) or 0.0)
            self._symbol_cooldown_until[symbol] = max(prev, until)

    def _get_ai_hist(self, symbol: str) -> deque:
        """Return deque for symbol; caller must hold ``_gate_state_lock`` when mutating."""
        if symbol not in self._ai_decision_history:
            self._ai_decision_history[symbol] = deque(maxlen=self._ai_hist_maxlen)
        return self._ai_decision_history[symbol]

    def _ai_last_three_all_wait_or_reject(self, symbol: str) -> bool:
        n = settings.AI_CONSISTENCY_HISTORY_LEN
        with self._gate_state_lock:
            hist = self._get_ai_hist(symbol)
            if len(hist) < n:
                return False
            tail = list(hist)[-n:]
        return all(x in ("WAIT", "REJECT") for x in tail)

    def _register_cloud_ai_decision_for_entry(self, symbol: str, decision: str) -> dict:
        """
        Track cloud AI outcomes for entry signals. Returns flags for flip-flop block and approve streak.
        """
        decision = str(decision or "").upper().strip()
        flip_blocked = False
        with self._gate_state_lock:
            hist = self._get_ai_hist(symbol)
            hist.append(decision)
            if settings.AI_BLOCK_FLIP_FLOP_APPROVE and len(hist) >= 3:
                a, b, c = list(hist)[-3:]
                if a == "APPROVE" and b == "REJECT" and c == "APPROVE":
                    flip_blocked = True
            streak = 0
            for x in reversed(hist):
                if x == "APPROVE":
                    streak += 1
                else:
                    break
        req = int(settings.AI_APPROVE_STREAK_REQUIRED)
        if getattr(settings, "DISCIPLINE_STRICT", False):
            req = max(req, 3)
        ready = (
            decision == "APPROVE"
            and streak >= req
            and not flip_blocked
        )
        return {"flip_blocked": flip_blocked, "approve_streak": streak, "ready": ready}

    def _run_ai_eval_for_signal(
        self,
        symbol: str,
        ai_data: dict,
        already_open: bool,
        *,
        force_cloud: bool = False,
    ) -> tuple[dict, bool]:
        """
        Run cloud AI evaluation for a signal. New entries always hit the API.
        Open positions reuse the last evaluation until ACTIVE_TRADE_AI_INTERVAL_SECONDS elapses.
        Returns (eval_dict, ran_cloud_eval).
        """
        interval = float(getattr(settings, "ACTIVE_TRADE_AI_INTERVAL_SECONDS", 60))
        interval = max(5.0, interval)
        now = time.time()

        def _apply_fallback_if_needed(val: dict) -> dict:
            is_fallback = False
            if not val or not isinstance(val, dict):
                is_fallback = True
            elif val.get("decision") == "WAIT" and val.get("confidence", 0) == 0:
                reason = str(val.get("reason", "")).lower()
                if any(x in reason for x in ("inactive", "error", "failed", "timeout", "stale")):
                    is_fallback = True

            if is_fallback:
                strat_sig = ai_data.get("signal", "HOLD")
                strat_conf = float(ai_data.get("confidence", 50))
                logger.warning(
                    "[%s] AI evaluation failed or inactive. Falling back to strategy signal %s with decayed confidence %d.",
                    symbol, strat_sig, int(strat_conf * 0.8)
                )
                return {
                    "decision": "APPROVE" if strat_sig in ("BUY", "SELL") else "HOLD",
                    "confidence": int(strat_conf * 0.8),
                    "reason": f"AI fallback: {val.get('reason', 'AI failed/inactive') if isinstance(val, dict) else 'AI empty'}.",
                    "risk_level": "MEDIUM",
                    "quality": "MEDIUM",
                    "confidence_adjustment": 0,
                }
            return val

        if not already_open:
            ev = self._run_ai_eval(ai_data)
            if isinstance(ev, dict) and self._is_ai_response_stale(ai_data, None):
                strat_sig = ai_data.get("signal", "HOLD")
                strat_conf = float(ai_data.get("confidence", 50))
                logger.warning("[%s] AI response stale. Falling back to strategy signal with decayed confidence %d.", symbol, int(strat_conf * 0.8))
                ev = {
                    "decision": "APPROVE" if strat_sig in ("BUY", "SELL") else "HOLD",
                    "confidence": int(strat_conf * 0.8),
                    "reason": "AI response stale; using strategy signal fallback.",
                    "risk_level": "MEDIUM",
                    "quality": "MEDIUM",
                    "confidence_adjustment": 0,
                }
                return ev, True
            ev = _apply_fallback_if_needed(ev)
            return ev if isinstance(ev, dict) else {}, True

        if force_cloud:
            ev = self._run_ai_eval(ai_data)
            ev = _apply_fallback_if_needed(ev)
            with self._trades_lock:
                if symbol in self.active_trades:
                    self.active_trades[symbol]["last_ai_eval_ts"] = now
                    self.active_trades[symbol]["last_ai_eval"] = ev
            return ev, True

        with self._trades_lock:
            trade = self.active_trades.get(symbol)
            if not trade:
                ev = self._run_ai_eval(ai_data)
                ev = _apply_fallback_if_needed(ev)
                return ev if isinstance(ev, dict) else {}, True
            last_ts = float(trade.get("last_ai_eval_ts", 0) or 0)
            cached = trade.get("last_ai_eval")

        if isinstance(cached, dict) and (now - last_ts) < interval:
            age = now - last_ts
            logger.debug(
                "[AI] %s using cached AI eval (age=%.0fs / interval=%.0fs)",
                symbol, age, interval,
            )
            return dict(cached), False

        ev = self._run_ai_eval(ai_data)
        ev = _apply_fallback_if_needed(ev)
        with self._trades_lock:
            if symbol in self.active_trades:
                self.active_trades[symbol]["last_ai_eval_ts"] = now
                self.active_trades[symbol]["last_ai_eval"] = ev
        return ev, True

    async def _heartbeat_loop(self):
        """Broadcast health metrics and balance periodically."""
        while self._running:
            try:
                # 1. Health Status
                stats = await self.health.get_status()
                
                # 2. Performance Summary
                bot_trades = self._bot_active_trades_snapshot()
                perf = self.portfolio.get_performance_summary(bot_trades)
                with self._trades_lock:
                    n_open = len(bot_trades)
                    n_pairs = len(self.active_pairs)
                logger.info(
                    "Heartbeat | pairs=%d | open_trades=%d | equity=%.2f | latency=%dms",
                    n_pairs,
                    n_open,
                    perf["current_balance"],
                    stats["api_latency_ms"],
                )
            except Exception as e:
                logger.error(f"Heartbeat loop error: {e}")
            await asyncio.sleep(max(60, getattr(settings, "HEARTBEAT_INTERVAL_SEC", 30)))

    async def _reconciliation_loop(self):
        """
        Periodically pull exchange positions into a separate snapshot store.
        This keeps Binance-side positions visible without rewriting or clearing
        the bot's own local trade records.
        """
        logger.info("Position reconciliation task started.")
        while self._running:
            try:
                if not self.exchange or not self.exchange.client:
                    await asyncio.sleep(getattr(settings, "RECONCILIATION_INTERVAL_SEC", 60))
                    continue
                
                # Fetch actual positions from exchange
                exchange_positions = {}
                raw_futures_positions = {}
                if self._is_futures_mode():
                    raw = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda: self.exchange._api_call(
                            self.exchange.client.futures_position_information, weight=5
                        )
                    )
                    for p in raw or []:
                        sym = p.get("symbol")
                        # 1. Monitor all USDT pairs with active positions on the exchange
                        if not sym.endswith("USDT"):
                            continue
                        # 2. Ignore flat or near-flat positions (dust filter)
                        entry = float(p.get("entryPrice", 0) or 0)
                        if entry <= 0:
                            continue
                        amt = float(p.get("positionAmt", 0) or 0)
                        mark = float(p.get("markPrice", entry) or entry)
                        # 3. Ignore position notional value less than 1.0 USDT (dust)
                        if abs(amt) * mark < 1.0:
                            continue
                        exchange_positions[sym] = amt
                        raw_futures_positions[sym] = p
                else:
                    # Spot mode
                    acc = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda: self.exchange._api_call(
                            self.exchange.client.get_account, weight=10
                        )
                    )
                    if not acc:
                        acc = {}
                    for b in acc.get("balances", []):
                        asset = b["asset"].upper()
                        if asset in {"USDT", "USDC", "BUSD", "BNB"}:
                            continue
                        sym = asset + "USDT"
                        # We want to monitor all USDT spot positions on the exchange (dynamic manual trade monitoring!)
                        qty = float(b["free"]) + float(b["locked"])
                        if qty > 1e-4:
                            exchange_positions[sym] = qty
                
                with self._exchange_snapshot_lock:
                    current_symbols = set(self.exchange_position_snapshot.keys())

                for sym, qty in exchange_positions.items():
                    if self._is_futures_mode():
                        p = raw_futures_positions.get(sym, {})
                        entry = float(p.get("entryPrice", 0) or 0)
                        mark = float(p.get("markPrice", entry) or entry)
                        side = "BUY" if float(p.get("positionAmt", 0) or 0) > 0 else "SELL"
                        with self._trades_lock:
                            is_manual = bool(self.active_trades.get(sym, {}).get("is_manual", False))
                    else:
                        try:
                            ticker = await asyncio.get_event_loop().run_in_executor(
                                None,
                                lambda: self.exchange.get_symbol_ticker(symbol=sym)
                            )
                            mark = float(ticker.get("price", 0) or 0)
                        except Exception:
                            mark = 0.0
                        entry = mark
                        side = "BUY"
                        is_manual = False
                    self._record_exchange_position_snapshot(
                        sym,
                        side=side,
                        qty=abs(float(qty)),
                        entry=entry,
                        mark=mark,
                        source="reconciliation",
                        is_manual=is_manual,
                    )

                for sym in current_symbols - set(exchange_positions.keys()):
                    self._purge_exchange_position_snapshot(sym)

                logger.info(
                    "Exchange snapshot updated | mode=%s | positions=%d | tracked=%d",
                    "FUTURES" if self._is_futures_mode() else "SPOT",
                    len(exchange_positions),
                    len(self.exchange_position_snapshot),
                )
                    
            except Exception as e:
                logger.error("Error in reconciliation task: %s", e)
                
            await asyncio.sleep(getattr(settings, "RECONCILIATION_INTERVAL_SEC", 60)) # Configurable check interval

    # ── Candle callback (called from WebSocket thread per symbol) ───────────
    def on_candle(self, symbol: str, df):
        if not self._running:
            return
        try:
            self._executor.submit(self._process_signal, symbol, df)
        except Exception:
            logger.exception("Unhandled error in on_candle for %s", symbol)

    def _process_signal(self, symbol: str, df):
        try:
            process_signal(self, symbol, df)
        except Exception:
            logger.exception("SignalProcessor failed for %s", symbol)

    def _is_futures_mode(self) -> bool:
        return settings.MARKET_TYPE == "FUTURES"

    def _perform_initial_scan(self):
        """Fetch historical data for all pairs and run an initial signal scan so the dashboard populates immediately."""
        logger.info("Performing initial market scan for %d pairs...", len(self.active_pairs))
        
        # Pre-populate pair statuses so the dashboard is not empty during the first scan
        for symbol in self.active_pairs:
            with self._status_lock:
                if symbol not in self._pair_statuses:
                    self._pair_statuses[symbol] = {
                        "symbol": symbol,
                        "signal": "HOLD",
                        "strategy": "Scanning...",
                        "regime": "PENDING",
                        "conf": 0.0,
                        "score": 0,
                        "price": 0.0,
                        "indicators": {
                            "rsi": 50.0,
                            "adx": 0.0,
                            "mfi": 50.0,
                        },
                        "ema": "—",
                        "vol": "—",
                        "reasoning": f"Initial scan in progress for {symbol}...",
                        "ai_decision": "WAIT",
                        "ai_streak": 0,
                        "ts": time.strftime("%H:%M:%S"),
                    }
        self._push_pair_statuses()

        for symbol in self.active_pairs:
            # Kick off a scan for each pair
            self._executor.submit(self._initial_scan_task, symbol)

    def _initial_scan_task(self, symbol: str):
        try:
            # Use a small limit to speed up startup
            ohlcv = self.exchange.get_historical_ohlcv(symbol, settings.TIMEFRAME, limit=100)
            if ohlcv:
                df = self.data_feed.prepare_df(ohlcv)
                # Run the full processing logic
                process_signal(self, symbol, df)
        except Exception as e:
            logger.exception("[%s] Initial scan task failed: %s", symbol, e)

    def _get_live_position_count(self, include_manual: bool = False) -> int:
        """Query exchange directly for non-zero position count.

        When include_manual=True, count all live positions on the exchange/account.
        Otherwise, count only bot-managed positions.
        """
        try:
            if self._is_futures_mode():
                pos = self.exchange._api_call(self.exchange.client.futures_position_information, weight=5)
                if pos:
                    if include_manual:
                        return sum(1 for p in pos if float(p.get("positionAmt", 0)) != 0)
                    with self._trades_lock:
                        bot_symbols = {sym for sym, t in self.active_trades.items() if not t.get("is_manual")}
                    return sum(1 for p in pos if p.get("symbol") in bot_symbols and float(p.get("positionAmt", 0)) != 0)
            else:
                acc = self.exchange.get_account()
                if acc:
                    if include_manual:
                        return sum(
                            1
                            for b in acc.get("balances", [])
                            if float(b.get("free", 0)) + float(b.get("locked", 0)) > 1.0
                            and b.get("asset", "").upper() not in {"USDT", "USDC", "BUSD", "BNB"}
                        )
                    with self._trades_lock:
                        bot_symbols = {sym for sym, t in self.active_trades.items() if not t.get("is_manual")}
                    return sum(1 for b in acc.get("balances", []) if (b.get("asset").upper() + "USDT") in bot_symbols and float(b.get("free", 0)) + float(b.get("locked", 0)) > 1.0)
        except Exception:
            pass
        # Fallback to local count
        with self._trades_lock:
            if include_manual:
                return len(self.active_trades)
            return sum(1 for t in self.active_trades.values() if not t.get("is_manual"))

    # ── Order execution ─────────────────────────────────────────────────────
    def _execute_buy(self, symbol, strategy_name, df, ai_confidence, regime,
                 ai_quality="MEDIUM", ai_risk_level="MEDIUM", ai_confidence_adjustment=0,
                 adx=0.0, mfi=50.0, macd=0.0, atr=0.0):
        live_count = self._get_live_position_count(include_manual=True)
        logger.info(
            "\n"
            "==================================================\n"
            "=== EXECUTION BUY ATTEMPT ===\n"
            f"Symbol: {symbol}\n"
            f"Strategy: {strategy_name}\n"
            f"Regime: {regime}\n"
            f"AI Confidence: {ai_confidence:.2f}\n"
            f"AI Quality: {ai_quality} | AI Risk Level: {ai_risk_level}\n"
            f"Open Positions: {live_count}/{settings.MAX_OPEN_TRADES}\n"
            "=================================================="
        )
        # 0. Market Cap Check
        if not self.can_trade(symbol):
            logger.warning("[%s] BUY REJECTED: Market cap check failed.", symbol)
            return
            
        # 1. Final Safety Check
        if live_count >= settings.MAX_OPEN_TRADES:
            logger.warning("[%s] BLOCKING BUY: Account has %d trades (Max: %d)", 
                           symbol, live_count, settings.MAX_OPEN_TRADES)
            return

        if self._is_futures_mode() and not self._futures_hedge_ok_for_new_entry():
            return

        if self._is_futures_mode() and not self._check_hedge_side_conflict(symbol, "LONG"):
            return

        manual_block = self._manual_trade_block_reason(symbol)
        if manual_block:
            logger.info("[%s] BUY blocked — %s", symbol, manual_block)
            return

        entry_price = float(df["close"].iloc[-1])
        balance     = self.portfolio.get_current_balance()
        if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
            stop_loss, take_profit = self._fixed_sl_tp_prices(entry_price, "BUY")
        else:
            stop_loss, take_profit = self.risk_manager.build_entry_sl_tp(
                df, entry_price, "BUY", ai_confidence, regime
            )
        risk_d = abs(entry_price - stop_loss)
        r_mult = abs(take_profit - entry_price) / risk_d if risk_d > 1e-18 else 0.0

        if getattr(settings, "REQUIRE_SL_TP_BRACKET_BEFORE_OPEN", True):
            if not self.risk_manager.entry_has_distinct_sl_and_tp("BUY", entry_price, stop_loss, take_profit):
                logger.warning("[%s] BUY blocked — SL/TP must bracket entry (SL < entry < TP).", symbol)
                self._enqueue_notification(
                    "alert",
                    f"⏸ {symbol} BUY skipped: invalid SL/TP (need both below/above entry).",
                )
                return

        if not self.risk_manager.validate_risk_reward(entry_price, stop_loss, [take_profit]):
            logger.warning("[%s] Trade rejected — poor R:R.", symbol)
            return

        quantity = self.risk_manager.calculate_position_size(
            balance, entry_price, stop_loss, ai_confidence, side="BUY", regime=regime
        )
        if quantity <= 0:
            logger.warning("[%s] Calculated quantity=0, skipping.", symbol)
            return

        adj = self.risk_manager.enforce_min_notional_and_min_tp_profit(
            entry_price,
            stop_loss,
            take_profit,
            quantity,
            "BUY",
            balance,
            lock_tp=bool(getattr(settings, "USE_FIXED_SL_TP_PCT", False)),
        )
        if adj is None:
            logger.warning(
                "[%s] BUY skipped — cannot satisfy MIN_ORDER_NOTIONAL (%.0f) / MIN_TAKE_PROFIT_PROFIT_USDT (%.0f).",
                symbol,
                float(getattr(settings, "MIN_ORDER_NOTIONAL_USDT", 0) or 0),
                float(getattr(settings, "MIN_TAKE_PROFIT_PROFIT_USDT", 0) or 0),
            )
            return
        quantity, take_profit = adj
        if not self.risk_manager.entry_has_distinct_sl_and_tp("BUY", entry_price, stop_loss, take_profit):
            logger.warning("[%s] BUY blocked after size adjust — SL/TP bracket invalid.", symbol)
            return
        if not self.risk_manager.validate_risk_reward(entry_price, stop_loss, [take_profit]):
            logger.warning("[%s] BUY rejected after size adjust — poor R:R.", symbol)
            return

        if self._is_watch_only():
            logger.info("[%s] WATCH_ONLY mode: skipping real BUY execution.", symbol)
            self._enqueue_notification("alert", f"👀 WATCH_ONLY: {symbol} BUY signal ignored (Live Feed Only)")
            return
        position_side = "LONG" if self._is_futures_mode() else None
        lev = self._effective_futures_leverage() if self._is_futures_mode() else None
        order = self.order_manager.execute_market_order(
            symbol,
            "BUY",
            quantity,
            current_price=entry_price,
            position_side=position_side,
            futures_leverage=lev,
        )
        if not order:
            self._record_critical_failure(f"buy_order_failed_{symbol}")
            return

        fill_price = self._extract_fill_price(order, entry_price)
        trade_id   = self.db.log_trade(
            symbol, "BUY", quantity, fill_price, strategy_name,
            ai_confidence=ai_confidence, regime=regime,
        )

        with self._trades_lock:
            self.active_trades[symbol] = {
                "trade_id": trade_id,
                "qty":      quantity,
                "entry":    fill_price,
                "sl":       stop_loss,
                "tp":       take_profit,
                "side":     "BUY",
                "ai_conf":  ai_confidence,
                "regime":   regime,
                "strategy": strategy_name,
                "opened_ts": time.time(),
                "original_sl": stop_loss,
            }

        # ── Record to episodic memory ─────────────────────────────────────
        last_row     = df.iloc[-1]
        rsi_val      = float(last_row.get("rsi", 50))
        ema_fast     = float(last_row.get("ema_fast", fill_price))
        ema_slow     = float(last_row.get("ema_slow", fill_price))
        ema_trend    = "UP" if ema_fast > ema_slow else "DOWN"
        vol_mean     = df["volume"].tail(20).mean()
        curr_vol     = float(last_row.get("volume", vol_mean))
        vol_profile  = "HIGH" if curr_vol > vol_mean * 1.5 else "LOW" if curr_vol < vol_mean * 0.5 else "NORMAL"
        mem_id = self.bot_memory.record_trade_open(
            symbol=symbol, side="BUY", strategy=strategy_name, regime=regime,
            rsi=rsi_val, ema_trend=ema_trend, vol_profile=vol_profile,
            ai_decision="APPROVE", ai_conf=ai_confidence, entry_price=fill_price,
            ai_quality=ai_quality, ai_confidence_adjustment=ai_confidence_adjustment,
            ai_risk_level=ai_risk_level, adx=adx, mfi=mfi, macd=macd, atr=atr,
        )
        with self._trades_lock:
            self._memory_ids[symbol] = mem_id

        logger.info("[%s] BUY filled @ %.6f | qty=%.6f | SL=%.6f | TP=%.6f | mem_id=%d | TP R×=%.2f",
                    symbol, fill_price, quantity, stop_loss, take_profit, mem_id, r_mult)
        self.notifier.alert_trade_opened(
            symbol, "BUY", fill_price, quantity, stop_loss, take_profit,
            extra_info=f"AI={ai_confidence:.2f} regime={regime}",
        )
        self._enqueue_notification("trade_open",
            f"BUY {symbol} @ {fill_price:.4f} | qty={quantity} | SL={stop_loss:.4f} | TP={take_profit:.4f}")
        self._apply_symbol_cooldown_after_entry(symbol)
        self._submit_aux(self._push_health)
        if self._is_futures_mode() and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
            if not self._place_bracket_sync(symbol, stop_loss, take_profit, "LONG", quantity, fill_price):
                logger.error("[%s] Bracket placement failed — closing position to avoid naked exposure", symbol)
                self._execute_sell(symbol, "bracket_failed")
                return

    def _execute_short(self, symbol, strategy_name, df, ai_confidence, regime,
                   ai_quality="MEDIUM", ai_risk_level="MEDIUM", ai_confidence_adjustment=0,
                   adx=0.0, mfi=50.0, macd=0.0, atr=0.0):
        live_count = self._get_live_position_count(include_manual=True)
        logger.info(
            "\n"
            "==================================================\n"
            "=== EXECUTION SHORT ATTEMPT ===\n"
            f"Symbol: {symbol}\n"
            f"Strategy: {strategy_name}\n"
            f"Regime: {regime}\n"
            f"AI Confidence: {ai_confidence:.2f}\n"
            f"AI Quality: {ai_quality} | AI Risk Level: {ai_risk_level}\n"
            f"Open Positions: {live_count}/{settings.MAX_OPEN_TRADES}\n"
            "=================================================="
        )
        # 0. Market Cap Check
        if not self.can_trade(symbol):
            logger.warning("[%s] SHORT REJECTED: Market cap check failed.", symbol)
            return

        # 1. Final Safety Check
        if live_count >= settings.MAX_OPEN_TRADES:
            logger.warning("[%s] BLOCKING SHORT: Account has %d trades (Max: %d)", 
                           symbol, live_count, settings.MAX_OPEN_TRADES)
            return

        if self._is_futures_mode() and not self._futures_hedge_ok_for_new_entry():
            return

        if self._is_futures_mode() and not self._check_hedge_side_conflict(symbol, "SHORT"):
            return

        manual_block = self._manual_trade_block_reason(symbol)
        if manual_block:
            logger.info("[%s] SHORT blocked — %s", symbol, manual_block)
            return

        entry_price = float(df["close"].iloc[-1])
        balance = self.portfolio.get_current_balance()
        if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
            stop_loss, take_profit = self._fixed_sl_tp_prices(entry_price, "SELL")
        else:
            stop_loss, take_profit = self.risk_manager.build_entry_sl_tp(
                df, entry_price, "SELL", ai_confidence, regime
            )
        risk_d = abs(stop_loss - entry_price)
        r_mult = abs(entry_price - take_profit) / risk_d if risk_d > 1e-18 else 0.0

        if getattr(settings, "REQUIRE_SL_TP_BRACKET_BEFORE_OPEN", True):
            if not self.risk_manager.entry_has_distinct_sl_and_tp("SELL", entry_price, stop_loss, take_profit):
                logger.warning("[%s] SHORT blocked — SL/TP must bracket entry (TP < entry < SL).", symbol)
                self._enqueue_notification(
                    "alert",
                    f"⏸ {symbol} SHORT skipped: invalid SL/TP (need both sides of entry).",
                )
                return

        if not self.risk_manager.validate_risk_reward(entry_price, stop_loss, [take_profit]):
            logger.warning("[%s] Short rejected - poor R:R.", symbol)
            return

        quantity = self.risk_manager.calculate_position_size(
            balance, entry_price, stop_loss, ai_confidence, side="SELL", regime=regime
        )
        if quantity <= 0:
            logger.warning("[%s] Calculated short quantity=0, skipping.", symbol)
            return

        adj = self.risk_manager.enforce_min_notional_and_min_tp_profit(
            entry_price,
            stop_loss,
            take_profit,
            quantity,
            "SELL",
            balance,
            lock_tp=bool(getattr(settings, "USE_FIXED_SL_TP_PCT", False)),
        )
        if adj is None:
            logger.warning(
                "[%s] SHORT skipped — cannot satisfy MIN_ORDER_NOTIONAL (%.0f) / MIN_TAKE_PROFIT_PROFIT_USDT (%.0f).",
                symbol,
                float(getattr(settings, "MIN_ORDER_NOTIONAL_USDT", 0) or 0),
                float(getattr(settings, "MIN_TAKE_PROFIT_PROFIT_USDT", 0) or 0),
            )
            return
        quantity, take_profit = adj
        if not self.risk_manager.entry_has_distinct_sl_and_tp("SELL", entry_price, stop_loss, take_profit):
            logger.warning("[%s] SHORT blocked after size adjust — SL/TP bracket invalid.", symbol)
            return
        if not self.risk_manager.validate_risk_reward(entry_price, stop_loss, [take_profit]):
            logger.warning("[%s] SHORT rejected after size adjust — poor R:R.", symbol)
            return

        if self._is_watch_only():
            logger.info("[%s] WATCH_ONLY mode: skipping real SHORT execution.", symbol)
            self._enqueue_notification("alert", f"👀 WATCH_ONLY: {symbol} SHORT signal ignored (Live Feed Only)")
            return

        lev = self._effective_futures_leverage()
        order = self.order_manager.execute_market_order(
            symbol,
            "SELL",
            quantity,
            current_price=entry_price,
            position_side="SHORT",
            futures_leverage=lev,
        )
        if not order:
            self._record_critical_failure(f"short_order_failed_{symbol}")
            return

        fill_price = self._extract_fill_price(order, entry_price)
        trade_id = self.db.log_trade(
            symbol, "SELL", quantity, fill_price, strategy_name,
            ai_confidence=ai_confidence, regime=regime,
        )

        with self._trades_lock:
            self.active_trades[symbol] = {
                "trade_id": trade_id,
                "qty": quantity,
                "entry": fill_price,
                "sl": stop_loss,
                "tp": take_profit,
                "side": "SELL",
                "ai_conf": ai_confidence,
                "regime": regime,
                "strategy": strategy_name,
                "opened_ts": time.time(),
                "original_sl": stop_loss,
            }

        last_row = df.iloc[-1]
        rsi_val = float(last_row.get("rsi", 50))
        ema_fast = float(last_row.get("ema_fast", fill_price))
        ema_slow = float(last_row.get("ema_slow", fill_price))
        ema_trend = "UP" if ema_fast > ema_slow else "DOWN"
        vol_mean = df["volume"].tail(20).mean()
        curr_vol = float(last_row.get("volume", vol_mean))
        vol_profile = "HIGH" if curr_vol > vol_mean * 1.5 else "LOW" if curr_vol < vol_mean * 0.5 else "NORMAL"
        mem_id = self.bot_memory.record_trade_open(
            symbol=symbol, side="SELL", strategy=strategy_name, regime=regime,
            rsi=rsi_val, ema_trend=ema_trend, vol_profile=vol_profile,
            ai_decision="APPROVE", ai_conf=ai_confidence, entry_price=fill_price,
            ai_quality=ai_quality, ai_confidence_adjustment=ai_confidence_adjustment,
            ai_risk_level=ai_risk_level, adx=adx, mfi=mfi, macd=macd, atr=atr,
        )
        with self._trades_lock:
            self._memory_ids[symbol] = mem_id

        logger.info("[%s] SHORT filled @ %.6f | qty=%.6f | SL=%.6f | TP=%.6f | TP R×=%.2f",
                    symbol, fill_price, quantity, stop_loss, take_profit, r_mult)
        self.notifier.alert_trade_opened(
            symbol, "SHORT", fill_price, quantity, stop_loss, take_profit,
            extra_info=f"AI={ai_confidence:.2f} regime={regime}",
        )
        self._enqueue_notification("trade_open",
            f"SHORT {symbol} @ {fill_price:.4f} | qty={quantity} | SL={stop_loss:.4f} | TP={take_profit:.4f}")
        self._apply_symbol_cooldown_after_entry(symbol)
        self._submit_aux(self._push_health)
        if self._is_futures_mode() and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
            if not self._place_bracket_sync(symbol, stop_loss, take_profit, "SHORT", quantity, fill_price):
                logger.error("[%s] Bracket placement failed — closing position to avoid naked exposure", symbol)
                self._execute_sell(symbol, "bracket_failed")
                return

    def _get_available_symbol_qty(self, symbol: str) -> float:
        base = symbol.replace("USDT", "")
        try:
            bal = self.exchange.get_asset_balance(asset=base)
            free = float((bal or {}).get("free", 0) or 0)
            locked = float((bal or {}).get("locked", 0) or 0)
            return max(0.0, free + locked)
        except Exception:
            return 0.0

    def _place_bracket_sync(
        self,
        symbol: str,
        stop_loss: float,
        take_profit: float,
        position_side: str,
        quantity: float,
        entry_price: float,
    ) -> bool:
        """
        Synchronously place exchange SL + TP bracket orders with retries.
        Returns True if both orders placed successfully, False otherwise.
        This replaces the fire-and-forget _schedule_futures_exchange_stop_loss
        to prevent naked positions if the bot crashes before bracket placement.
        """
        max_wait = 3.0
        poll_interval = 0.2
        waited = 0.0
        while waited < max_wait:
            time.sleep(poll_interval)
            waited += poll_interval
            live_qty = self.exchange.get_futures_hedge_position_qty(symbol, position_side)
            if live_qty is not None and live_qty > 1e-12:
                break
        if waited >= max_wait:
            logger.warning("[%s] Position did not appear on exchange within %.1fs — bracket may fail", symbol, max_wait)

        try:
            self.exchange.cancel_open_orders(symbol=symbol)
        except Exception:
            pass
        time.sleep(0.08)

        curr_px = entry_price
        try:
            tk = self.exchange.get_symbol_ticker(symbol=symbol)
            if tk:
                curr_px = float(tk["price"])
        except Exception:
            pass

        leg_qty = float(live_qty) if live_qty is not None and live_qty > 1e-12 else quantity

        sl_order = self.order_manager.place_futures_stop_market_close(
            symbol, position_side=position_side, stop_price=float(stop_loss),
        )
        if not sl_order or sl_order.get("_noop"):
            logger.error("[%s] Exchange STOP_MARKET failed — bracket incomplete", symbol)
            return False

        tp_price = self._resolve_futures_exchange_tp(position_side, entry_price, stop_loss, take_profit)
        if tp_price is None or tp_price <= 0:
            logger.error("[%s] Could not resolve TP price — bracket incomplete", symbol)
            return False

        if leg_qty <= 0:
            leg_qty = quantity
        if leg_qty <= 0:
            logger.error("[%s] No leg quantity for TP — bracket incomplete", symbol)
            return False

        tp_order = self.order_manager.place_futures_take_profit_market_close(
            symbol, position_side=position_side, stop_price=float(tp_price),
            quantity=leg_qty, current_price=curr_px,
        )
        if not tp_order or tp_order.get("_noop"):
            time.sleep(0.35)
            tp_order = self.order_manager.place_futures_take_profit_market_close(
                symbol, position_side=position_side, stop_price=float(tp_price),
                quantity=leg_qty, current_price=curr_px,
            )
        if not tp_order or tp_order.get("_noop"):
            logger.error("[%s] Exchange TAKE_PROFIT_MARKET failed — bracket incomplete", symbol)
            return False

        with self._trades_lock:
            if symbol in self.active_trades:
                sl_oid = sl_order.get("orderId")
                if sl_oid is not None:
                    self.active_trades[symbol]["exchange_sl_order_id"] = sl_oid
                tp_oid = tp_order.get("orderId") or tp_order.get("algoId") or tp_order.get("clientAlgoId")
                if tp_oid is not None:
                    self.active_trades[symbol]["exchange_tp_order_id"] = tp_oid
                if abs(tp_price - take_profit) > max(entry_price * 1e-9, 1e-12):
                    self.active_trades[symbol]["tp"] = float(tp_price)

        logger.info(
            "[%s] Bracket placed: SL=%s @ %.6f | TP=%s @ %.6f (qty=%.4f)",
            symbol,
            sl_order.get("orderId", "pending"), stop_loss,
            tp_order.get("orderId", "pending"), tp_price, leg_qty,
        )
        return True

    def _schedule_futures_exchange_stop_loss(self, symbol: str, stop_price: float) -> None:
        """Brief delay so the USD-M position exists before attaching STOP_MARKET + optional TAKE_PROFIT_MARKET."""

        def _run():
            time.sleep(0.35)
            self._place_or_replace_futures_exchange_stop_loss(symbol, stop_price)

        threading.Thread(target=_run, daemon=True, name=f"XL-SL-{symbol}").start()

    def _resolve_futures_exchange_tp(
        self,
        pos_side: str,
        entry: float,
        sl_price: float,
        tp_raw: float,
    ) -> float | None:
        """
        TP price valid for Binance hedge leg (LONG: TP > entry; SHORT: 0 < TP < entry).
        If stored TP is missing or on the wrong side, synthesize from SL distance × reward ratio.
        """
        entry_f = float(entry)
        if entry_f <= 0:
            return None
        ps = (pos_side or "LONG").upper()
        tp_in = float(tp_raw or 0)
        if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
            tp_pct = max(1e-9, float(getattr(settings, "FIXED_TAKE_PROFIT_PCT", 0.06)))
            if ps == "LONG":
                if tp_in > entry_f:
                    return tp_in
                return entry_f * (1.0 + tp_pct)
            if 0 < tp_in < entry_f:
                return tp_in
            return entry_f * (1.0 - tp_pct)
        r_mult = float(self.risk_manager.take_profit_reward_ratio(0.5, "UNKNOWN"))
        min_rr = float(getattr(settings, "MIN_RR_RATIO", 1.5) or 1.5)
        r_mult = max(r_mult, min_rr)

        if ps == "LONG":
            if tp_in > entry_f:
                return tp_in
            sl_f = float(sl_price or 0)
            if not (sl_f > 0 and sl_f < entry_f):
                sl_f = entry_f * 0.985
            risk = entry_f - sl_f
            if risk <= 0:
                risk = entry_f * 0.008
            return entry_f + risk * r_mult

        if tp_in > 0 and tp_in < entry_f:
            return tp_in
        sl_f = float(sl_price or 0)
        if not (sl_f > entry_f):
            sl_f = entry_f * 1.015
        risk = sl_f - entry_f
        if risk <= 0:
            risk = entry_f * 0.008
        return entry_f - risk * r_mult

    def _place_or_replace_futures_exchange_stop_loss(self, symbol: str, stop_price: float) -> None:
        """Cancel symbol protective orders, then place STOP_MARKET (SL) and TAKE_PROFIT_MARKET (TP)."""
        if not self._running:
            return
        if not self._is_futures_mode() or not getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
            return
        with self._trades_lock:
            if symbol not in self.active_trades:
                return
            t = self.active_trades[symbol]
            pos_side = "LONG" if str(t.get("side", "BUY")).upper() == "BUY" else "SHORT"
            entry = float(t.get("entry", 0) or 0)
            tp_raw = float(t.get("tp", 0) or 0)
            trade_qty = float(t.get("qty") or 0)
        try:
            self.exchange.cancel_open_orders(symbol=symbol)
        except Exception:
            pass
        time.sleep(0.08)
        curr_px = None
        try:
            tk = self.exchange.get_symbol_ticker(symbol=symbol)
            if tk:
                curr_px = float(tk["price"])
        except Exception:
            curr_px = entry if entry > 0 else None

        live_leg = self.exchange.get_futures_hedge_position_qty(symbol, pos_side)
        leg_qty = float(live_leg) if live_leg is not None and live_leg > 1e-12 else trade_qty

        order = self.order_manager.place_futures_stop_market_close(
            symbol,
            position_side=pos_side,
            stop_price=float(stop_price),
        )
        if (not order or order.get("_noop")) and self._running:
            time.sleep(0.35)
            order = self.order_manager.place_futures_stop_market_close(
                symbol,
                position_side=pos_side,
                stop_price=float(stop_price),
            )
        if order and not order.get("_noop"):
            oid = order.get("orderId") or order.get("clientOrderId")
            with self._trades_lock:
                if symbol in self.active_trades:
                    if order.get("orderId") is not None:
                        self.active_trades[symbol]["exchange_sl_order_id"] = order.get("orderId")
            logger.info(
                "[%s] Exchange STOP_MARKET linked to %s leg @ %.8f (id=%s)",
                symbol,
                pos_side,
                stop_price,
                oid or "pending",
            )
        else:
            logger.warning(
                "[%s] Exchange STOP_MARKET not placed — software SL/TP monitor still active.",
                symbol,
            )

        # Always attach exchange TP when SL attach runs (synthesize TP if stored value is invalid).
        tp_use = self._resolve_futures_exchange_tp(pos_side, entry, float(stop_price), tp_raw)
        if tp_use is None or tp_use <= 0:
            logger.error("[%s] Exchange TP: could not resolve TP (entry=%.8f side=%s)", symbol, entry, pos_side)
            return
        if abs(tp_use - tp_raw) > max(entry * 1e-9, 1e-12):
            logger.info(
                "[%s] Exchange TP resolved to %.8f (stored tp=%.8f entry=%.8f %s)",
                symbol,
                tp_use,
                tp_raw,
                entry,
                pos_side,
            )
            with self._trades_lock:
                if symbol in self.active_trades:
                    self.active_trades[symbol]["tp"] = float(tp_use)

        if leg_qty <= 0:
            leg_qty = float(trade_qty)
        if leg_qty <= 0:
            logger.warning("[%s] Exchange TP skipped: no leg quantity", symbol)
            return

        tp_order = self.order_manager.place_futures_take_profit_market_close(
            symbol,
            position_side=pos_side,
            stop_price=float(tp_use),
            quantity=leg_qty,
            current_price=curr_px,
        )
        if (not tp_order or tp_order.get("_noop")) and self._running:
            time.sleep(0.35)
            tp_order = self.order_manager.place_futures_take_profit_market_close(
                symbol,
                position_side=pos_side,
                stop_price=float(tp_use),
                quantity=leg_qty,
                current_price=curr_px,
            )
        if tp_order and not tp_order.get("_noop"):
            oid = (
                tp_order.get("orderId")
                or tp_order.get("algoId")
                or tp_order.get("clientOrderId")
                or tp_order.get("clientAlgoId")
            )
            with self._trades_lock:
                if symbol in self.active_trades:
                    if oid is not None:
                        self.active_trades[symbol]["exchange_tp_order_id"] = oid
            logger.info(
                "[%s] Exchange TAKE_PROFIT_MARKET linked to %s leg @ %.8f (id=%s)",
                symbol,
                pos_side,
                tp_use,
                oid or "pending",
            )
        else:
            logger.warning(
                "[%s] Exchange TAKE_PROFIT_MARKET not placed — software TP monitor still active.",
                symbol,
            )

    def _clear_futures_trade_if_flat_on_exchange(
        self, symbol: str, trade: dict, ref_price: float, reason: str
    ) -> bool:
        """Check the live hedge leg and reconcile stale local state when the exchange leg is flat."""
        if not self._is_futures_mode():
            return False
        manual_trade = bool(trade.get("is_manual"))
        entry_side = str(trade.get("side", "BUY")).upper()
        ps = "SHORT" if entry_side == "SELL" else "LONG"
        cache_ttl = float(getattr(settings, "SL_MONITOR_INTERVAL_SECONDS", 10) or 10)
        cache_ttl = max(15.0, cache_ttl * 1.5)
        now = time.time()
        cached = self._futures_leg_status_cache.get(symbol)
        if cached and (now - cached[0]) < cache_ttl:
            live_q = cached[1]
        else:
            live_q = self.exchange.get_futures_hedge_position_qty(symbol, ps)
            if live_q is None:
                return False
            self._futures_leg_status_cache[symbol] = (now, float(live_q))
        if live_q > 1e-12:
            snapshot_source = reason
            with self._exchange_snapshot_lock:
                existing_snapshot = dict(self.exchange_position_snapshot.get(symbol) or {})
                snapshot_source = str(existing_snapshot.get("source", reason) or reason)
            mark = float(ref_price) if ref_price else float(trade.get("entry", 0) or 0)
            self._record_exchange_position_snapshot(
                symbol,
                side=entry_side,
                qty=abs(float(live_q)),
                entry=float(trade.get("entry", 0) or 0),
                mark=mark,
                source=snapshot_source,
                is_manual=manual_trade,
            )
            if manual_trade:
                return False
            last_log = float(trade.get("_last_exchange_leg_open_log_ts", 0) or 0)
            if now - last_log >= cache_ttl:
                with self._trades_lock:
                    if symbol in self.active_trades:
                        self.active_trades[symbol]["_last_exchange_leg_open_log_ts"] = now
                logger.info(
                    "[%s] Exchange %s leg still open (qty=%.8f); local bot trade remains separate.",
                    symbol,
                    ps,
                    live_q,
                )
            return False
        mark = float(ref_price) if ref_price else float(trade.get("entry", 0) or 0)
        ent = float(trade["entry"])
        qty = float(trade["qty"])
        if entry_side == "SELL":
            pnl = (ent - mark) * qty
            pnl_pct = (1 - (mark / ent)) * 100 if ent else 0.0
        else:
            pnl = (mark - ent) * qty
            pnl_pct = (mark / ent - 1) * 100 if ent else 0.0
        self._finalize_trade_after_exchange_flat(symbol, trade, mark, pnl, pnl_pct, reason)
        return True

    def _finalize_trade_after_exchange_flat(
        self,
        symbol: str,
        trade: dict,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        reason: str,
    ) -> None:
        """Close stale local bookkeeping after the live exchange leg has already gone flat."""
        manual_trade = bool(trade.get("is_manual"))
        trade_id = trade.get("trade_id")
        close_status = "CLOSED_MANUAL_SYNC" if manual_trade else "CLOSED_EXCHANGE_FLAT"
        if trade_id:
            try:
                self.db.update_trade_exit(trade_id, exit_price, pnl, status=close_status)
            except Exception as exc:
                logger.warning("[%s] Failed to update local trade row after exchange-flat sync: %s", symbol, exc)

        with self._trades_lock:
            mem_id = self._memory_ids.pop(symbol, None)
            self.active_trades.pop(symbol, None)

        if not manual_trade:
            if not mem_id:
                try:
                    mem_id = self.bot_memory.get_open_memory_id_for_symbol(symbol)
                except Exception as exc:
                    logger.warning("[%s] Failed to look up open memory leg: %s", symbol, exc)
            if mem_id:
                self.bot_memory.record_trade_close(mem_id, exit_price, pnl, pnl_pct)

            trade_data = dict(trade)
            try:
                self.bot_memory.update_coin_profile(symbol, {
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "strategy": trade_data.get("strategy", "UNKNOWN"),
                    "regime": trade_data.get("regime", "UNKNOWN"),
                    "rsi": trade_data.get("indicators", {}).get("rsi", 50),
                    "vol_profile": trade_data.get("indicators", {}).get("vol_profile", "NORMAL"),
                })
            except Exception as exc:
                logger.error("[%s] Error updating coin profile after exchange-flat sync: %s", symbol, exc)

            try:
                self.risk_manager.record_trade_result(float(pnl))
            except Exception as exc:
                logger.debug("[%s] Risk-manager close sync failed: %s", symbol, exc)

            self._apply_symbol_cooldown_after_close(symbol, pnl, reason)
            self.notifier.alert_trade_closed(symbol, pnl, pnl_pct, reason)
            self._enqueue_notification(
                "trade_close",
                f"SELL {symbol} @ {exit_price:.4f} | PnL=${pnl:.2f} ({pnl_pct:.2f}%) | {reason}",
            )
            logger.info(
                "[%s] Exchange leg flat; local bot trade closed. PnL=%.2f reason=%s",
                symbol,
                pnl,
                reason,
            )
        else:
            logger.info(
                "[%s] Manual trade synced closed after exchange leg went flat. PnL=%.2f reason=%s",
                symbol,
                pnl,
                reason,
            )

        self._purge_exchange_position_snapshot(symbol)
        with self._trades_lock:
            self._futures_leg_status_cache.pop(symbol, None)
        self._submit_aux(self._push_health)

    def _execute_sell(self, symbol: str, reason: str):
        with self._trades_lock:
            trade = self.active_trades.get(symbol)
            if not trade:
                return
            trade = dict(trade)  # snapshot to avoid race with SL monitor
            retry_at = float(trade.get("next_exit_retry_at", 0) or 0)
            if time.time() < retry_at:
                return
        manual_trade = bool(trade.get("is_manual"))
        if manual_trade and reason != "manual_close":
            logger.info("[%s] Manual trade is read-only — bot exit blocked (%s).", symbol, reason)
            return

        if self._is_watch_only():
            logger.info("[%s] WATCH_ONLY mode: skipping real SELL execution.", symbol)
            self._enqueue_notification("alert", f"👀 WATCH_ONLY: {symbol} SELL signal ignored (Live Feed Only)")
            return
        try:
            self.exchange.cancel_open_orders(symbol=symbol)
        except Exception:
            pass

        entry_side = str(trade.get("side", "BUY")).upper()
        if self._is_futures_mode():
            sell_qty = float(trade["qty"])
        else:
            available_qty = self._get_available_symbol_qty(symbol)
            if available_qty <= 0:
                logger.warning("[%s] No on-exchange balance found; dropping stale local position.", symbol)
                if trade.get("trade_id"):
                    self.db.update_trade_exit(trade["trade_id"], trade["entry"], 0.0, status="CLOSED_NO_BALANCE")
                with self._trades_lock:
                    self.active_trades.pop(symbol, None)
                self._submit_aux(self._push_health)
                return
            sell_qty = min(float(trade["qty"]), available_qty * 0.999)
        if sell_qty <= 0:
            with self._trades_lock:
                if symbol in self.active_trades:
                    self.active_trades[symbol]["next_exit_retry_at"] = time.time() + self._exit_retry_seconds
            return

        close_side = "BUY" if entry_side == "SELL" else "SELL"
        position_side_fs = None
        exit_px = None
        try:
            tkx = self.exchange.get_symbol_ticker(symbol=symbol)
            if tkx:
                exit_px = float(tkx["price"])
        except Exception:
            exit_px = None
        if self._is_futures_mode():
            position_side_fs = "SHORT" if entry_side == "SELL" else "LONG"
            # closePosition avoids Binance -2022 from quantity/step mismatches vs the live hedge leg.
            order = self.order_manager.execute_futures_reduce_only(
                symbol,
                close_side,
                sell_qty,
                current_price=exit_px,
                position_side=position_side_fs,
                close_position=True,
            )
        else:
            order = self.order_manager.execute_market_order(symbol, close_side, sell_qty)
        if not order:
            if self._is_futures_mode() and position_side_fs:
                live_q = self.exchange.get_futures_hedge_position_qty(symbol, position_side_fs)
                if live_q is not None and live_q < 1e-12:
                    logger.warning(
                        "[%s] Close failed but exchange %s leg is flat — keeping local record separate",
                        symbol,
                        position_side_fs,
                    )
                    try:
                        tk = self.exchange.get_symbol_ticker(symbol=symbol)
                        mark = float(tk["price"]) if tk else float(trade["entry"])
                    except Exception:
                        mark = float(trade["entry"])
                    if entry_side == "SELL":
                        pnl = (float(trade["entry"]) - mark) * float(trade["qty"])
                        pnl_pct = (1 - (mark / float(trade["entry"]))) * 100 if float(trade["entry"]) else 0.0
                    else:
                        pnl = (mark - float(trade["entry"])) * float(trade["qty"])
                        pnl_pct = (mark / float(trade["entry"]) - 1) * 100 if float(trade["entry"]) else 0.0
                    self._record_exchange_position_snapshot(
                        symbol,
                        side=entry_side,
                        qty=0.0,
                        entry=float(trade.get("entry", 0) or 0),
                        mark=mark,
                        source="close_failed_exchange_flat",
                    )
                    logger.info(
                        "[%s] Exchange leg is flat; local trade record remains untouched. PnL=%.2f reason=%s",
                        symbol,
                        pnl,
                        reason,
                    )
                    return
                
                fail_count = int(trade.get("close_fail_count", 0) or 0) + 1
                if fail_count >= 5:
                    logger.error("[%s] Close failed %d times — clearing as stale position", symbol, fail_count)
                    with self._trades_lock:
                        self.active_trades.pop(symbol, None)
                    self._submit_aux(self._push_health)
                    return
                with self._trades_lock:
                    self.active_trades[symbol]["close_fail_count"] = fail_count
                    
            self._record_critical_failure(f"sell_order_failed_{symbol}")
            # Check if it was rejected due to size (notional value)
            try:
                info = self.exchange.get_symbol_info(symbol)
                min_notional = 5.0
                if info:
                    nf = next((f for f in info['filters'] if f['filterType'] in ('NOTIONAL', 'MIN_NOTIONAL')), None)
                    if nf: min_notional = float(nf.get('minNotional', 5.0))
                
                ticker = self.exchange.get_symbol_ticker(symbol=symbol)
                if not ticker:
                    self._record_critical_failure(f"sell_ticker_failed_{symbol}")
                    return
                curr_px = float(ticker['price'])
                if (sell_qty * curr_px) < min_notional:
                    logger.warning("[%s] Position value $%.2f < $%.2f min notional. Clearing DUST locally.", 
                                   symbol, sell_qty * curr_px, min_notional)
                    if trade.get("trade_id"):
                        ent = float(trade["entry"])
                        if entry_side == "SELL":
                            pnl = (ent - curr_px) * sell_qty
                            pnl_pct = (1 - (curr_px / ent)) * 100 if ent else 0.0
                        else:
                            pnl = (curr_px - ent) * sell_qty
                            pnl_pct = (curr_px / ent - 1) * 100 if ent else 0.0
                        self.db.update_trade_exit(trade["trade_id"], curr_px, pnl, status="CLOSED_DUST")
                        # Close in episodic memory too
                        with self._trades_lock:
                            mem_id = self._memory_ids.pop(symbol, None)
                        if mem_id:
                            self.bot_memory.record_trade_close(mem_id, curr_px, pnl, pnl_pct)
                            self.bot_memory.update_coin_profile(symbol, {
                                "pnl": pnl, "pnl_pct": pnl_pct, "strategy": trade.get("strategy", "UNKNOWN"),
                                "regime": trade.get("regime", "UNKNOWN"), "rsi": trade.get("indicators", {}).get("rsi", 50),
                                "vol_profile": trade.get("indicators", {}).get("vol_profile", "NORMAL"),
                            })

                    with self._trades_lock:
                        self.active_trades.pop(symbol, None)
                    self._apply_symbol_cooldown_after_close(symbol, pnl, reason)
                    self._submit_aux(self._push_health)
                    return
            except Exception as e:
                logger.error("[%s] Error checking dust status: %s", symbol, e)

            with self._trades_lock:
                if symbol in self.active_trades:
                    self.active_trades[symbol]["next_exit_retry_at"] = time.time() + self._exit_retry_seconds
            return

        exit_price = self._extract_fill_price(order, trade["entry"])
        filled_qty = float(order.get("executedQty", sell_qty) or sell_qty)
        if entry_side == "SELL":
            pnl = (trade["entry"] - exit_price) * filled_qty
            pnl_pct = (1 - (exit_price / trade["entry"])) * 100
        else:
            pnl = (exit_price - trade["entry"]) * filled_qty
            pnl_pct = (exit_price / trade["entry"] - 1) * 100

        if trade.get("trade_id"):
            self.db.update_trade_exit(trade["trade_id"], exit_price, pnl)
            self.db.update_strategy_stats(
                strategy=str(trade.get("strategy", "UNKNOWN")),
                won=pnl > 0,
                pnl=float(pnl),
            )
            # Circuit breaker hook: record result for consecutive loss check
            self.risk_manager.record_trade_result(float(pnl))

        with self._trades_lock:
            if self._is_futures_mode():
                self.active_trades.pop(symbol, None)
            else:
                remaining = max(0.0, available_qty - filled_qty)
                if remaining > 0:
                    # Partial exit: keep trade open with reduced quantity.
                    self.active_trades[symbol]["qty"] = remaining
                    self.active_trades[symbol]["next_exit_retry_at"] = time.time() + self._exit_retry_seconds
                else:
                    self.active_trades.pop(symbol, None)

        with self._trades_lock:
            fully_closed = symbol not in self.active_trades
        if fully_closed and not manual_trade:
            self._apply_symbol_cooldown_after_close(symbol, pnl, reason)

        # ── Close episodic memory episode ─────────────────────────────────
        with self._trades_lock:
            mem_id = self._memory_ids.pop(symbol, None)
            trade_data = dict(trade) if trade else {}
        
        if not mem_id:
            try:
                mem_id = self.bot_memory.get_open_memory_id_for_symbol(symbol)
            except Exception as e:
                logger.warning("[%s] Failed to look up open memory leg: %s", symbol, e)
                
        if mem_id:
            self.bot_memory.record_trade_close(mem_id, exit_price, pnl, pnl_pct)
        
        # Unconditionally update or create the coin profile upon trade exit closure
        try:
            self.bot_memory.update_coin_profile(symbol, {
                "pnl": pnl, "pnl_pct": pnl_pct, "strategy": trade_data.get("strategy", "UNKNOWN"),
                "regime": trade_data.get("regime", "UNKNOWN"), "rsi": trade_data.get("indicators", {}).get("rsi", 50),
                "vol_profile": trade_data.get("indicators", {}).get("vol_profile", "NORMAL"),
            })
        except Exception as e:
            logger.error("[%s] Error updating coin profile on close: %s", symbol, e)

        logger.info("[%s] SELL filled @ %.6f | PnL=%.2f (%.2f%%) | reason=%s",
                    symbol, exit_price, pnl, pnl_pct, reason)
        self.notifier.alert_trade_closed(symbol, pnl, pnl_pct, reason)
        self._enqueue_notification("trade_close",
            f"SELL {symbol} @ {exit_price:.4f} | PnL=${pnl:.2f} ({pnl_pct:.2f}%) | {reason}")
        self._submit_aux(self._push_health)  # sync count immediately

    # ── Real-time SL/TP monitor ─────────────────────────────────────────────
    def _sl_monitor_loop(self):
        """
        Poll live prices every 5 seconds.
        - Hard stop-loss:   exit immediately if price <= sl
        - Trailing stop:    disabled; the bot keeps the original fixed stop only
        - Partial TP:       handled by fixed TP / exchange stop logic
        """
        enable_trailing = bool(getattr(settings, "ENABLE_TRAILING_STOP", False))
        logger.info(
            "SL/TP monitor started (%s).",
            "trailing stop enabled" if enable_trailing else "fixed stop only",
        )
        while self._running:
            try:
                # 1. Bulk fetch all prices to avoid serial API lag
                all_prices = self.exchange.get_all_prices()
                
                with self._trades_lock:
                    positions = list(self.active_trades.items())

                for symbol, trade in positions:
                    try:
                        price = all_prices.get(symbol)
                        if price is None:
                            continue # Skip if price not available in this cycle
                        if trade.get("is_manual"):
                            if self._is_futures_mode() and self._clear_futures_trade_if_flat_on_exchange(
                                symbol, trade, float(price), "exchange_stop_or_flat"
                            ):
                                continue
                            continue
                        
                        entry  = trade["entry"]
                        side = str(trade.get("side", "BUY")).upper()

                        opened = float(trade.get("opened_ts", 0) or 0)
                        if self._is_futures_mode() and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
                            if opened <= 0 or (time.time() - opened) > 2.5:
                                if self._clear_futures_trade_if_flat_on_exchange(
                                    symbol, trade, float(price), "exchange_stop_or_flat"
                                ):
                                    continue

                        # ── Detect real-time market regime ───────────────
                        try:
                            _ohlcv_store = getattr(self.data_feed, 'ohlcv_data', None)
                            df = _ohlcv_store.get(symbol) if _ohlcv_store else None
                            if df is not None and len(df) >= 30:
                                from trading_bot.utils.feature_engineering import detect_regime
                                regime = detect_regime(df)
                            else:
                                regime = "NORMAL"
                        except Exception:
                            regime = "NORMAL"

                        # ── Trailing stop disabled ───────────────────────
                        if enable_trailing:
                            # Kept only for optional future re-enable.
                            current_trail_start = getattr(settings, "TRAIL_START_PCT", 0.02)
                            current_trail_lock = getattr(settings, "TRAIL_LOCK_PCT", 0.015)
                            current_trail_retrace = getattr(settings, "TRAIL_RETRACE_PCT", 0.01)
                            current_breakeven_floor = getattr(settings, "TRAIL_BREAKEVEN_PCT", 0.01)
                            
                            if regime == "RANGING":
                                current_trail_start = max(current_trail_start, 0.03)
                                current_trail_lock = max(current_trail_lock, 0.02)
                                current_trail_retrace = max(current_trail_retrace, 0.015)
                                current_breakeven_floor = max(current_breakeven_floor, 0.015)

                                now = time.time()
                                if opened > 0 and (now - opened) >= 3600.0:
                                    gain_pct = (price - entry) / entry if side == "BUY" else (entry - price) / entry
                                    if gain_pct < 0.003:
                                        logger.warning("[%s] Ranging Time Stop triggered: position flat/unprofitable (gain=%.2f%%) after 60 mins in RANGING market. Closing trade.",
                                                       symbol, gain_pct * 100)
                                        self._execute_sell(symbol, "time_stop")
                                        continue

                            gain_pct = (price - entry) / entry if side == "BUY" else (entry - price) / entry
                            if gain_pct >= current_breakeven_floor:
                                breakeven_sl = entry * (1.0005 if side == "BUY" else 0.9995)
                                should_update_be = breakeven_sl > trade["sl"] if side == "BUY" else breakeven_sl < trade["sl"]
                                if should_update_be:
                                    with self._trades_lock:
                                        if symbol in self.active_trades:
                                            self.active_trades[symbol]["sl"] = breakeven_sl
                                    logger.info("[%s] Breakeven floor raised SL to %.4f (gain=%.2f%%)",
                                                symbol, breakeven_sl, gain_pct * 100)
                                    if (
                                        self._is_futures_mode()
                                        and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True)
                                    ):
                                        self._place_or_replace_futures_exchange_stop_loss(symbol, breakeven_sl)

                            if gain_pct >= current_trail_start:
                                trail_extreme_key = "_trail_extreme"
                                if side == "BUY":
                                    prev_extreme = float(trade.get(trail_extreme_key, entry) or entry)
                                    current_extreme = max(prev_extreme, float(price))
                                    self.active_trades[symbol][trail_extreme_key] = current_extreme
                                    retrace_pct = (current_extreme - float(price)) / current_extreme if current_extreme > 0 else 0.0
                                    trail_sl = current_extreme * (1 - current_trail_lock)
                                    should_update = retrace_pct >= current_trail_retrace and trail_sl > trade["sl"]
                                else:
                                    prev_extreme = float(trade.get(trail_extreme_key, entry) or entry)
                                    current_extreme = min(prev_extreme, float(price))
                                    self.active_trades[symbol][trail_extreme_key] = current_extreme
                                    retrace_pct = (float(price) - current_extreme) / current_extreme if current_extreme > 0 else 0.0
                                    trail_sl = current_extreme * (1 + current_trail_lock)
                                    should_update = retrace_pct >= current_trail_retrace and trail_sl < trade["sl"]

                                if should_update:
                                    with self._trades_lock:
                                        if symbol in self.active_trades:
                                            self.active_trades[symbol]["sl"] = trail_sl
                                    logger.info("[%s] Trailing SL ratcheted to %.4f (price=%.4f, retrace=%.2f%%)",
                                                symbol, trail_sl, price, retrace_pct * 100)
                                    if (
                                        self._is_futures_mode()
                                        and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True)
                                    ):
                                        self._place_or_replace_futures_exchange_stop_loss(symbol, trail_sl)

                        # ── Hard stop-loss ────────────────────────────────
                        sl_hit = price <= trade["sl"] if side == "BUY" else price >= trade["sl"]
                        if sl_hit:
                            if self._is_futures_mode() and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
                                entry_side_check = str(trade.get("side", "BUY")).upper()
                                ps_check = "SHORT" if entry_side_check == "SELL" else "LONG"
                                live_q = self.exchange.get_futures_hedge_position_qty(symbol, ps_check)
                                if live_q is not None and live_q < 1e-12:
                                    logger.info(
                                        "[%s] SL hit @ %.4f but exchange leg already flat (qty=%.8f) — syncing local state",
                                        symbol, price, live_q,
                                    )
                                    self._clear_futures_trade_if_flat_on_exchange(
                                        symbol, trade, float(price), "exchange_sl_already_filled"
                                    )
                                    continue
                            if self._is_watch_only():
                                with self._trades_lock:
                                    tcur = self.active_trades.get(symbol) or {}
                                    last_wo = float(tcur.get("_watch_only_sl_log_ts", 0) or 0)
                                if time.time() - last_wo < 45.0:
                                    continue
                                with self._trades_lock:
                                    if symbol in self.active_trades:
                                        self.active_trades[symbol]["_watch_only_sl_log_ts"] = time.time()
                            logger.warning("[%s] Stop-loss triggered @ %.4f (SL=%.4f)",
                                           symbol, price, trade["sl"])
                            self._execute_sell(symbol, "stop_loss")

                        # ── Take-profit ───────────────────────────────────
                        tp_hit = price >= trade["tp"] if side == "BUY" else price <= trade["tp"]
                        if (not sl_hit) and tp_hit:
                            if self._is_futures_mode() and getattr(settings, "FUTURES_EXCHANGE_STOP_LOSS", True):
                                entry_side_check = str(trade.get("side", "BUY")).upper()
                                ps_check = "SHORT" if entry_side_check == "SELL" else "LONG"
                                live_q = self.exchange.get_futures_hedge_position_qty(symbol, ps_check)
                                if live_q is not None and live_q < 1e-12:
                                    logger.info(
                                        "[%s] TP hit @ %.4f but exchange leg already flat (qty=%.8f) — syncing local state",
                                        symbol, price, live_q,
                                    )
                                    self._clear_futures_trade_if_flat_on_exchange(
                                        symbol, trade, float(price), "exchange_tp_already_filled"
                                    )
                                    continue
                            logger.info("[%s] Take-profit triggered @ %.4f (TP=%.4f)",
                                        symbol, price, trade["tp"])
                            self._execute_sell(symbol, "take_profit")

                    except Exception:
                        logger.exception("SL monitor error on %s", symbol)

                # ── Push live positions to dashboard ──────────────────────
                try:
                    with self._trades_lock:
                        snapshot = {}
                        for sym, t in self.active_trades.items():
                            live_px = all_prices.get(sym, t["entry"])
                            side = str(t.get("side", "BUY")).upper()
                            entry_px = float(t.get("entry", live_px) or live_px or 0)
                            qty = float(t.get("qty", 0) or 0)
                            if side == "SELL":
                                unreal_pnl = (entry_px - live_px) * qty
                                unreal_pct = (1 - (live_px / entry_px)) * 100 if entry_px > 0 else 0.0
                            else:
                                unreal_pnl = (live_px - entry_px) * qty
                                unreal_pct = (live_px / entry_px - 1) * 100 if entry_px > 0 else 0.0
                            sl_val = t.get("sl")
                            tp_val = t.get("tp")
                            snapshot[sym] = {
                                "symbol":         sym,
                                "side":           side,
                                "entry":          round(entry_px, 6),
                                "qty":            round(qty, 6),
                                "current_price":  round(live_px, 6),
                                "sl":             round(float(sl_val), 6) if sl_val is not None else None,
                                "tp":             round(float(tp_val), 6) if tp_val is not None else None,
                                "unrealized_pnl": round(unreal_pnl, 4),
                                "unrealized_pct": round(unreal_pct, 3),
                                "ai_conf":        t.get("ai_conf", 0),
                                "regime":         t.get("regime", ""),
                                "indicators":     t.get("indicators", {}),
                                "trailing":       bool(
                                    sl_val is not None
                                    and t.get("original_sl") is not None
                                    and float(sl_val) > float(t.get("original_sl") or 0)
                                ),
                                "is_manual":      bool(t.get("is_manual")),
                                "is_bot_trade":   not bool(t.get("is_manual")),
                            }
                    self._enqueue_positions_push(snapshot)
                except Exception:
                    pass  # never let dashboard push crash the monitor

            except Exception:
                logger.exception("SL monitor loop error")

            time.sleep(getattr(settings, "SL_MONITOR_INTERVAL_SECONDS", 10))

        logger.info("SL/TP monitor stopped.")




    # ── Fill price extraction ───────────────────────────────────────────────
    @staticmethod
    def _extract_fill_price(order: dict, fallback: float) -> float:
        try:
            fills = order.get("fills") or []
            if fills:
                prices = [float(f["price"]) for f in fills if f.get("price")]
                qtys   = [float(f.get("qty", 0)) for f in fills if f.get("price")]
                if prices and qtys and sum(qtys) > 0:
                    return sum(p * q for p, q in zip(prices, qtys)) / sum(qtys)
                if prices:
                    return prices[-1]
            exec_qty   = float(order.get("executedQty", 0) or 0)
            quote_qty  = float(order.get("cummulativeQuoteQty", 0) or 0)
            if exec_qty > 0 and quote_qty > 0:
                return quote_qty / exec_qty
        except Exception:
            pass
        return float(fallback)

    # ── Startup ─────────────────────────────────────────────────────────────
    def start(self):
        logger.info("=== Trading Bot starting ===")

        # Initial pair discovery
        self._discover_and_subscribe()

        # Recover any positions that were open before restart
        logger.info("Scanning exchange for pre-existing positions...")
        self._recover_positions()
        self._subscribe_streams_for_held_symbols_only()

        # Push initial health immediately so dashboard shows data right away
        self._submit_aux(self._push_health)

        # Perform an initial scan so the dashboard populates immediately
        self._perform_initial_scan()

        # Start real-time SL/TP monitor
        self._sl_thread.start()

        # Launch background pair re-discovery thread
        self._rediscover_thread = threading.Thread(
            target=self._rediscover_loop, daemon=True, name="PairRediscover"
        )
        self._rediscover_thread.start()

        # Start Heartbeat in async loop
        asyncio.run_coroutine_threadsafe(self._heartbeat_loop(), _loop)

        # Start position reconciliation (desync breaker)
        asyncio.run_coroutine_threadsafe(self._reconciliation_loop(), _loop)

        # Main thread keep-alive + heartbeat
        while self._running:
            now = time.time()
            if now - self._last_hb >= getattr(settings, "HEARTBEAT_INTERVAL_SEC", 30):   # push health on heartbeat cadence
                bot_trades = self._bot_active_trades_snapshot()
                n_open = len(bot_trades)
                equity = self.portfolio.get_total_equity(self.active_trades)
                logger.info(
                    "Heartbeat | pairs=%d | open_trades=%d | equity=%.2f",
                    len(self.active_pairs),
                    n_open,
                    equity,
                )
                self._last_hb = now
                self._submit_aux(self._push_health)

            if now - self._last_memory_push >= 300: # push memory report every 5m
                self._last_memory_push = now
                self._submit_aux(self._push_memory_report)
            
            if now - self._last_db_cleanup >= 86400: # cleanup every 24h
                self._last_db_cleanup = now
                self._submit_aux(self.db.cleanup_old_data)
                self._submit_aux(self.bot_memory.cleanup_old_data)
                self._submit_aux(self.bot_memory.cap_ai_memory)
                self.self_learner.trigger_async()
            
            # Poll for dashboard commands (Manual close, Mode change)
            self._poll_dashboard_commands()
            
            time.sleep(1)

    def _poll_dashboard_commands(self):
        """Fetch and execute commands from the dashboard (Manual Close, Mode Toggle)."""
        try:
            resp = httpx.get(f"{self.DASHBOARD_URL}/api/commands/pop", timeout=3.0)
            if resp.status_code != 200:
                return
            commands = resp.json().get("commands", [])
            for cmd in commands:
                ctype = cmd.get("type")
                if ctype == "MANUAL_CLOSE":
                    sym = cmd.get("symbol")
                    if sym:
                        logger.info("[%s] 🛑 Dashboard manual close received.", sym)
                        self._execute_sell(sym, reason="manual_close")
                elif ctype == "MODE_CHANGE":
                    new_mode = cmd.get("value")
                    logger.info("⚙️ Dashboard mode change received: %s", new_mode)
                    settings.TRADING_MODE = new_mode
                    self.exchange.reconnect()
                elif ctype == "MARKET_CHANGE":
                    new_market = cmd.get("value")
                    logger.info("⚙️ Dashboard market change received: %s", new_market)
                    settings.MARKET_TYPE = new_market
                    # No reconnect needed for market type usually, but good to have
        except Exception as e:
            # Silent fail for dashboard being down
            pass

    def _subscribe_streams_for_held_symbols_only(self):
        """
        Subscribe klines for symbols we hold but that are not yet streamed.
        Recovery can restore coins outside the top-volume discovery list; without this,
        the dashboard heatmap and SignalProcessor never run for those symbols.
        """
        with self._trades_lock:
            held = list(self.active_trades.keys())
        if not held:
            return
        missing = [s for s in held if s not in self.data_feed._subscribed_symbols]
        if not missing:
            return
        self.active_pairs = list(dict.fromkeys(list(self.active_pairs) + missing))
        logger.info(
            "Starting streams for %d held-only symbol(s): %s",
            len(missing),
            ", ".join(missing[:15]) + ("..." if len(missing) > 15 else ""),
        )
        self.data_feed.start(
            symbols=missing,
            interval=settings.TIMEFRAME,
            callback=self.on_candle,
        )

    def _discover_and_subscribe(self):
        """Fetch top pairs and subscribe to any that are new."""
        if _pair_discovery_from_exchange():
            logger.info("Discovering USDT pairs from exchange...")
            new_pairs = self.exchange.get_active_usdt_pairs(
                min_volume_usdt=settings.MIN_PAIR_VOLUME_USDT,
                max_pairs=min(settings.MAX_PAIRS, 50),
            )
        else:
            new_pairs = list(settings.trading_pairs_list)

        hard_cap = 50
        if len(new_pairs) > hard_cap:
            logger.warning("Pair discovery returned %d pairs — hard-capping to %d", len(new_pairs), hard_cap)
            new_pairs = new_pairs[:hard_cap]

        with self._trades_lock:
            held_syms = list(self.active_trades.keys())
        pinned = [s for s in held_syms if s not in new_pairs]
        if pinned:
            new_pairs = list(dict.fromkeys(list(new_pairs) + pinned))
            logger.info(
                "Pinned %d open-position symbol(s) into watchlist (not in top volume list): %s",
                len(pinned),
                ", ".join(pinned[:12]) + ("..." if len(pinned) > 12 else ""),
            )

        current = set(self.active_pairs)

        if not current:
            # First run — subscribe to everything at once
            self.active_pairs = new_pairs
            logger.info("Trading %d pairs: %s%s",
                        len(self.active_pairs),
                        ", ".join(self.active_pairs[:10]),
                        "..." if len(self.active_pairs) > 10 else "")
            self.data_feed.start(
                symbols=self.active_pairs,
                interval=settings.TIMEFRAME,
                callback=self.on_candle,
            )
            self._enqueue_notification("alert",
                f"Bot started — monitoring {len(self.active_pairs)} pairs")
            return

        # Subsequent runs — diff and only subscribe new pairs
        added   = [s for s in new_pairs if s not in current]
        removed = [s for s in current   if s not in set(new_pairs)]

        if added:
            logger.info("New pairs found: +%d → %s", len(added), ", ".join(added))
            self.data_feed.start(
                symbols=added,
                interval=settings.TIMEFRAME,
                callback=self.on_candle,
            )
        if removed:
            logger.info("Pairs dropped: -%d → %s", len(removed), ", ".join(removed))
            with self._trades_lock:
                for sym in removed:
                    if sym in self.active_trades:
                        threading.Thread(
                            target=self._execute_sell,
                            args=(sym, "pair_delisted"),
                            daemon=True,
                        ).start()

        self.active_pairs = new_pairs

        if added:
            for sym in added:
                self._enqueue_notification("alert",
                    f"➕ New pair joined: {sym}")
        if removed:
            for sym in removed:
                self._enqueue_notification("alert",
                    f"❎ Pair dropped: {sym}")
        if added or removed:
            self._enqueue_notification("alert",
                f"🔄 Pairs refreshed: {len(self.active_pairs)} active "
                f"(+{len(added)} new, -{len(removed)} dropped)")


    def _rediscover_loop(self):
        """Re-discover pairs on configured cadence to catch new trending coins."""
        interval = max(60, int(settings.PAIR_REDISCOVER_HOURS * 3600))
        logger.info("Pair re-discovery running every %.2f hours.", settings.PAIR_REDISCOVER_HOURS)
        while self._running:
            time.sleep(interval)
            if not self._running:
                break
            logger.info("Scanning exchange for new/dropped pairs...")
            try:
                self._discover_and_subscribe()
            except Exception:
                logger.exception("Pair re-discovery error")


    # ── Shutdown ────────────────────────────────────────────────────────────
    def stop(self):
        with self._shutdown_lock:
            if not self._running:
                return
            logger.info("=== Stopping Trading Bot ===")

            # Generate final performance report
            try:
                path = self.report_gen.generate_session_report()
                if path:
                    logger.info(f"Session performance report generated: {path}")
            except Exception as e:
                logger.error(f"Failed to generate report: {e}")

            self._running = False
            try:
                self.exchange.stop_streams()
            except Exception:
                logger.exception("Error stopping streams")

            # Stop signal processing pool gracefully.
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                logger.exception("Error shutting down signal executor")
            try:
                self._aux_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                logger.exception("Error shutting down aux executor")

            # Flush and stop notification worker cleanly.
            try:
                self._notify_queue.put_nowait({"__shutdown__": True})
            except queue.Full:
                pass
            try:
                self._notify_worker.join(timeout=3)
            except Exception:
                logger.exception("Error joining notify worker")

            _loop.call_soon_threadsafe(_loop.stop)
            logger.info("Bot stopped cleanly.")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    _log_startup_safety_summary()
    _validate_live_safety_settings()
    if not check_connectivity():
        raise RuntimeError("Pre-flight connectivity checks failed. Aborting startup.")
    bot = TradingBot()
    # Use threading to avoid 'reentrant call' logging errors during signal handling
    signal.signal(signal.SIGINT,  lambda s, f: threading.Thread(target=bot.stop, daemon=True).start())
    signal.signal(signal.SIGTERM, lambda s, f: threading.Thread(target=bot.stop, daemon=True).start())
    bot.start()
