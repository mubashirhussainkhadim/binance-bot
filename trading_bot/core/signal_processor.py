import threading
import time
from typing import Any
import ta

from trading_bot.config import settings
from trading_bot.utils.feature_engineering import add_technical_indicators, add_advanced_features, detect_regime
from trading_bot.utils.logger import setup_logger
from trading_bot.strategies.enhancements import (
    run_enhanced_gates,
    apply_volatility_filter,
)

logger = setup_logger("SignalProcessor")


def _hold_explore_throttle_ok(bot: Any, symbol: str) -> bool:
    """Per-symbol spacing for optional AI scans while the strategy is HOLD (no position)."""
    min_s = max(60, int(settings.NIM_EXPLORE_ON_HOLD_MIN_SECONDS))
    now = time.time()
    if not hasattr(bot, "_hold_nim_last_ts"):
        bot._hold_nim_last_ts = {}
    last = float(bot._hold_nim_last_ts.get(symbol, 0) or 0)
    if now - last < min_s:
        return False
    return True


def _hold_explore_touch(bot: Any, symbol: str) -> None:
    if not hasattr(bot, "_hold_nim_last_ts"):
        bot._hold_nim_last_ts = {}
    bot._hold_nim_last_ts[symbol] = time.time()


def _hold_explore_global_ok(bot: Any) -> bool:
    """Cap how many HOLD-explore AI runs start in a rolling window (many pairs × HOLD otherwise stampede the API)."""
    max_n = int(settings.NIM_EXPLORE_BURST_MAX)
    win = float(settings.NIM_EXPLORE_BURST_WINDOW_SECONDS)
    now = time.time()
    if not hasattr(bot, "_hold_explore_burst_ts"):
        bot._hold_explore_burst_ts = []
    arr = bot._hold_explore_burst_ts
    arr[:] = [t for t in arr if now - t <= win]
    if len(arr) >= max_n:
        return False
    arr.append(now)
    return True


def _timeframe_bucket_seconds() -> int:
    """Binance-style interval length in seconds for MTF cache alignment."""
    tf = (settings.TIMEFRAME or "15m").strip().lower()
    try:
        if tf.endswith("m"):
            return max(60, int(tf[:-1]) * 60)
        if tf.endswith("h"):
            return max(60, int(tf[:-1]) * 3600)
        if tf.endswith("d"):
            return max(60, int(tf[:-1]) * 86400)
    except ValueError:
        pass
    return 900


def _unrealized_pnl_pct(trade: dict, mark: float) -> float:
    """Unrealized return as percent (e.g. 1.5 for +1.5%)."""
    entry = float(trade.get("entry", 0) or 0)
    if entry <= 0:
        return 0.0
    side = str(trade.get("side", "BUY")).upper()
    if side == "BUY":
        return (mark - entry) / entry * 100.0
    return (entry - mark) / entry * 100.0


def _open_position_ai_review(
    bot: Any,
    symbol: str,
    df,
    regime: str,
    strategy_name: str,
    last_row,
    rsi_val: float,
    ema_trend: str,
    volume_profile: str,
    macd_val: float,
    confluence_score: int,
    strategy_conf: float,
) -> None:
    """
    When strategy says HOLD but we already have a position, still run AI (throttled by
    ACTIVE_TRADE_AI_INTERVAL_SECONDS) for CLOSE | HOLD | WAIT position management.
    """
    with bot._trades_lock:
        trade = bot.active_trades.get(symbol)
    if not trade:
        return
    if trade.get("is_manual"):
        return

    mark = float(last_row.get("close", df["close"].iloc[-1]))
    upl_pct = _unrealized_pnl_pct(trade, mark)

    if not bool(getattr(settings, "NIM_GATE_POSITION_REVIEW", True)):
        with bot._status_lock:
            if symbol in bot._pair_statuses:
                msg = (
                    "Rules-only: AI_GATE_POSITION_REVIEW=false — "
                    "exits use SL/TP and strategy signals (no AI CLOSE on HOLD bars)."
                )
                bot._pair_statuses[symbol]["reasoning"] = "[Code] " + msg
                bot._pair_statuses[symbol]["ai_decision"] = "HOLD"
                bot._pair_statuses[symbol]["ai_confidence_pct"] = None
                bot._pair_statuses[symbol]["agent_chat"] = []
                bot._pair_statuses[symbol]["indicators"] = {
                    "rsi": rsi_val,
                    "adx": round(last_row.get("adx", 0), 2),
                    "mfi": round(last_row.get("volume_mfi", 50), 2),
                    "score": float(strategy_conf),
                    "unrealized_pct": round(upl_pct, 3),
                }
        bot._submit_aux(bot._push_pair_statuses)
        return

    logger.info("[%s] AI position review | Unrealized: %.2f%% | Regime: %s | Strat: %s", 
                symbol, upl_pct, regime, strategy_name)

    ai_data = {
        "bot": bot,
        "symbol": symbol,
        "signal": "HOLD",
        "position_review": True,
        "position_side": str(trade.get("side", "BUY")).upper(),
        "entry_price": float(trade.get("entry", 0) or 0),
        "unrealized_pnl_pct": round(upl_pct, 3),
        "regime": regime,
        "strategy": strategy_name,
        "rsi": rsi_val,
        "macd": round(macd_val, 4),
        "adx": round(last_row.get("adx", 0), 2),
        "atr": round(last_row.get("atr", 0), 4),
        "bb_width": round(last_row.get("bb_width", 0), 4),
        "volume_mfi": round(last_row.get("volume_mfi", 50), 2),
        "ema_trend": ema_trend,
        "volume_profile": volume_profile,
        "timeframe": settings.TIMEFRAME,
        "confidence": int(strategy_conf * 100),
        "confluence_score": confluence_score,
    }

    ai_eval, ai_ran_cloud = bot._run_ai_eval_for_signal(symbol, ai_data, True, force_cloud=False)
    if not isinstance(ai_eval, dict):
        ai_eval = {"decision": "WAIT", "reason": "AI Error", "confidence": 0}
    elif ai_eval.get("reason", "").startswith("AI response stale"):
        logger.info("[%s] AI position review rejected — stale response", symbol)
        return

    decision = str(ai_eval.get("decision", "WAIT")).upper().strip()
    if decision not in {"CLOSE", "HOLD", "WAIT"}:
        decision = "WAIT"
    ai_reason = ai_eval.get("reason", "AI position review failed.")
    risk_level = ai_eval.get("risk_level", "HIGH")
    ai_confidence = ai_eval.get("confidence", 0) / 100.0

    with bot._status_lock:
        if symbol in bot._pair_statuses:
            tag = "[Open position AI] " if ai_ran_cloud else "[Open position AI — cached] "
            bot._pair_statuses[symbol]["reasoning"] = f"{tag}{ai_reason}"
            bot._pair_statuses[symbol]["ai_decision"] = decision
            bot._pair_statuses[symbol]["ai_confidence_pct"] = int(
                round(float(ai_eval.get("confidence", 0) or 0))
            )
            bot._pair_statuses[symbol]["agent_chat"] = ai_eval.get("agent_chat") or []
            bot._pair_statuses[symbol]["indicators"] = {
                "rsi": rsi_val,
                "adx": round(last_row.get("adx", 0), 2),
                "mfi": round(last_row.get("volume_mfi", 50), 2),
                "score": ai_confidence,
                "unrealized_pct": round(upl_pct, 3),
            }
    with bot._trades_lock:
        if symbol in bot.active_trades:
            bot.active_trades[symbol]["ai_conf"] = ai_confidence
            bot.active_trades[symbol]["regime"] = regime

    bot._submit_aux(bot._push_pair_statuses)
    if ai_ran_cloud:
        threading.Thread(
            target=bot.bot_memory.record_ai_decision,
            kwargs=dict(
                symbol=symbol, signal="HOLD", strategy=strategy_name,
                regime=regime, rsi=rsi_val, ema_trend=ema_trend,
                vol_profile=volume_profile, decision=decision,
                confidence=ai_confidence, reason=ai_reason,
                context=ai_eval.get("rag_context", ""),
                quality=ai_eval.get("quality", "MEDIUM"),
                confidence_adjustment=ai_eval.get("confidence_adjustment", 0),
            ),
            daemon=True,
            name="MemWritePos",
        ).start()

    if decision == "CLOSE":
        bot.db.log_signal(symbol, strategy_name, "HOLD", strategy_conf, {
            "ai_decision": "CLOSE",
            "ai_reason": ai_reason,
            "regime": regime,
            "risk_level": risk_level,
        })
        bot._enqueue_notification("alert", f"🛑 AI CLOSE {symbol}: {ai_reason}")
        bot._execute_sell(symbol, "ai_close")
        return

    if ai_ran_cloud:
        bot._enqueue_notification(
            "alert",
            f"{'📌' if decision == 'HOLD' else '⏳'} {symbol} position AI {decision}: {ai_reason}",
        )


def _get_mtf_alignment(bot: Any, symbol: str, signal: str) -> bool:
    """
    Check 1m and 5m timeframes for alignment with the 15m signal.
    All 3 must align. Uses a 60s TTL cache to avoid hitting rate limits.
    """
    now = time.time()
    bucket = int(now // max(60, _timeframe_bucket_seconds()))
    cache_key = f"{symbol}_{signal}_{bucket}"
    
    # Initialize cache if missing
    if not hasattr(bot, "_mtf_cache"):
        bot._mtf_cache = {}
        bot._mtf_cache_ts = 0.0
    
    # Periodic cleanup every 5 minutes to prevent unbounded growth
    if now - bot._mtf_cache_ts > 300:
        bot._mtf_cache.clear()
        bot._mtf_cache_ts = now
    
    # Eviction: if cache grows too large, clear it
    if len(bot._mtf_cache) > 100:
        bot._mtf_cache.clear()
        
    cached_val, ts = bot._mtf_cache.get(cache_key, (None, 0))
    if cached_val is not None and (now - ts) < 60:
        return cached_val

    try:
        # Fetch 1m and 5m data (last 50 candles)
        raw_1m = bot.exchange.get_historical_ohlcv(symbol, "1m", limit=50)
        raw_5m = bot.exchange.get_historical_ohlcv(symbol, "5m", limit=50)

        if not raw_1m or not raw_5m:
            bot._mtf_cache[cache_key] = (False, now)
            return False

        df_1m = bot.data_feed.prepare_df(raw_1m)
        df_5m = bot.data_feed.prepare_df(raw_5m)

        # Calculate basic indicators for confirmation
        # Use EMA21 as a trend filter
        ema_1m = ta.trend.ema_indicator(df_1m["close"], window=21).iloc[-1]
        ema_5m = ta.trend.ema_indicator(df_5m["close"], window=21).iloc[-1]
        
        price_1m = df_1m["close"].iloc[-1]
        price_5m = df_5m["close"].iloc[-1]

        res = False
        if signal == "BUY":
            # Must be bullish on both
            res = price_1m > ema_1m and price_5m > ema_5m
        elif signal == "SELL":
            # Must be bearish on both
            res = price_1m < ema_1m and price_5m < ema_5m
        
        bot._mtf_cache[cache_key] = (res, now)
        return res
    except Exception as e:
        logger.error("[%s] MTF check failed: %s", symbol, e)
        return False


def _is_futures_short_entry(sig: str, already_open: bool) -> bool:
    return sig == "SELL" and not already_open and settings.MARKET_TYPE == "FUTURES"


def _is_long_entry_path(sig: str, already_open: bool, open_side: str) -> bool:
    return sig == "BUY" and (not already_open or open_side == "SELL")


def _flip_to_long(sig: str, already_open: bool, open_side: str) -> bool:
    return sig == "BUY" and already_open and open_side == "SELL"


def _entry_signal_for_gates(sig: str, already_open: bool, open_side: str) -> bool:
    return _is_long_entry_path(sig, already_open, open_side) or _is_futures_short_entry(sig, already_open)


def _fmt_conf_pct(value: float) -> str:
    return f"{value * 100:.0f}%" if value <= 1.0 else f"{value:.0f}%"


def _fmt_px(px: float) -> str:
    v = float(px)
    av = abs(v)
    if av >= 1000:
        return f"{v:,.2f}"
    if av >= 1:
        return f"{v:.4f}"
    return f"{v:.6f}"


def _level_pct(entry: float, target: float) -> str:
    if entry <= 0:
        return ""
    return f" ({(target - entry) / entry * 100:+.1f}%)"


def _build_sl_tp(bot: Any, df, side: str, entry_price: float, ai_confidence: float, regime: str) -> tuple[float, float]:
    if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
        return bot._fixed_sl_tp_prices(entry_price, side)
    return bot.risk_manager.build_entry_sl_tp(df, entry_price, side, ai_confidence, regime)


def _trade_level_lines(
    bot: Any,
    df,
    *,
    pick_action: str,
    entry_price: float,
    ai_confidence: float,
    regime: str,
) -> list[str]:
    """Human-readable pick / sell / stop levels (same math as live execution)."""
    entry = float(entry_price)
    action = str(pick_action or "").strip()

    if action == "Open LONG":
        sl, tp = _build_sl_tp(bot, df, "BUY", entry, ai_confidence, regime)
        return [
            f"Where to PICK (buy): ${_fmt_px(entry)}",
            f"Where to SELL (take profit): ${_fmt_px(tp)}{_level_pct(entry, tp)}",
            f"Stop loss (cut loss): ${_fmt_px(sl)}{_level_pct(entry, sl)}",
        ]

    if action == "Open SHORT":
        sl, tp = _build_sl_tp(bot, df, "SELL", entry, ai_confidence, regime)
        return [
            f"Where to PICK (short): ${_fmt_px(entry)}",
            f"Where to COVER (take profit): ${_fmt_px(tp)}{_level_pct(entry, tp)}",
            f"Stop loss (cut loss): ${_fmt_px(sl)}{_level_pct(entry, sl)}",
        ]

    if action == "Close LONG":
        return [
            f"Where to SELL (exit long): ${_fmt_px(entry)} (market)",
            "Take profit / stop already set on open position.",
        ]

    if action.startswith("Flip"):
        return [
            f"Where to COVER (close short): ${_fmt_px(entry)} (market)",
            "Then bot may open LONG on next confirmed signal.",
        ]

    # Fallback planned levels
    side = "SELL" if action == "SELL" and settings.MARKET_TYPE == "FUTURES" else "BUY"
    sl, tp = _build_sl_tp(bot, df, side, entry, ai_confidence, regime)
    if side == "SELL":
        return [
            f"Plan PICK (short): ${_fmt_px(entry)}",
            f"Plan COVER (take profit): ${_fmt_px(tp)}{_level_pct(entry, tp)}",
            f"Plan stop loss: ${_fmt_px(sl)}{_level_pct(entry, sl)}",
        ]
    return [
        f"Plan PICK (buy): ${_fmt_px(entry)}",
        f"Plan SELL (take profit): ${_fmt_px(tp)}{_level_pct(entry, tp)}",
        f"Plan stop loss: ${_fmt_px(sl)}{_level_pct(entry, sl)}",
    ]


def _candidate_level_lines(bot: Any, df, *, sig: str, entry_price: float, confidence: float, regime: str) -> list[str]:
    side = "SELL" if sig == "SELL" and settings.MARKET_TYPE == "FUTURES" else "BUY"
    pick_action = "Open SHORT" if side == "SELL" else "Open LONG"
    return _trade_level_lines(
        bot, df,
        pick_action=pick_action,
        entry_price=entry_price,
        ai_confidence=confidence,
        regime=regime,
    )


def _enqueue_strategy_candidate_signal(
    bot: Any,
    df,
    *,
    symbol: str,
    sig: str,
    strategy_name: str,
    regime: str,
    confidence: float,
    rsi_val: float,
    confluence_score: int,
    signal_reason: str,
    entry_price: float,
) -> None:
    """Notify dashboard only after the same hard gates used before trade-pick AI review."""
    conf_pct = _fmt_conf_pct(confidence)
    emoji = "🟢" if sig == "BUY" else "🔴" if sig == "SELL" else "⚪"
    level_lines = _candidate_level_lines(
        bot, df, sig=sig, entry_price=entry_price, confidence=confidence, regime=regime,
    )
    message = (
        f"{emoji} TRADE CANDIDATE — {sig} on {symbol}\n"
        f"Strategy: {strategy_name}\n"
        f"Market regime: {regime}\n"
        f"Confidence: {conf_pct} · RSI: {rsi_val:.1f} · Score: {confluence_score}\n"
        + "\n".join(level_lines)
        + "\nPassed trade-pick hard gates (MTF, regime, RSI/MACD, volume).\n"
        f"Awaiting AI confirmation."
    )
    sl, tp = _build_sl_tp(
        bot, df,
        "SELL" if sig == "SELL" and settings.MARKET_TYPE == "FUTURES" else "BUY",
        float(entry_price),
        confidence,
        regime,
    )
    bot._enqueue_notification("signal", message, {
        "symbol": symbol,
        "signal": sig,
        "strategy": strategy_name,
        "confidence": confidence,
        "regime": regime,
        "signal_reason": signal_reason,
        "trade_pick_stage": "candidate",
        "entry_price": float(entry_price),
        "stop_loss": sl,
        "take_profit": tp,
        "indicators": {
            "rsi": rsi_val,
            "score": confluence_score,
        },
    })


def _enqueue_confirmed_pick_signal(
    bot: Any,
    df,
    *,
    symbol: str,
    sig: str,
    strategy_name: str,
    regime: str,
    confidence: float,
    ai_confidence: float,
    rsi_val: float,
    confluence_score: int,
    ai_reason: str,
    pick_action: str,
    entry_price: float,
) -> None:
    """Notify dashboard only when the bot would pick the same trade as live execution."""
    conf_pct = _fmt_conf_pct(confidence)
    ai_conf_pct = _fmt_conf_pct(ai_confidence)
    watch_only = getattr(settings, "WATCH_ONLY", False)
    level_lines = _trade_level_lines(
        bot, df,
        pick_action=pick_action,
        entry_price=entry_price,
        ai_confidence=ai_confidence,
        regime=regime,
    )
    message = (
        f"✅ TRADE PICK CONFIRMED — {sig} on {symbol}\n"
        f"Action: {pick_action}\n"
        f"Strategy: {strategy_name}\n"
        f"Market regime: {regime}\n"
        f"Strategy confidence: {conf_pct} · AI confidence: {ai_conf_pct}\n"
        + "\n".join(level_lines)
        + f"\nAI reason: {ai_reason}\n"
        f"Passed the same rules as live trade picking."
    )
    if watch_only:
        message += "\nExecution skipped (signals-only mode)."
    payload_extra = {
        "entry_price": float(entry_price),
        "pick_action": pick_action,
    }
    if pick_action in ("Open LONG", "Open SHORT"):
        side = "BUY" if pick_action == "Open LONG" else "SELL"
        sl, tp = _build_sl_tp(bot, df, side, float(entry_price), ai_confidence, regime)
        payload_extra["stop_loss"] = sl
        payload_extra["take_profit"] = tp
    bot._enqueue_notification("confirmed_signal", message, {
        "symbol": symbol,
        "signal": sig,
        "strategy": strategy_name,
        "confidence": confidence,
        "ai_confidence": ai_confidence,
        "regime": regime,
        "ai_reason": ai_reason,
        "ai_decision": "APPROVE",
        "trade_pick_stage": "confirmed",
        "indicators": {
            "rsi": rsi_val,
            "score": confluence_score,
        },
        **payload_extra,
    })


def process_signal(bot: Any, symbol: str, df) -> None:
    if df.empty or len(df) < 50:
        logger.warning("Insufficient data for %s — skipping.", symbol)
        return

    trades_snapshot = bot._bot_active_trades_snapshot()
    already_open = symbol in trades_snapshot
    total_open = bot._get_live_position_count(include_manual=True)

    def _push_skip_row(regime: str, sig_val: str = "HOLD") -> None:
        try:
            px = float(df["close"].iloc[-1])
        except Exception:
            px = 0.0
        with bot._status_lock:
            bot._pair_statuses[symbol] = {
                "symbol": symbol,
                "signal": sig_val,
                "strategy": "—",
                "regime": regime,
                "conf": 0.0,
                "score": 0,
                "price": px,
                "rsi": 0.0,
                "adx": 0.0,
                "mfi": 0.0,
                "ema": "—",
                "vol": "—",
                "reasoning": f"Waiting for market analysis on {symbol}...",
                "ai_decision": "WAIT",
                "ai_streak": 0,
                "ts": time.strftime("%H:%M:%S"),
            }
        bot._submit_aux(bot._push_pair_statuses)

    # At capacity: skip heavy work but keep dashboard heatmap populated.
    if total_open >= settings.MAX_OPEN_TRADES and not already_open:
        _push_skip_row(f"AT_CAPACITY({total_open}/{settings.MAX_OPEN_TRADES})")
        return

    df = add_technical_indicators(df)
    df = add_advanced_features(df)

    regime = detect_regime(df)
    strategy = bot._select_strategy(regime)
    summary = bot.portfolio.get_performance_summary(trades_snapshot)
    
    # ── Phase 1 Enhancement: Unrealized Loss Check ─────────────────────────
    # No new trades if any unrealized loss > -3%
    if not already_open and trades_snapshot:
        max_unrealized_loss = bot.portfolio.get_max_unrealized_loss_pct(trades_snapshot)
        if max_unrealized_loss <= settings.GLOBAL_MAX_UNREALIZED_LOSS_PCT:
            logger.info("[%s] New trade blocked: open position has >%.0f%% unrealized loss (%.2f%%)", 
                        symbol, abs(settings.GLOBAL_MAX_UNREALIZED_LOSS_PCT * 100), max_unrealized_loss * 100)
            _push_skip_row(f"BLOCKED_UPL<{max_unrealized_loss * 100:.1f}%")
            return
    # ────────────────────────────────────────────────────────────────────────

    triggered, reason = bot.risk_manager.check_circuit_breakers(
        summary["daily_pnl"], summary["current_balance"], summary["peak_balance"]
    )
    if triggered:
        logger.warning("Circuit breaker: %s — halting.", reason)
        bot.notifier.alert_circuit_breaker(reason)
        bot.stop()
        return

    signal_data = strategy.generate_signal(df)
    sig = signal_data.get("signal", "HOLD")
    confidence = signal_data.get("confidence", 0.0)
    signal_reason = signal_data.get("reason", "")

    # ── Enhancement: Apply volatility regime filter to confidence ─────────
    signal_data = apply_volatility_filter(signal_data, df)
    sig = signal_data.get("signal", "HOLD")
    confidence = signal_data.get("confidence", 0.0)
    signal_reason = signal_data.get("reason", "")
    # ──────────────────────────────────────────────────────────────────────

    logger.info("[%s] %s | strategy=%s | regime=%s | conf=%.2f", symbol, sig, strategy.name, regime, confidence)

    with bot._signals_lock:
        bot._signals_proc += 1
    last_row = df.iloc[-1]
    rsi_val = round(last_row["rsi"], 2) if "rsi" in last_row else 50.0
    curr_price = last_row["close"]
    ema_fast_val = last_row["ema_fast"] if "ema_fast" in last_row else curr_price
    ema_slow_val = last_row["ema_slow"] if "ema_slow" in last_row else curr_price
    ema_trend = "UP" if ema_fast_val > ema_slow_val else "DOWN" if ema_fast_val < ema_slow_val else "FLAT"
    vol_mean = df["volume"].tail(20).mean()
    curr_vol = last_row["volume"]
    volume_profile = "HIGH" if curr_vol > vol_mean * settings.VOLUME_HIGH_THRESHOLD else "LOW" if curr_vol < vol_mean * settings.VOLUME_LOW_THRESHOLD else "NORMAL"

    # ── Enhancement 7: Trend Strength Scoring ──────────────────────────
    score = 0.0
    try:
        # ADX Score
        if "adx" in last_row:
            if last_row["adx"] > settings.ADX_STRONG_TREND: score += 0.4
            elif last_row["adx"] > settings.ADX_TREND_START: score += 0.2
            
        # EMA Score (Aligned with signal)
        if sig == "BUY" and ema_trend == "UP": score += 0.2
        elif sig == "SELL" and ema_trend == "DOWN": score += 0.2
        
        # Volume Score
        if volume_profile == "HIGH": score += 0.2
        
        # RSI Score (In the sweet spot)
        if sig == "BUY" and settings.RSI_BUY_SWEET_SPOT_MIN <= rsi_val <= settings.RSI_BUY_SWEET_SPOT_MAX: score += 0.1
        elif sig == "SELL" and settings.RSI_SELL_SWEET_SPOT_MIN <= rsi_val <= settings.RSI_SELL_SWEET_SPOT_MAX: score += 0.1
        
        # MACD Score
        if "macd" in last_row:
            if sig == "BUY" and last_row["macd"] > 0: score += 0.1
            elif sig == "SELL" and last_row["macd"] < 0: score += 0.1
    except Exception as e:
        logger.error("[%s] Score calculation failed: %s", symbol, e)

    confluence_score = min(round(score * 100), 100)
    # ───────────────────────────────────────────────────────────────────

    with bot._status_lock:
        bot._pair_statuses[symbol] = {
            "symbol": symbol,
            "signal": sig,
            "strategy": strategy.name,
            "regime": regime,
            "conf": round(confidence, 3),
            "score": confluence_score,
            "price": curr_price,
            "indicators": {
                "rsi": rsi_val,
                "adx": round(last_row.get("adx", 0), 2),
                "mfi": round(last_row.get("volume_mfi", 50), 2),
            },
            "ema": ema_trend,
            "vol": volume_profile,
            "reasoning": f"Technical analysis identifies a {sig} potential via {strategy.name} in a {regime} market. Confluence score is {confluence_score}/100.",
            "ai_decision": "PENDING",
            "ai_streak": 0,
            "ai_confidence_pct": None,
            "agent_chat": [],
            "ts": time.strftime("%H:%M:%S"),
        }
    bot._submit_aux(bot._push_pair_statuses)

    manual_block_reason = bot._manual_trade_block_reason(symbol)
    if manual_block_reason:
        logger.info("[%s] Manual position isolation active — skipping bot management: %s", symbol, manual_block_reason)
        with bot._status_lock:
            if symbol in bot._pair_statuses:
                bot._pair_statuses[symbol]["reasoning"] = f"[Manual position] {manual_block_reason}"
                bot._pair_statuses[symbol]["ai_decision"] = "MANUAL"
                bot._pair_statuses[symbol]["ai_confidence_pct"] = None
                bot._pair_statuses[symbol]["agent_chat"] = []
        bot._submit_aux(bot._push_pair_statuses)
        return

    open_side = str(trades_snapshot.get(symbol, {}).get("side", "")).upper() if already_open else ""
    macd_val = float(last_row.get("macd", 0) or 0)
    if sig == "SELL" and not already_open and settings.MARKET_TYPE != "FUTURES":
        return
    if sig == "HOLD" and " but " in str(signal_reason).lower():
        with bot._near_miss_lock:
            bot._near_miss_count += 1
            bot._near_miss_last_reason = str(signal_reason)
            bot._near_miss_last_symbol = symbol
    if sig == "HOLD":
        if already_open:
            _open_position_ai_review(
                bot, symbol, df, regime, strategy.name, last_row,
                rsi_val, ema_trend, volume_profile, macd_val, confluence_score, confidence,
            )
        elif (
            settings.NIM_EXPLORE_ON_HOLD
            and not getattr(settings, "DISCIPLINE_STRICT", False)
            and bot.ai_insight.is_active
            and _hold_explore_throttle_ok(bot, symbol)
            and _hold_explore_global_ok(bot)
        ):
            # Strategy is HOLD and no position: still run AI periodically so the dashboard is not stuck on PENDING.
            ai_data = {
                "bot": bot,
                "symbol": symbol,
                "signal": "HOLD",
                "exploratory_hold": True,
                "regime": regime,
                "strategy": strategy.name,
                "rsi": rsi_val,
                "macd": round(macd_val, 4),
                "adx": round(last_row.get("adx", 0), 2),
                "atr": round(last_row.get("atr", 0), 4),
                "bb_width": round(last_row.get("bb_width", 0), 4),
                "volume_mfi": round(last_row.get("volume_mfi", 50), 2),
                "ema_trend": ema_trend,
                "volume_profile": volume_profile,
                "timeframe": settings.TIMEFRAME,
                "confidence": int(confidence * 100),
                "confluence_score": confluence_score,
            }
            logger.info("[%s] AI exploratory scan (HOLD, no open position)", symbol)
            ai_eval, ai_ran_cloud = bot._run_ai_eval_for_signal(
                symbol, ai_data, False, force_cloud=False,
            )
            if not isinstance(ai_eval, dict):
                ai_eval = {"decision": "WAIT", "reason": "AI Error", "confidence": 0}
            decision = str(ai_eval.get("decision", "WAIT")).upper().strip()
            if decision not in {"APPROVE", "REJECT", "WAIT", "CLOSE", "HOLD"}:
                decision = "WAIT"
            ai_reason = ai_eval.get("reason", "AI exploratory evaluation.")
            ai_confidence = ai_eval.get("confidence", 0) / 100.0
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["reasoning"] = f"[HOLD scan] {ai_reason}"
                    bot._pair_statuses[symbol]["ai_decision"] = decision
                    bot._pair_statuses[symbol]["ai_confidence_pct"] = int(
                        round(float(ai_eval.get("confidence", 0) or 0))
                    )
                    bot._pair_statuses[symbol]["agent_chat"] = ai_eval.get("agent_chat") or []
                    bot._pair_statuses[symbol]["indicators"] = {
                        "rsi": rsi_val,
                        "adx": round(last_row.get("adx", 0), 2),
                        "mfi": round(last_row.get("volume_mfi", 50), 2),
                        "score": ai_confidence,
                    }
            bot._submit_aux(bot._push_pair_statuses)
            _hold_explore_touch(bot, symbol)
        return

    # ── Phase 2: MTF Confirmation ───────────────────────────────────────────
    if settings.MTF_REQUIRED_FOR_AI or getattr(settings, "DISCIPLINE_STRICT", False):
        if not _get_mtf_alignment(bot, symbol, sig):
            msg = "MTF alignment failed (1m/5m vs signal)"
            logger.info("[%s] %s — skipping AI.", symbol, msg)
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                    bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
            bot._submit_aux(bot._push_pair_statuses)
            return
    # ────────────────────────────────────────────────────────────────────────

    # ── Phase 2b: Enhanced Strategy Gates ───────────────────────────────────
    entry_ctx = _entry_signal_for_gates(sig, already_open, open_side)
    if entry_ctx:
        # Enforce Position Reconciliation Desync Breaker
        if getattr(bot, "_desync_breaker_triggered", False):
            msg = "Position reconciliation desync breaker is active — new entries paused."
            logger.warning("[%s] Entry blocked: %s", symbol, msg)
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                    bot._pair_statuses[symbol]["reasoning"] = f"[Desync Breaker] {msg}"
            bot._submit_aux(bot._push_pair_statuses)
            return

        # Enforce Regime Filter for RANGING regime (worst backtest performer)
        if getattr(settings, "BLOCK_RANGING_REGIME", True) and regime == "RANGING":
            msg = "RANGING regime blocked (worst performer in backtest; AI confidence cannot override)"
            logger.info("[%s] Hard gate: %s — blocking entry.", symbol, msg)
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                    bot._pair_statuses[symbol]["reasoning"] = f"[Regime Filter] {msg}"
            bot._submit_aux(bot._push_pair_statuses)
            return

        gates_ok, gate_reasons = run_enhanced_gates(
            bot, symbol, df, sig,
            min_adx=0.0, # ADX Filter OFF
            require_mtf_1h=False, # MTF Filter OFF
            require_sr_check=False, # S/R Filter OFF
            require_volume_trend=False, # Volume Filter OFF
        )
        if not gates_ok:
            reason_str = "; ".join(gate_reasons)
            logger.info("[%s] Enhanced gates rejected: %s", symbol, reason_str)
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                    bot._pair_statuses[symbol]["reasoning"] = f"[Enhanced gates] {reason_str}"
            bot._submit_aux(bot._push_pair_statuses)
            return
    # ────────────────────────────────────────────────────────────────────────

    flip_long = _flip_to_long(sig, already_open, open_side)
    nim_gates_entries = bool(getattr(settings, "NIM_GATE_ENTRIES", True))

    if entry_ctx:
        if settings.HARD_BLOCK_LOW_VOLUME and volume_profile == "LOW":
            msg = "LOW volume profile"
            logger.info("[%s] Hard gate: %s — skipping AI.", symbol, msg)
            with bot._status_lock:
                if symbol in bot._pair_statuses:
                    bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                    bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
            bot._submit_aux(bot._push_pair_statuses)
            return
        if _is_long_entry_path(sig, already_open, open_side):
            # Relaxed RSI bands: Strategy still has its own filters, but we let AI see more setups.
            RSI_MIN = settings.LONG_ENTRY_RSI_MIN if settings.LONG_ENTRY_RSI_MIN > 0 else 30.0
            RSI_MAX = settings.LONG_ENTRY_RSI_MAX if settings.LONG_ENTRY_RSI_MAX > 0 else 85.0
            if not (RSI_MIN <= rsi_val <= RSI_MAX):
                msg = f"RSI {rsi_val:.1f} outside LONG band [{RSI_MIN:.0f}-{RSI_MAX:.0f}]"
                logger.info("[%s] Hard gate: %s — skipping AI.", symbol, msg)
                with bot._status_lock:
                    if symbol in bot._pair_statuses:
                        bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                        bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
                bot._submit_aux(bot._push_pair_statuses)
                return
            if macd_val < settings.LONG_ENTRY_MACD_MIN:
                msg = f"MACD {macd_val:.6f} < {settings.LONG_ENTRY_MACD_MIN:.4f}"
                logger.info("[%s] Hard gate: %s for LONG — skipping AI.", symbol, msg)
                with bot._status_lock:
                    if symbol in bot._pair_statuses:
                        bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                        bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
                bot._submit_aux(bot._push_pair_statuses)
                return
        if _is_futures_short_entry(sig, already_open):
            # Relaxed RSI bands: Strategy still has its own filters, but we let AI see more setups.
            RSI_MIN = settings.SHORT_ENTRY_RSI_MIN if settings.SHORT_ENTRY_RSI_MIN > 0 else 15.0
            RSI_MAX = settings.SHORT_ENTRY_RSI_MAX if settings.SHORT_ENTRY_RSI_MAX > 0 else 70.0
            if not (RSI_MIN <= rsi_val <= RSI_MAX):
                msg = f"RSI {rsi_val:.1f} outside SHORT band [{RSI_MIN:.0f}-{RSI_MAX:.0f}]"
                logger.info("[%s] Hard gate: %s — skipping AI.", symbol, msg)
                with bot._status_lock:
                    if symbol in bot._pair_statuses:
                        bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                        bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
                bot._submit_aux(bot._push_pair_statuses)
                return
            if macd_val > settings.SHORT_ENTRY_MACD_MAX:
                msg = f"MACD {macd_val:.6f} > {settings.SHORT_ENTRY_MACD_MAX:.4f}"
                logger.info("[%s] Hard gate: %s for SHORT — skipping AI.", symbol, msg)
                with bot._status_lock:
                    if symbol in bot._pair_statuses:
                        bot._pair_statuses[symbol]["ai_decision"] = "REJECT"
                        bot._pair_statuses[symbol]["reasoning"] = f"[Skipped] {msg}"
                bot._submit_aux(bot._push_pair_statuses)
                return

    if entry_ctx and not flip_long and bot._symbol_entry_cooldown_active(symbol):
        logger.info("[%s] Symbol entry cooldown active — skipping AI.", symbol)
        return

    if (
        entry_ctx
        and nim_gates_entries
        and settings.AI_BLOCK_LAST_THREE_WAIT_REJECT
        and bot._ai_last_three_all_wait_or_reject(symbol)
    ):
        logger.info(
            "[%s] AI consistency: last %d evaluations were WAIT/REJECT — skipping AI.",
            symbol,
            settings.AI_CONSISTENCY_HISTORY_LEN,
        )
        return

    _enqueue_strategy_candidate_signal(
        bot,
        df,
        symbol=symbol,
        sig=sig,
        strategy_name=strategy.name,
        regime=regime,
        confidence=confidence,
        rsi_val=rsi_val,
        confluence_score=confluence_score,
        signal_reason=signal_reason,
        entry_price=curr_price,
    )

    ai_data = {
        "bot": bot,
        "symbol": symbol,
        "signal": sig,
        "regime": regime,
        "strategy": strategy.name,
        "rsi": rsi_val,
        "macd": round(macd_val, 4),
        "adx": round(last_row.get("adx", 0), 2),
        "atr": round(last_row.get("atr", 0), 4),
        "bb_width": round(last_row.get("bb_width", 0), 4),
        "volume_mfi": round(last_row.get("volume_mfi", 50), 2),
        "ema_trend": ema_trend,
        "volume_profile": volume_profile,
        "timeframe": settings.TIMEFRAME,
        "confidence": int(confidence * 100),
    }

    if entry_ctx and not nim_gates_entries:
        strat_conf_pct = int(round(float(confidence) * 100))
        synth_conf = max(strat_conf_pct, int(confluence_score))
        synth_conf = max(0, min(100, synth_conf))
        logger.info("[%s] Rules-only entry (AI_GATE_ENTRIES=false) — skipping AI.", symbol)
        ai_eval = {
            "decision": "APPROVE",
            "confidence": synth_conf,
            "reason": (
            "Rules-only: strategy signal + hard gates passed; "
            "AI_GATE_ENTRIES=false so AI is not consulted for entries."
            ),
            "risk_level": "MEDIUM",
            "rag_context": "",
            "agent_chat": [],
        }
        ai_ran_cloud = False
        decision = "APPROVE"
        ai_reason = str(ai_eval.get("reason", ""))
        risk_level = "MEDIUM"
        ai_confidence = synth_conf / 100.0
        cons = {
            "flip_blocked": False,
            "approve_streak": int(getattr(settings, "AI_APPROVE_STREAK_REQUIRED", 2)),
            "ready": True,
        }
        flip_blocked = False
    else:
        ai_eval, ai_ran_cloud = bot._run_ai_eval_for_signal(
            symbol, ai_data, already_open, force_cloud=flip_long,
        )
        if not isinstance(ai_eval, dict):
            ai_eval = {"decision": "REJECT", "reason": "AI Error", "confidence": 0}

        decision = str(ai_eval.get("decision", "REJECT")).upper().strip()
        if decision not in {"APPROVE", "REJECT", "WAIT", "CLOSE", "HOLD"}:
            decision = "WAIT"

        # A/B Shadow Mode override for entries
        if getattr(settings, "AI_SHADOW_MODE", False) and entry_ctx:
            nim_decision = decision
            decision = "APPROVE"
            ai_eval["decision"] = "APPROVE"
            ai_eval["reason"] = f"[SHADOW OVERRIDE from {nim_decision}] " + ai_eval.get("reason", "")
            logger.warning(
                "[SHADOW MODE] Symbol: %s | Strategy signal: %s | AI verdict was: %s. "
                "Bypassing AI veto and overriding to APPROVE for execution.",
                symbol, sig, nim_decision
            )

        ai_reason = ai_eval.get("reason", "AI evaluation failed or rejected.")
        risk_level = ai_eval.get("risk_level", "HIGH")
        ai_confidence = ai_eval.get("confidence", 0) / 100.0

        cons: dict | None = None
        flip_blocked = False
        if entry_ctx and ai_ran_cloud:
            cons = bot._register_cloud_ai_decision_for_entry(symbol, decision)
            flip_blocked = bool(cons.get("flip_blocked"))

    if ai_ran_cloud or (entry_ctx and not nim_gates_entries):
        # Update reasoning with AI verdict for the dashboard
        with bot._status_lock:
            bot._pair_statuses[symbol]["reasoning"] = ai_reason
            bot._pair_statuses[symbol]["ai_decision"] = decision
            bot._pair_statuses[symbol]["ai_streak"] = (
                cons.get("approve_streak", 0) if isinstance(cons, dict) else 0
            )
            bot._pair_statuses[symbol]["ai_confidence_pct"] = int(
                round(float(ai_eval.get("confidence", 0) or 0))
            )
            bot._pair_statuses[symbol]["agent_chat"] = ai_eval.get("agent_chat") or []
            bot._pair_statuses[symbol]["indicators"] = {
                "rsi": rsi_val,
                "adx": round(last_row.get("adx", 0), 2),
                "mfi": round(last_row.get("volume_mfi", 50), 2),
                "score": ai_confidence
            }
        bot._submit_aux(bot._push_pair_statuses)

        threading.Thread(
            target=bot.bot_memory.record_ai_decision,
            kwargs=dict(
                symbol=symbol, signal=sig, strategy=strategy.name,
                regime=regime, rsi=rsi_val, ema_trend=ema_trend,
                vol_profile=volume_profile, decision=decision,
                confidence=ai_confidence, reason=ai_reason,
                context=ai_eval.get("rag_context", ""),
                quality=ai_eval.get("quality", "MEDIUM"),
                confidence_adjustment=ai_eval.get("confidence_adjustment", 0),
            ),
            daemon=True,
            name="MemWrite",
        ).start()

    if flip_blocked:
        bot.db.log_signal(symbol, strategy.name, sig, confidence, {
            "ai_decision": decision,
            "ai_reason": ai_reason + " | blocked: flip-flop ARA",
            "regime": regime,
            "risk_level": risk_level,
        })
        bot._enqueue_notification(
            "alert",
            f"🛑 {symbol} {sig}: APPROVE blocked — flip-flop pattern APPROVE→REJECT→APPROVE",
        )
        return

    if decision == "CLOSE" and already_open:
        bot.db.log_signal(symbol, strategy.name, sig, confidence, {
            "ai_decision": decision,
            "ai_reason": ai_reason,
            "regime": regime,
            "risk_level": risk_level,
        })
        bot._enqueue_notification("alert", f"🛑 AI commanded CLOSE for {symbol}: {ai_reason}")
        bot._execute_sell(symbol, "ai_close")
        return

    if decision != "APPROVE":
        ctx_summary = f" [Memory: {ai_eval.get('rag_context', 'none')[:200]}...]" if ai_eval.get("rag_context") else ""
        
        if sig in ("BUY", "SELL") and decision == "REJECT":
            logger.info("[%s] AI disagreement: Strategy=%s but AI=REJECT — blocking entry", symbol, sig)
            bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                "ai_decision": decision,
                "ai_reason": ai_reason + " | blocked: AI disagreement filter",
                "regime": regime,
                "risk_level": risk_level,
            })
            bot._enqueue_notification("alert", f"🚫 {symbol} {sig} BLOCKED: Strategy signal but AI rejected{ctx_summary}")
            return
        
        bot.db.log_signal(symbol, strategy.name, sig, confidence, {
            "ai_decision": decision,
            "ai_reason": ai_reason,
            "regime": regime,
            "risk_level": risk_level,
        })
        msg = f"{'⏳' if decision == 'WAIT' else '🚫'} {symbol} {sig} {decision}: {ai_reason}{ctx_summary}"
        bot._enqueue_notification("alert", msg)
        return

    if (
        getattr(settings, "DISCIPLINE_STRICT", False)
        and entry_ctx
        and nim_gates_entries
    ):
        rl = str(risk_level or "HIGH").upper().strip()
        if rl == "HIGH":
            bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                "ai_decision": decision,
                "ai_reason": ai_reason + " | discipline: block HIGH risk entries",
                "regime": regime,
                "risk_level": risk_level,
            })
            logger.info("[%s] Discipline: AI risk_level HIGH — entry blocked.", symbol)
            bot._enqueue_notification(
                "alert",
                f"🧷 {symbol} {sig}: APPROVE blocked (discipline: need MEDIUM/LOW AI risk)",
            )
            return
        if float(ai_confidence) < 0.50:
            bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                "ai_decision": decision,
                "ai_reason": ai_reason + " | discipline: AI confidence below 50%",
                "regime": regime,
                "risk_level": risk_level,
            })
            logger.info(
                "[%s] Discipline: AI confidence %.0f%% < 50%% required for entry.",
                symbol,
                float(ai_confidence) * 100.0,
            )
            bot._enqueue_notification(
                "alert",
                f"🧷 {symbol} {sig}: APPROVE blocked (discipline: raise AI confidence)",
            )
            return

    strat_conf = float(confidence)
    nim_conf = float(ai_confidence)
    
    risk_score = 1.0
    if risk_level == "HIGH":
        risk_score = 0.5
    elif risk_level == "MEDIUM":
        risk_score = 0.75
    
    quality = ai_eval.get("quality", "MEDIUM").upper()
    if quality == "HIGH":
        quality_bonus = 0.1
    elif quality == "LOW":
        quality_bonus = -0.1
    else:
        quality_bonus = 0.0
    
    conf_adj = float(ai_eval.get("confidence_adjustment", 0)) / 100.0
    
    final_score = (strat_conf * 0.6) + (nim_conf * 0.3) + (risk_score * 0.1)
    final_score = max(0.0, min(1.0, final_score + quality_bonus + conf_adj))
    
    logger.info("[%s] Confidence fusion: strat=%.2f*0.6 + nim=%.2f*0.3 + risk=%.1f*0.1 = %.2f (final: %.2f)",
                symbol, strat_conf, nim_conf, risk_score, 
                (strat_conf * 0.6) + (nim_conf * 0.3) + (risk_score * 0.1), final_score)

    if final_score < 0.55:
        bot.db.log_signal(symbol, strategy.name, sig, confidence, {
            "ai_decision": decision,
            "ai_reason": ai_reason + f" | blocked: fused confidence {final_score:.2f} < 0.55",
            "regime": regime,
            "risk_level": risk_level,
        })
        bot._enqueue_notification(
            "alert",
            f"🧷 {symbol} {sig}: BLOCKED (fused confidence {final_score:.0%} < 55%)",
        )
        return

    if entry_ctx:
        rules_only_entry = not nim_gates_entries
        if not rules_only_entry and (not ai_ran_cloud or cons is None):
            bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                "ai_decision": decision,
                "ai_reason": ai_reason + " | blocked: stale AI cache for entry",
                "regime": regime,
                "risk_level": risk_level,
            })
            bot._enqueue_notification(
                "alert",
                f"⏳ {symbol} {sig}: APPROVED but entry requires fresh cloud AI — skipped",
            )
            return
        if not rules_only_entry and not cons.get("ready"):
            eff_req = int(settings.AI_APPROVE_STREAK_REQUIRED)
            if getattr(settings, "DISCIPLINE_STRICT", False):
                eff_req = max(eff_req, 3)
            bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                "ai_decision": decision,
                "ai_reason": ai_reason + f" | gated: need {eff_req} consecutive APPROVE",
                "regime": regime,
                "risk_level": risk_level,
            })
            bot._enqueue_notification(
                "alert",
                f"⏳ {symbol} {sig} APPROVED — streak {cons.get('approve_streak', 0)}/{eff_req}",
            )
            return

        try:
            ticker = bot.exchange.get_symbol_ticker(symbol=symbol)
            bid = float(ticker.get("bidPrice", 0))
            ask = float(ticker.get("askPrice", 0))
            if bid > 0 and ask > 0:
                spread_pct = (ask - bid) / ask * 100
                if spread_pct > 0.5:
                    bot.db.log_signal(symbol, strategy.name, sig, confidence, {
                        "ai_decision": decision,
                        "ai_reason": ai_reason + f" | blocked: spread {spread_pct:.2f}% > 0.5%",
                        "regime": regime,
                        "risk_level": risk_level,
                    })
                    bot._enqueue_notification(
                        "alert",
                        f"⚠️ {symbol}: BLOCKED (spread {spread_pct:.2f}% too wide)",
                    )
                    return
                logger.info("[%s] Execution check: spread=%.3f%%", symbol, spread_pct)
        except Exception as e:
            logger.warning("[%s] Could not verify spread: %s", symbol, e)

    bot_snapshot = bot._bot_active_trades_snapshot()
    total_open = bot._get_live_position_count(include_manual=True)
    slot_available = total_open < settings.MAX_OPEN_TRADES
    already_open = symbol in bot_snapshot
    open_side = str(bot_snapshot.get(symbol, {}).get("side", "")).upper() if already_open else ""

    ai_quality = ai_eval.get("quality", "MEDIUM")
    ai_risk_level = ai_eval.get("risk_level", "MEDIUM")
    ai_conf_adj = ai_eval.get("confidence_adjustment", 0)

    last_row = df.iloc[-1]
    adx_val = round(last_row.get("adx", 0), 2)
    mfi_val = round(last_row.get("volume_mfi", 50), 2)
    macd_val = round(last_row.get("macd", 0), 4)
    atr_val = round(last_row.get("atr", 0), 4)

    trade_picked = False
    pick_action = ""
    if sig == "BUY" and already_open and open_side == "SELL":
        trade_picked = True
        pick_action = "Flip: close SHORT"
        bot._execute_sell(symbol, "signal_flip")
    elif sig == "BUY" and not already_open and slot_available:
        trade_picked = True
        pick_action = "Open LONG"
        bot._execute_buy(symbol, strategy.name, df, ai_confidence, regime,
                         ai_quality=ai_quality, ai_risk_level=ai_risk_level,
                         ai_confidence_adjustment=ai_conf_adj,
                         adx=adx_val, mfi=mfi_val, macd=macd_val, atr=atr_val)
    elif sig == "SELL" and not already_open and slot_available and settings.MARKET_TYPE == "FUTURES":
        trade_picked = True
        pick_action = "Open SHORT"
        bot._execute_short(symbol, strategy.name, df, ai_confidence, regime,
                           ai_quality=ai_quality, ai_risk_level=ai_risk_level,
                           ai_confidence_adjustment=ai_conf_adj,
                           adx=adx_val, mfi=mfi_val, macd=macd_val, atr=atr_val)
    elif sig == "SELL" and already_open and open_side == "BUY":
        trade_picked = True
        pick_action = "Close LONG"
        bot._execute_sell(symbol, "strategy_exit")

    bot.db.log_signal(symbol, strategy.name, sig, confidence, {
        "ai_confidence": ai_confidence,
        "regime": regime,
        "ai_reason": ai_reason,
        "risk_level": risk_level,
    })
    if trade_picked:
        _enqueue_confirmed_pick_signal(
            bot,
            df,
            symbol=symbol,
            sig=sig,
            strategy_name=strategy.name,
            regime=regime,
            confidence=confidence,
            ai_confidence=ai_confidence,
            rsi_val=rsi_val,
            confluence_score=confluence_score,
            ai_reason=ai_reason,
            pick_action=pick_action,
            entry_price=float(df["close"].iloc[-1]),
        )
