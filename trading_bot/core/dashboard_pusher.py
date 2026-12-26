import httpx
import time

from trading_bot.ai.nvidia_nim import ai_reasoning_model_id


def _get_futures_holdings_usdt(bot) -> float:
    """Mark-to-market notional of all open futures positions."""
    try:
        raw_positions = bot.exchange.client.futures_position_information()
        total = 0.0
        for p in raw_positions or []:
            amt = float(p.get("positionAmt", 0) or 0)
            if abs(amt) <= 0:
                continue
            mark = float(p.get("markPrice", 0) or 0)
            if mark <= 0:
                continue
            total += abs(amt) * mark
        return round(total, 2)
    except Exception:
        return -1.0

def _get_futures_account_snapshot(bot) -> dict:
    try:
        acct = bot.exchange.client.futures_account()
        wallet = float(acct.get("totalWalletBalance", 0) or 0)
        unreal = float(acct.get("totalUnrealizedProfit", 0) or 0)
        equity = float(acct.get("totalMarginBalance", wallet + unreal) or (wallet + unreal))
        avail = float(acct.get("availableBalance", 0) or 0)
        return {
            "wallet_balance": round(wallet, 2),
            "unrealized_pnl": round(unreal, 2),
            "equity": round(equity, 2),
            "available_balance": round(avail, 2),
        }
    except Exception:
        return {}


def push_pair_statuses(bot) -> None:
    try:
        bot._notify_queue.put_nowait({"endpoint": "pair_status", "payload": {"pairs": bot._pair_statuses}})
    except Exception:
        pass


def push_health(bot) -> None:
    try:
        uptime_s = int(time.time() - bot._start_time)
        with bot._trades_lock:
            trades_snapshot = dict(bot.active_trades)
            bot_trades_snapshot = {
                sym: trade for sym, trade in trades_snapshot.items() if not trade.get("is_manual")
            }
            open_trades = len(bot_trades_snapshot)
        market_type = "FUTURES" if bot.exchange.is_futures else "SPOT"
        refresh_ttl = float(getattr(bot.settings, "DASHBOARD_HEALTH_REFRESH_SEC", 60) or 60)
        now = time.time()
        cache_ts = float(getattr(bot, "_dashboard_health_cache_ts", 0.0) or 0.0)
        cached_health = dict(getattr(bot, "_dashboard_health_cache", {}) or {})
        needs_refresh = (not cached_health) or (now - cache_ts >= refresh_ttl)

        if needs_refresh:
            refreshed: dict = {}
            if bot.exchange.is_futures:
                cash = bot.portfolio.get_current_balance()
                last_cash = float(getattr(bot, "_last_valid_cash", 0.0) or 0.0)
                if cash > 0:
                    bot._last_valid_cash = cash
                elif last_cash > 0:
                    cash = last_cash

                futures_holdings = _get_futures_holdings_usdt(bot)
                last_holdings = float(getattr(bot, "_last_valid_futures_holdings", 0.0) or 0.0)
                if futures_holdings >= 0:
                    bot._last_valid_futures_holdings = futures_holdings
                else:
                    futures_holdings = last_holdings

                acct = _get_futures_account_snapshot(bot)
                wallet_balance = float(acct.get("wallet_balance", 0.0) or 0.0)
                unrealized_pnl = float(acct.get("unrealized_pnl", 0.0) or 0.0)
                available_balance = float(acct.get("available_balance", 0.0) or 0.0)
                in_positions = futures_holdings
                total_equity = float(acct.get("equity", 0.0) or 0.0) or round(cash + futures_holdings, 2)
                refreshed = {
                    "cash": round(cash, 2),
                    "total_equity": round(total_equity, 2),
                    "in_positions": round(in_positions, 2),
                    "futures_holdings": round(futures_holdings, 2),
                    "wallet_balance": round(wallet_balance, 2),
                    "unrealized_pnl": round(unrealized_pnl, 2),
                    "available_balance": round(available_balance, 2),
                }
            else:
                cash = bot.portfolio.get_current_balance()
                last_cash = float(getattr(bot, "_last_valid_cash", 0.0) or 0.0)
                if cash > 0:
                    bot._last_valid_cash = cash
                elif last_cash > 0:
                    cash = last_cash
                futures_holdings = 0.0
                total_equity = bot.portfolio.get_total_equity(trades_snapshot)
                refreshed = {
                    "cash": round(cash, 2),
                    "total_equity": round(total_equity, 2),
                    "in_positions": round(total_equity - cash, 2),
                    "futures_holdings": 0.0,
                    "wallet_balance": 0.0,
                    "unrealized_pnl": 0.0,
                    "available_balance": 0.0,
                }

            cached_health = refreshed
            bot._dashboard_health_cache = refreshed
            bot._dashboard_health_cache_ts = now

        cash = float(cached_health.get("cash", 0.0) or 0.0)
        total_equity = float(cached_health.get("total_equity", 0.0) or 0.0)
        in_positions = float(cached_health.get("in_positions", 0.0) or 0.0)
        futures_holdings = float(cached_health.get("futures_holdings", 0.0) or 0.0)
        wallet_balance = float(cached_health.get("wallet_balance", 0.0) or 0.0)
        unrealized_pnl = float(cached_health.get("unrealized_pnl", 0.0) or 0.0)
        available_balance = float(cached_health.get("available_balance", 0.0) or 0.0)
        trade_levels: dict = {}
        active_orders: list = []
        for sym, t in bot_trades_snapshot.items():
            try:
                slv = float(t.get("sl") or 0)
                tpv = float(t.get("tp") or 0)
                if slv <= 0 and tpv <= 0:
                    continue
                sym_u = str(sym).upper()
                side = str(t.get("side", "BUY")).upper()
                pos_side = "SHORT" if side == "SELL" else "LONG"
                trade_levels[sym_u] = {
                    "sl": round(slv, 8) if slv > 0 else None,
                    "tp": round(tpv, 8) if tpv > 0 else None,
                    "side": side,
                }
                if slv > 0:
                    active_orders.append(
                        {
                            "symbol": sym_u,
                            "role": "SL",
                            "order_type": "STOP_MARKET",
                            "position_side": pos_side,
                            "trigger_price": round(slv, 8),
                        }
                    )
                if tpv > 0:
                    active_orders.append(
                        {
                            "symbol": sym_u,
                            "role": "TP",
                            "order_type": "TAKE_PROFIT_MARKET",
                            "position_side": pos_side,
                            "trigger_price": round(tpv, 8),
                        }
                    )
            except (TypeError, ValueError):
                continue

        httpx.post(
            f"{bot.DASHBOARD_URL}/api/health",
            json={
                "uptime_s": uptime_s,
                "pairs_active": len(bot.active_pairs),
                "signals_proc": bot._signals_proc,
                "open_trades": open_trades,
                "trade_levels": trade_levels,
                "active_orders": active_orders,
                "near_miss_count": bot._near_miss_count,
                "near_miss_last_reason": bot._near_miss_last_reason,
                "near_miss_last_symbol": bot._near_miss_last_symbol,
                "balance": round(cash, 2),
                "total_equity": round(total_equity, 2),
                "in_positions": in_positions,
                "futures_holdings": futures_holdings,
                "wallet_balance": wallet_balance,
                "unrealized_pnl": unrealized_pnl,
                "available_balance": available_balance,
                "market_type": market_type,
                "ai_status": (
                    f"{getattr(bot.ai_insight, 'provider_label', 'AI')} ({getattr(bot.ai_insight, 'reasoning_model', getattr(bot.ai_insight, 'signal_model', ai_reasoning_model_id()))})"
                    if getattr(bot.ai_insight, "is_active", False)
                    else "AI inactive (no compatible API key)"
                ),
                "status": "running" if bot._running else "stopped",
                "risk_per_trade": bot.settings.RISK_PER_TRADE,
                "daily_loss_limit": bot.settings.DAILY_LOSS_LIMIT,
                "max_drawdown": bot.settings.MAX_DRAWDOWN,
                "consecutive_loss_limit": bot.settings.CONSECUTIVE_LOSS_LIMIT,
            },
            timeout=2.0,
        )
    except Exception:
        pass


def push_memory_report(bot) -> None:
    try:
        report = bot.rag_engine.get_self_improvement_report()
        httpx.post(f"{bot.DASHBOARD_URL}/api/memory-report", json=report, timeout=2.0)
    except Exception:
        pass
