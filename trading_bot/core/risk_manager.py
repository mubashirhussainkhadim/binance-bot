import math
import ta
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)

class RiskManager:
    def __init__(self, db):
        self.db = db
        # Session-scoped consecutive loss counter — reset on each bot start
        # so previous-session losses don't trip the breaker on restart.
        self._session_consecutive_losses = 0
        self._last_trade_pnl: float | None = None

    def record_trade_result(self, pnl: float):
        """Call after every closed trade to maintain session loss streak."""
        if pnl < 0:
            self._session_consecutive_losses += 1
        else:
            self._session_consecutive_losses = 0   # reset on any win
        self._last_trade_pnl = pnl
        logger.debug("Session consecutive losses: %d", self._session_consecutive_losses)

    def get_leverage(self) -> int:
        """
        Progressive leverage based on closed trade count and win rate:
        - First 10 trades: 5x
        - 11 to 20 trades (or win rate < 45%): 10x
        - Over 20 trades and win rate >= 45%:
           - Win rate < 50%: 15x
           - Win rate >= 50%: 20x (max configured FUTURES_LEVERAGE)
        Set ``FUTURES_LEVERAGE_RAMP_DISABLED=true`` to bypass and use configured leverage.
        """
        try:
            if getattr(settings, "FUTURES_LEVERAGE_RAMP_DISABLED", False):
                return max(1, int(settings.FUTURES_LEVERAGE))
            closed = int(self.db.get_closed_trade_count() or 0)
            win_rate = float(self.db.get_overall_win_rate() or 0.0)
            
            if closed == 0:
                logger.info("Cold-start leverage bypass (closed trades = 0): using full FUTURES_LEVERAGE %dx.", settings.FUTURES_LEVERAGE)
                return max(1, int(settings.FUTURES_LEVERAGE))
            elif closed <= 10:
                logger.info("Conservative ramp (closed trades %d <= 10): leverage capped at 5x.", closed)
                return 5
            elif closed <= 20 or win_rate < 45.0:
                logger.info("Conservative ramp (closed trades %d, win rate %.1f%%): leverage capped at 10x.", closed, win_rate)
                return 10
            elif win_rate < 50.0:
                logger.info("Moderate ramp (closed trades %d, win rate %.1f%%): leverage capped at 15x.", closed, win_rate)
                return 15
            else:
                return max(1, int(settings.FUTURES_LEVERAGE))
        except Exception as e:
            logger.error("Error calculating leverage: %s", e)
            return 10

    def calculate_position_size(self, balance, entry_price, stop_loss, ai_confidence=0.5, side='BUY', regime=None):
        if balance <= 0:
            return 0.0

        risk_amount = balance * settings.RISK_PER_TRADE  # fraction of equity (see RISK_PER_TRADE)
        
        # Reduce risk by 50% in RANGING regime to reduce chop losses
        if regime == "RANGING":
            risk_amount *= 0.5
            logger.info("Ranging market detected: reducing position risk by 50%% to %.4f USDT.", risk_amount)

        if getattr(settings, "DISCIPLINE_STRICT", False):
            risk_amount *= 0.55

        # AI-Adjusted Risk — only meaningful adjustments (discipline mode: never size up on AI hype)
        strict = getattr(settings, "DISCIPLINE_STRICT", False)
        if not strict and ai_confidence >= 0.9:
            risk_amount *= 1.5   # High confidence: increase size
        elif ai_confidence < 0.4:
            risk_amount *= 0.5   # Very low confidence: reduce size
        # 0.4–0.9 range: use base risk (no penalty)

        if side == 'SELL':
            risk_per_share = stop_loss - entry_price
        else:
            risk_per_share = entry_price - stop_loss
        if risk_per_share <= 0:
            return 0.0

        quantity = risk_amount / risk_per_share

        # ── Notional Enforcements ──────────────────────────────────────────
        min_notional = max(1.0, float(settings.MIN_ORDER_NOTIONAL_USDT))
        max_notional = float(settings.MAX_ORDER_NOTIONAL_USDT)

        # In FUTURES mode, leverage allows us to support notionals larger than 30% of balance.
        # So we do not cap the max_notional by balance * 0.30 if settings.MARKET_TYPE == "FUTURES".
        # If in SPOT mode, we can still cap it by balance * 0.95 (to account for fees/slippage).
        if settings.MARKET_TYPE != "FUTURES":
            max_portfolio_pct = balance * 0.95
            max_notional = min(max_notional, max_portfolio_pct)

        if min_notional > max_notional:
            return 0.0

        proposed_notional = quantity * entry_price

        # Floor proposed notional to min_notional
        if proposed_notional < min_notional:
            leverage = self.get_leverage() if settings.MARKET_TYPE == "FUTURES" else 1.0
            if balance * leverage >= min_notional:
                quantity = min_notional / entry_price
            else:
                return 0.0

        # Cap proposed notional to max_notional
        if quantity * entry_price > max_notional:
            quantity = max_notional / entry_price

        # Final check: is the resulting notional strictly between min and max?
        final_notional = quantity * entry_price
        if final_notional + 1e-9 < min_notional or final_notional - 1e-9 > max_notional:
            return 0.0

        return quantity

    def build_entry_sl_tp(
        self,
        df,
        entry_price: float,
        side: str,
        ai_confidence: float,
        regime: str | None,
    ) -> tuple[float, float]:
        """
        Returns ``(stop_loss, take_profit)`` for a new entry.
        Fixed-% mode uses only entry and side; otherwise ATR stop and regime/AI R multiple.
        """
        e = float(entry_price)
        su = str(side or "BUY").strip().upper()
        is_short = su in ("SELL", "SHORT")

        if getattr(settings, "USE_FIXED_SL_TP_PCT", False):
            sl_pct = max(1e-9, float(getattr(settings, "FIXED_STOP_LOSS_PCT", 0.03)))
            tp_pct = max(1e-9, float(getattr(settings, "FIXED_TAKE_PROFIT_PCT", 0.06)))
            if is_short:
                return e * (1.0 + sl_pct), e * (1.0 - tp_pct)
            return e * (1.0 - sl_pct), e * (1.0 + tp_pct)

        atr_side = "SELL" if is_short else "BUY"
        sl = self.get_atr_stop_loss(df, e, side=atr_side)
        r_mult = self.take_profit_reward_ratio(ai_confidence, regime)
        risk_dist = abs(e - sl)
        if is_short:
            return sl, e - risk_dist * r_mult
        return sl, e + risk_dist * r_mult

    def enforce_min_notional_and_min_tp_profit(
        self,
        entry: float,
        stop: float,
        tp: float,
        quantity: float,
        side: str,
        balance: float,
        *,
        lock_tp: bool = False,
    ) -> tuple[float, float] | None:
        """
        Ensure position notional >= MIN_ORDER_NOTIONAL_USDT and expected TP profit
        >= MIN_TAKE_PROFIT_PROFIT_USDT by increasing size and/or widening TP (capped
        by MAX_ORDER_NOTIONAL_USDT and TP_REWARD_R_CAP × risk).
        If ``lock_tp`` (e.g. fixed % bracket), only quantity is raised; TP is never widened.
        Returns (quantity, take_profit) or None if constraints cannot be met.
        """
        entry_f = float(entry)
        sl_f = float(stop)
        tp_f = float(tp)
        qty = max(0.0, float(quantity))
        if entry_f <= 0 or qty <= 0:
            return None

        su = str(side or "BUY").strip().upper()
        is_short = su in ("SELL", "SHORT")

        if is_short:
            risk_u = sl_f - entry_f
            rew_u = entry_f - tp_f
        else:
            risk_u = entry_f - sl_f
            rew_u = tp_f - entry_f

        if risk_u <= 0 or rew_u <= 0:
            return None

        min_n = max(1.0, float(getattr(settings, "MIN_ORDER_NOTIONAL_USDT", 800.0) or 800.0))
        min_p = max(0.0, float(getattr(settings, "MIN_TAKE_PROFIT_PROFIT_USDT", 0.0) or 0.0))
        max_notional = float(getattr(settings, "MAX_ORDER_NOTIONAL_USDT", 1000.0) or 1000.0)

        # In FUTURES mode, leverage allows us to support notionals larger than 30% of balance.
        # So we do not cap the max_notional by balance * 0.30 if settings.MARKET_TYPE == "FUTURES".
        # If in SPOT mode, we can still cap it by balance * 0.95.
        if settings.MARKET_TYPE != "FUTURES":
            max_portfolio_pct = max(0.0, float(balance)) * 0.95
            max_notional = min(max_notional, max_portfolio_pct)

        if max_notional < min_n - 1e-9:
            logger.warning(
                "enforce_min_notional: max_notional %.2f < min_notional %.2f (raise MAX_ORDER_NOTIONAL_USDT or balance)",
                max_notional,
                min_n,
            )
            return None

        max_r = float(getattr(settings, "TP_REWARD_R_CAP", 4.0) or 4.0)
        max_rew = risk_u * max_r

        def _profit_usdt(q: float, rew: float) -> float:
            return max(0.0, q) * max(0.0, rew)

        # Floor notional
        qty = max(qty, min_n / entry_f)

        if min_p > 0:
            qty = max(qty, min_p / rew_u)

        notional = qty * entry_f
        if notional > max_notional + 1e-9:
            qty = max_notional / entry_f
            notional = qty * entry_f
            if min_p > 0 and _profit_usdt(qty, rew_u) + 1e-6 < min_p:
                if lock_tp:
                    logger.warning(
                        "enforce_min_notional: fixed TP — cannot reach min TP profit $%.2f at max notional %.2f",
                        min_p,
                        max_notional,
                    )
                    return None
                need_rew = min_p / max(qty, 1e-18)
                if need_rew > max_rew + 1e-12:
                    logger.warning(
                        "enforce_min_notional: need TP distance %.6f > cap %.6f (risk=%.6f × R_cap=%.2f) — skip",
                        need_rew,
                        max_rew,
                        risk_u,
                        max_r,
                    )
                    return None
                rew_u = need_rew
                if is_short:
                    tp_f = entry_f - rew_u
                else:
                    tp_f = entry_f + rew_u

        notional = qty * entry_f
        if notional + 1e-9 < min_n:
            qty_try = min(max_notional / entry_f, min_n / entry_f)
            qty = max(qty, qty_try)
            notional = qty * entry_f
            if notional + 1e-9 < min_n:
                return None

        if min_p > 0 and _profit_usdt(qty, rew_u) + 1e-6 < min_p:
            logger.warning(
                "enforce_min_notional: cannot reach min TP profit $%.2f (notional=%.2f max=%.2f)",
                min_p,
                notional,
                max_notional,
            )
            return None

        min_rr = float(getattr(settings, "MIN_RR_RATIO", 1.5) or 1.5)
        if rew_u / risk_u + 1e-12 < min_rr:
            logger.warning(
                "enforce_min_notional: R:R %.3f < MIN_RR_RATIO %.2f after adjust — skip",
                rew_u / risk_u,
                min_rr,
            )
            return None

        # Double check that the final notional is strictly within the [min_n, max_notional] bounds
        final_n = qty * entry_f
        if final_n + 1e-9 < min_n or final_n - 1e-9 > max_notional:
            logger.warning(
                "enforce_min_notional: final notional %.2f violates bounds [%.2f, %.2f]",
                final_n,
                min_n,
                max_notional,
            )
            return None

        return qty, tp_f

    def get_atr_stop_loss(self, df, entry_price, side='BUY', multiplier=1.5):
        """ATR-based stop loss. Multiplier=1.5 keeps stops tight enough to pass RR validation.
        Falls back to fixed-% if ATR is NaN, None, or zero."""
        try:
            atr = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
            curr_atr = atr.iloc[-1]
            if curr_atr is None or (hasattr(curr_atr, 'item') and curr_atr != curr_atr) or float(curr_atr) <= 0:
                raise ValueError("ATR is invalid")
            if side == 'BUY':
                return entry_price - (multiplier * curr_atr)
            else:
                return entry_price + (multiplier * curr_atr)
        except Exception:
            fallback_pct = 0.02
            if side == 'BUY':
                return entry_price * (1.0 - fallback_pct)
            else:
                return entry_price * (1.0 + fallback_pct)

    @staticmethod
    def entry_has_distinct_sl_and_tp(side: str, entry: float, stop: float, tp: float) -> bool:
        """
        Open only when both SL and TP are finite, positive, and bracket entry correctly:
        LONG: SL < entry < TP. SHORT: TP < entry < SL.
        """
        try:
            e = float(entry)
            sl = float(stop)
            tgt = float(tp)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(e) and math.isfinite(sl) and math.isfinite(tgt)):
            return False
        if e <= 0 or sl <= 0 or tgt <= 0:
            return False
        eps = max(abs(e) * 1e-10, 1e-12)
        su = (side or "BUY").strip().upper()
        if su in ("BUY", "LONG"):
            return sl <= e - eps and tgt >= e + eps
        if su in ("SELL", "SHORT"):
            return tgt <= e - eps and sl >= e + eps
        return False

    def check_circuit_breakers(self, daily_pnl, balance, peak_balance):
        """balance and peak_balance must be TOTAL EQUITY (cash + positions), not just cash."""
        assert balance >= 0 and peak_balance >= 0, "Equity values must be non-negative"
        if balance == 0:
            # No usable equity (often auth/connectivity issue) - avoid false breaker trigger on 0 <= -0.
            return False, ""
        # 1. Daily loss limit
        daily_loss_limit = float(getattr(settings, "DAILY_LOSS_LIMIT", 0.0) or 0.0)
        if daily_loss_limit > 0:
            if daily_pnl <= -(balance * daily_loss_limit):
                logger.warning("Circuit breaker triggered: Daily PnL %.2f <= limit %.2f", 
                               daily_pnl, -(balance * daily_loss_limit))
                return True, "Daily loss limit exceeded"
        else:
            logger.debug("Daily loss limit disabled (DAILY_LOSS_LIMIT<=0).")

        # 1b. Daily profit lock
        if daily_pnl >= (balance * settings.DAILY_PROFIT_LOCK):
            logger.warning("Circuit breaker triggered: Daily PnL %.2f >= profit lock %.2f", 
                           daily_pnl, (balance * settings.DAILY_PROFIT_LOCK))
            return True, "Daily profit lock reached (locking in gains)"

        # 1c. Max trades per day
        daily_trades = self.db.get_daily_trade_count()
        max_trades_per_day = int(getattr(settings, "MAX_TRADES_PER_DAY", 0) or 0)
        if max_trades_per_day > 0:
            if daily_trades >= max_trades_per_day:
                logger.warning(
                    "Circuit breaker triggered: %d trades today (limit %d)",
                    daily_trades,
                    max_trades_per_day,
                )
                return True, "Max daily trades reached"
        else:
            logger.debug("Daily trade limit disabled (MAX_TRADES_PER_DAY<=0).")

        # 1d. Max unrealized loss check (prevent new trades if any position is >3% down)
        # This is handled in process_signal by checking if RiskManager returns 'triggered'
        # But we need to pass the current positions' unrealized PnL here or check it inside.
        # Since RiskManager doesn't have active_trades, we'll check it in process_signal instead.
        
        # 2. Consecutive loss limit (SESSION BASED)
        if self._session_consecutive_losses >= settings.CONSECUTIVE_LOSS_LIMIT:
            logger.warning("Circuit breaker triggered: %d consecutive losses this session", self._session_consecutive_losses)
            return True, f"Consecutive loss limit ({settings.CONSECUTIVE_LOSS_LIMIT}) reached this session"

        # 3. Drawdown limit — compare total equity against session peak equity
        if peak_balance > 0:
            drawdown = (peak_balance - balance) / peak_balance
            # Add a small sanity check: if equity is literally 0, it's likely a network error, not a drawdown.
            if drawdown >= settings.MAX_DRAWDOWN and balance > 10:
                logger.warning("Circuit breaker triggered: Max drawdown %.2f%% (Peak: %.2f, Current: %.2f)", 
                                drawdown * 100, peak_balance, balance)
                return True, "Max drawdown limit reached"

        return False, ""

    def validate_risk_reward(self, entry, stop, targets):
        risk = abs(entry - stop)
        min_rr = float(settings.MIN_RR_RATIO)
        if getattr(settings, "DISCIPLINE_STRICT", False):
            min_rr *= 1.2
        for target in targets:
            reward = abs(target - entry)
            if reward / risk < min_rr:
                return False
        return True

    def take_profit_reward_ratio(
        self, ai_confidence: float | None, regime: str | None
    ) -> float:
        """
        Reward:risk multiple for the take-profit level (one target).
        Higher AI confidence stretches TP toward TP_REWARD_R_MAX; regime nudges
        (trending = hold for more, ranging / high vol = bank sooner).
        Always clamped to at least MIN_RR_RATIO and at most TP_REWARD_R_CAP.
        """
        lo = float(getattr(settings, "TP_REWARD_R_MIN", settings.MIN_RR_RATIO))
        hi = float(getattr(settings, "TP_REWARD_R_MAX", 2.75))
        if hi < lo:
            lo, hi = hi, lo
        conf = 0.5 if ai_confidence is None else float(ai_confidence)
        conf = max(0.0, min(1.0, conf))
        r = lo + (hi - lo) * conf
        reg = (regime or "").strip().upper()
        if reg == "TRENDING":
            r += float(getattr(settings, "TP_REGIME_TRENDING_BONUS_R", 0.35))
        elif reg == "RANGING":
            r += float(getattr(settings, "TP_REGIME_RANGING_ADJUST_R", -0.2))
        elif reg == "HIGH_VOLATILITY":
            r += float(getattr(settings, "TP_REGIME_HIGH_VOL_ADJUST_R", -0.15))
        if getattr(settings, "DISCIPLINE_STRICT", False):
            r = max(lo, r - 0.22)
        floor = float(settings.MIN_RR_RATIO)
        if getattr(settings, "DISCIPLINE_STRICT", False):
            floor *= 1.2
        cap = float(getattr(settings, "TP_REWARD_R_CAP", 4.0))
        return max(floor, min(cap, r))
