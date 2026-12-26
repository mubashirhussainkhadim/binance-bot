import time
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)

# Known stablecoins / forex / synthetic base assets to exclude from trading
_EXCLUDE_BASES = {
    'USDC', 'BUSD', 'TUSD', 'FDUSD', 'RLUSD', 'USD1', 'USDP',
    'DAI', 'FRAX', 'USDD', 'GUSD', 'EUR', 'GBP', 'AUD', 'BRL',
    'TRY', 'ZAR', 'PLN', 'RON', 'UAH', 'ARB', 'PAXG',   # PAXG=gold token, illiquid
}

class Portfolio:
    def __init__(self, exchange, db) -> None:
        self.exchange        = exchange
        self.db              = db
        self._futures_equity_cache = 0.0
        self._futures_equity_refresh_ts = 0.0
        holdings_value = 0.0
        if self.exchange.is_futures:
            cash = self._get_futures_total_equity()
        else:
            # Calculate TOTAL spot equity on startup (Cash + all holdings)
            # to prevent false drawdown/PnL baseline shifts.
            cash = self.exchange.get_account_balance('USDT')
            try:
                account = self.exchange.client.get_account()
                balances = account.get('balances', [])
                prices = self.exchange.get_all_prices()

                for b in balances:
                    asset = b['asset'].upper()
                    qty   = float(b.get('free', 0)) + float(b.get('locked', 0))
                    if asset in {'USDT', 'USDC', 'BUSD', 'BNB'} or qty <= 0:
                        continue

                    sym = asset + 'USDT'
                    price = prices.get(sym)
                    if price:
                        val = qty * price
                        if val > settings.PORTFOLIO_DUST_THRESHOLD_USDT:  # Ignore dust
                            holdings_value += val
            except Exception as e:
                logger.error(f"Portfolio init balancing failed: {e}")
            
        self.initial_balance = cash + holdings_value
        self.peak_equity     = self.initial_balance
        self._last_spike_log_ts = 0.0
        self._pending_spike_equity = 0.0
        self._pending_spike_count = 0
        self._last_holdings_refresh = 0.0
        self._cached_holdings_value = holdings_value
        label = "Futures equity" if self.exchange.is_futures else "Spot USDT + holdings"
        logger.info(
            "Portfolio initialised. Total Equity: $%.2f (%s: $%.2f, Holdings: $%.2f)",
            self.initial_balance,
            label,
            cash,
            holdings_value,
        )
        if self.initial_balance < 1.0:
            if self.exchange.is_futures:
                logger.warning(
                    "USD-M futures equity reads ~$0. If USDT is on Spot or Funding, "
                    "transfer to the USD-M Futures wallet (Binance → Futures → Transfer). "
                    "If you only trade spot, set MARKET_TYPE=SPOT."
                )
            else:
                logger.warning(
                    "Spot equity reads ~$0. USDT in Funding or USD-M Futures is not counted here; "
                    "move USDT to Spot, or set MARKET_TYPE=FUTURES for perps."
                )

    def get_current_balance(self) -> float:
        """Returns available USDT cash."""
        return self.exchange.get_account_balance('USDT')

    def _get_non_cash_holdings_value(self, ttl_seconds: float | None = None) -> float:
        """
        Mark-to-market non-cash spot holdings from account balances.
        Cached briefly to avoid excessive API load.
        """
        if ttl_seconds is None:
            ttl_seconds = settings.PORTFOLIO_HOLDINGS_TTL_SECONDS
        if self.exchange.is_futures:
            return 0.0
        now = time.time()
        if now - self._last_holdings_refresh < ttl_seconds:
            return self._cached_holdings_value
        try:
            account = self.exchange.client.get_account()
            balances = account.get("balances", [])
            prices = self.exchange.get_all_prices()
            holdings_value = 0.0
            for b in balances:
                asset = b["asset"].upper()
                qty = float(b.get("free", 0)) + float(b.get("locked", 0))
                if asset in {'USDT', 'USDC', 'BUSD', 'BNB'} or qty <= 0:
                    continue
                sym = asset + "USDT"
                px = prices.get(sym)
                if px is None:
                    continue
                value = qty * px
                if value > settings.PORTFOLIO_DUST_THRESHOLD_USDT:
                    holdings_value += value
            self._cached_holdings_value = holdings_value
            self._last_holdings_refresh = now
            return holdings_value
        except Exception:
            return self._cached_holdings_value

    def _futures_equity_on_fetch_failure(self) -> float:
        """When futures_account REST fails or is blocked, avoid flashing $0 in logs/UI."""
        if self._futures_equity_cache > 0:
            return self._futures_equity_cache
        return float(self.exchange.get_account_balance("USDT") or 0.0)

    def _get_futures_total_equity(self) -> float:
        """
        USD-M futures equity (aligned with Binance account fields).
        Caches last good value so a brief REST outage or exchange backoff does not read as $0.
        """
        ttl = float(getattr(settings, "PORTFOLIO_FUTURES_EQUITY_TTL_SECONDS", 60) or 60)
        now = time.time()
        if self._futures_equity_cache > 0 and (now - self._futures_equity_refresh_ts) < ttl:
            return self._futures_equity_cache
        try:
            raw = self.exchange.get_account()
            if not isinstance(raw, dict):
                return self._futures_equity_on_fetch_failure()
            if raw.get("_noop"):
                return self._futures_equity_on_fetch_failure()
            if "totalWalletBalance" not in raw:
                return self._futures_equity_on_fetch_failure()
            wallet = float(raw.get("totalWalletBalance", 0) or 0)
            unreal = float(raw.get("totalUnrealizedProfit", 0) or 0)
            margin = float(raw.get("totalMarginBalance", 0) or 0)
            total = margin if margin > 0 else wallet + unreal
            if total > 0:
                self._futures_equity_cache = total
                self._futures_equity_refresh_ts = now
                return total
            self._futures_equity_cache = max(0.0, total)
            self._futures_equity_refresh_ts = now
            return max(0.0, total)
        except Exception:
            pass
        return self._futures_equity_on_fetch_failure()

    def get_total_equity(self, active_trades: dict | None = None) -> float:
        """
        Total portfolio value = USDT cash + mark-to-market value of open positions.
        Uses bulk ticker fetching to avoid timeouts.
        """
        if self.exchange.is_futures:
            return self._get_futures_total_equity()
        cash = self.get_current_balance()
        holdings_value = self._get_non_cash_holdings_value()
        if not active_trades:
            return cash + holdings_value
            
        position_value = 0.0
        try:
            # Try bulk fetch first (much faster)
            prices = self.exchange.get_all_prices()
            for sym, t in active_trades.items():
                price = prices.get(sym)
                if price is not None:
                    position_value += price * t['qty']
                else:
                    # Fallback for specific symbol
                    try:
                        ticker = self.exchange.client.get_symbol_ticker(symbol=sym)
                        position_value += float(ticker['price']) * t['qty']
                    except:
                        position_value += t['entry'] * t['qty']
        except Exception:
            # Full fallback to entry prices
            for sym, t in active_trades.items():
                position_value += t['entry'] * t['qty']
                
        # Add non-cash holdings seen on account balance (includes manually-held spot assets).
        # Subtract any active-trade notional to avoid obvious double counting where possible.
        active_notional = 0.0
        for t in active_trades.values():
            active_notional += float(t.get("qty", 0)) * float(t.get("entry", 0))
        net_holdings = max(0.0, holdings_value - active_notional)
        return cash + position_value + net_holdings

    def get_max_unrealized_loss_pct(self, active_trades: dict) -> float:
        """Returns the most negative unrealized PnL percentage among open trades (e.g., -0.05 for -5%)."""
        if not active_trades:
            return 0.0
        max_loss = 0.0
        try:
            prices = self.exchange.get_all_prices()
            for sym, t in active_trades.items():
                curr_px = prices.get(sym)
                if curr_px is None:
                    continue
                entry = float(t['entry'])
                side = str(t.get('side', 'BUY')).upper()
                if side == 'BUY':
                    pnl_pct = (curr_px - entry) / entry
                else: # SELL / SHORT
                    pnl_pct = (entry - curr_px) / entry
                if pnl_pct < max_loss:
                    max_loss = pnl_pct
        except Exception as e:
            logger.error("Error calculating max unrealized loss: %s", e)
        return max_loss

    def get_performance_summary(self, active_trades: dict | None = None) -> dict[str, float]:
        equity    = self.get_total_equity(active_trades)
        daily_pnl = self.db.get_daily_pnl()
        total_pnl = equity - self.initial_balance
        
        # Sanity check: don't update peak if equity looks like a glitch (e.g. > 50% jump in 1m)
        if equity > self.peak_equity:
            if self.peak_equity == 0 or equity < self.peak_equity * settings.PORTFOLIO_MAX_SPIKE_FACTOR:
                self.peak_equity = equity
                self._pending_spike_count = 0
                self._pending_spike_equity = 0.0
            else:
                # Accept sustained spikes after repeated confirmations (e.g. real deposit/manual spot buy).
                if abs(equity - self._pending_spike_equity) <= max(1.0, equity * settings.PORTFOLIO_SPIKE_TOLERANCE_PCT):
                    self._pending_spike_count += 1
                else:
                    self._pending_spike_equity = equity
                    self._pending_spike_count = 1
                if self._pending_spike_count >= settings.PORTFOLIO_SPIKE_CONFIRMATIONS:
                    self.peak_equity = equity
                    self._pending_spike_count = 0
                    self._pending_spike_equity = 0.0
                    logger.info("Accepted sustained equity repricing at $%.2f.", equity)
                    return {
                        'current_balance': equity,          # equity, not just cash
                        'daily_pnl':       daily_pnl,
                        'total_pnl':       total_pnl,
                        'peak_balance':    self.peak_equity,
                    }
                now = time.time()
                if now - self._last_spike_log_ts >= 60:
                    self._last_spike_log_ts = now
                    logger.warning(
                        "Ignoring suspicious equity spike: $%.2f (Current Peak: $%.2f)",
                        equity,
                        self.peak_equity,
                    )
        return {
            'current_balance': equity,          # equity, not just cash
            'daily_pnl':       daily_pnl,
            'total_pnl':       total_pnl,
            'peak_balance':    self.peak_equity,
        }
