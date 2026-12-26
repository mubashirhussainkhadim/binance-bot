import time
import math
from datetime import datetime
import requests
from binance.exceptions import BinanceAPIException
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)


def _futures_order_log_id(order: dict | None) -> str:
    if not order or order.get("_noop"):
        return "?"
    return str(
        order.get("algoId")
        or order.get("orderId")
        or order.get("clientAlgoId")
        or order.get("clientOrderId")
        or "?"
    )


class OrderManager:
    def __init__(self, exchange) -> None:
        self.exchange = exchange

    def _floor_step(self, value: float, step_size: float) -> float:
        """Floor quantity to exchange step size to avoid oversizing/rejects."""
        if step_size <= 0:
            return float(value)
        return math.floor(float(value) / step_size) * step_size

    def format_quantity(self, symbol: str, quantity: float, current_price: float | None = None, relax_min_notional: bool = False) -> float | None:
        info = self.exchange.get_symbol_info(symbol)
        if not info:
            return None
        lot_size_filter = next(
            f for f in info['filters'] if f['filterType'] in ('LOT_SIZE', 'MARKET_LOT_SIZE')
        )
        min_qty = float(lot_size_filter.get('minQty', 0))
        step_size = float(lot_size_filter['stepSize'])
        qty = self._floor_step(quantity, step_size)

        if not relax_min_notional:
            notional_filter = next((f for f in info['filters'] if f['filterType'] in ('NOTIONAL', 'MIN_NOTIONAL')), None)
            min_notional = float((notional_filter or {}).get('minNotional', 0))
            if min_notional > 0:
                px = current_price
                if px is None:
                    ticker = self.exchange.get_symbol_ticker(symbol)
                    if not ticker:
                        return None
                    px = float(ticker['price'])
                if qty * px < min_notional:
                    return None

        if qty < min_qty:
            return None
        precision = max(0, len(str(step_size).split('.')[-1].rstrip('0')))
        return round(qty, precision)

    @property
    def is_futures(self) -> bool:
        return getattr(self.exchange, "is_futures", False)

    def format_price(self, symbol: str, price: float) -> float | None:
        info = self.exchange.get_symbol_info(symbol)
        if not info:
            return None
        price_filter = next(f for f in info['filters'] if f['filterType'] == 'PRICE_FILTER')
        tick_size = float(price_filter['tickSize'])
        px = self._floor_step(price, tick_size)
        precision = max(0, len(str(tick_size).split('.')[-1].rstrip('0')))
        return round(px, precision)

    def _notify_dashboard(self, msg: str) -> None:
        try:
            requests.post(
                f"http://localhost:{settings.DASHBOARD_PORT}/api/notifications",
                json={"type": "alert", "message": msg, "timestamp": datetime.now().strftime("%H:%M:%S")},
                timeout=5,
            )
        except Exception:
            pass

    def execute_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        current_price: float | None = None,
        position_side: str | None = None,
        futures_leverage: int | None = None,
    ):
        try:
            qty = self.format_quantity(symbol, quantity, current_price=current_price)
            if not qty or qty <= 0:
                # Get the min notional so user knows how much balance they need
                info = self.exchange.get_symbol_info(symbol)
                min_notional = 0
                if info:
                    nf = next((f for f in info['filters'] if f['filterType'] in ('NOTIONAL', 'MIN_NOTIONAL')), None)
                    if nf:
                        min_notional = float(nf.get('minNotional', 0))
                msg = (f"⚠️ {symbol} {side} skipped: order too small. "
                       f"Need ≥${min_notional:.1f} notional — increase balance or RISK_PER_TRADE in settings.")
                logger.warning(msg)
                self._notify_dashboard(msg)
                return None
            if self.is_futures:
                self.exchange.ensure_futures_symbol_config(symbol, leverage=futures_leverage)
                params = dict(
                    symbol=symbol,
                    side=side,
                    type='MARKET',
                    quantity=qty,
                )
                if position_side:
                    params["positionSide"] = position_side
                order = self.exchange.create_futures_order(**params)
            else:
                order = self.exchange.create_order(
                    symbol=symbol,
                    side=side,
                    order_type='MARKET',
                    quantity=qty
                )
            if not order or order.get("_noop"):
                logger.warning("Market %s for %s returned no order (exchange rejected or unavailable).", side, symbol)
                return None
            oid = order.get("orderId") or order.get("clientOrderId") or "?"
            logger.info("Market %s order executed for %s: %s", side, symbol, oid)
            return order
        except BinanceAPIException as e:
            logger.error("Market order failed for %s: %s", symbol, e)
            return None

    def execute_futures_reduce_only(
        self,
        symbol: str,
        side: str,
        quantity: float,
        current_price: float | None = None,
        position_side: str | None = None,
        *,
        close_position: bool = False,
    ):
        """
        Hedge mode: pass ``position_side`` (LONG|SHORT). Tries ``close_position=True`` first;
        if the exchange rejects it (e.g. -4136), falls back to a sized MARKET using live leg qty.
        """
        try:
            if close_position and position_side:
                params = dict(
                    symbol=symbol,
                    side=side,
                    type="MARKET",
                    positionSide=position_side,
                    closePosition="true",
                )
                order = self.exchange.create_futures_order(**params)
                if order and not order.get("_noop"):
                    oid = order.get("orderId") or order.get("clientOrderId") or "?"
                    logger.info("Futures closePosition %s for %s | id=%s", side, symbol, oid)
                    return order
                
                # Binance often rejects MARKET+closePosition (-4136 "Target strategy invalid…").
                # If we get here, either create_futures_order returned None or a _noop.
                logger.info("[%s] closePosition MARKET not accepted or failed — falling back to sized MARKET", symbol)
                live = None
                if hasattr(self.exchange, "get_futures_hedge_position_qty"):
                    live = self.exchange.get_futures_hedge_position_qty(symbol, position_side)
                fallback_qty = float(live) if live is not None and live > 1e-12 else float(quantity)
                if fallback_qty <= 0:
                    logger.warning(
                        "Futures closePosition %s for %s returned no payload and no qty for fallback",
                        side,
                        symbol,
                    )
                    return None
                logger.info(
                    "[%s] closePosition MARKET not accepted — closing with sized MARKET (qty≈%.8f, live=%s)",
                    symbol,
                    fallback_qty,
                    live,
                )
                quantity = fallback_qty

            qty = self.format_quantity(symbol, quantity, current_price=current_price, relax_min_notional=True)
            if not qty or qty <= 0:
                logger.warning(
                    "[%s] reduce-only %s: format_quantity unusable (raw_qty=%s price=%s)",
                    symbol,
                    side,
                    quantity,
                    current_price,
                )
                return None
            params = dict(
                symbol=symbol,
                side=side,
                type='MARKET',
                quantity=qty,
            )
            if position_side:
                params["positionSide"] = position_side
            else:
                params["reduceOnly"] = "true"
            order = self.exchange.create_futures_order(**params)
            if not order and position_side and hasattr(self.exchange, "get_futures_hedge_position_qty"):
                time.sleep(0.22)
                live2 = self.exchange.get_futures_hedge_position_qty(symbol, position_side)
                if live2 is not None and live2 > 1e-12:
                    qty2 = self.format_quantity(symbol, float(live2), current_price=current_price, relax_min_notional=True)
                    if qty2 and qty2 > 0:
                        params["quantity"] = qty2
                        order = self.exchange.create_futures_order(**params)
            if not order:
                for attempt in range(3):
                    time.sleep(0.18 + 0.12 * attempt)
                    live3 = (
                        self.exchange.get_futures_hedge_position_qty(symbol, position_side)
                        if position_side and hasattr(self.exchange, "get_futures_hedge_position_qty")
                        else None
                    )
                    qsrc = float(live3) if live3 is not None and live3 > 1e-12 else float(quantity)
                    if qsrc <= 1e-12:
                        break
                    qty3 = self.format_quantity(symbol, qsrc, current_price=current_price, relax_min_notional=True)
                    if not qty3 or qty3 <= 0:
                        continue
                    params["quantity"] = qty3
                    order = self.exchange.create_futures_order(**params)
                    if order and not order.get("_noop"):
                        break
                logger.warning("Futures reduce-only %s for %s returned no order payload", side, symbol)
                return None
            oid = order.get("orderId") or order.get("clientOrderId") or "?"
            logger.info("Futures reduce-only %s order executed for %s: %s", side, symbol, oid)
            return order
        except BinanceAPIException as e:
            logger.error("Futures reduce-only order failed for %s: %s", symbol, e)
            return None

    def place_futures_stop_market_close(
        self,
        symbol: str,
        *,
        position_side: str,
        stop_price: float,
    ) -> dict | None:
        """
        USD-M hedge: full-leg STOP_MARKET at ``stop_price`` (MARK_PRICE working type).
        LONG -> SELL closes LONG; SHORT -> BUY closes SHORT.
        """
        if not self.is_futures:
            return None
        px = self.format_price(symbol, stop_price)
        if px is None or float(px) <= 0:
            logger.warning("[%s] Exchange SL skipped: invalid stop price from %.8f", symbol, stop_price)
            return None
        ps = (position_side or "LONG").upper()
        exit_side = "SELL" if ps == "LONG" else "BUY"
        try:
            order = self.exchange.create_futures_order(
                symbol=symbol,
                side=exit_side,
                positionSide=ps,
                type="STOP_MARKET",
                stopPrice=float(px),
                closePosition="true",
                workingType="MARK_PRICE",
            )
            if not order or order.get("_noop"):
                return order
            oid = _futures_order_log_id(order)
            logger.info(
                "Futures STOP_MARKET (%s) placed for %s %s @ stop=%s | id=%s",
                exit_side,
                symbol,
                ps,
                px,
                oid,
            )
            return order
        except BinanceAPIException as e:
            logger.error("Futures STOP_MARKET failed for %s: %s", symbol, e)
            return None

    def place_futures_take_profit_market_close(
        self,
        symbol: str,
        *,
        position_side: str,
        stop_price: float,
        quantity: float,
        current_price: float | None = None,
    ) -> dict | None:
        """
        USD-M hedge: TAKE_PROFIT_MARKET at ``stop_price`` (MARK_PRICE working type).

        Uses an explicit ``quantity`` (not ``closePosition``) so it can coexist with
        a STOP_MARKET ``closePosition`` on the same leg — Binance rejects a second
        GTE ``closePosition`` in the same direction (-4130).

        Do not send ``reduceOnly`` here: with ``positionSide`` set, USD-M returns
        -1106 ("Parameter 'reduceonly' sent when not required").
        """
        if not self.is_futures:
            return None
        px = self.format_price(symbol, stop_price)
        if px is None or float(px) <= 0:
            logger.warning("[%s] Exchange TP skipped: invalid TP price from %.8f", symbol, stop_price)
            return None
        qty = self.format_quantity(symbol, float(quantity), current_price=current_price)
        if not qty or qty <= 0:
            logger.warning(
                "[%s] Exchange TP skipped: could not format qty from %.8f",
                symbol,
                quantity,
            )
            return None
        ps = (position_side or "LONG").upper()
        exit_side = "SELL" if ps == "LONG" else "BUY"
        try:
            order = self.exchange.create_futures_order(
                symbol=symbol,
                side=exit_side,
                positionSide=ps,
                type="TAKE_PROFIT_MARKET",
                stopPrice=float(px),
                quantity=qty,
                workingType="MARK_PRICE",
            )
            if not order or order.get("_noop"):
                return order
            oid = _futures_order_log_id(order)
            logger.info(
                "Futures TAKE_PROFIT_MARKET (%s) placed for %s %s @ stop=%s qty=%s | id=%s",
                exit_side,
                symbol,
                ps,
                px,
                qty,
                oid,
            )
            return order
        except BinanceAPIException as e:
            logger.error("Futures TAKE_PROFIT_MARKET failed for %s: %s", symbol, e)
            return None

    def execute_oco_order(self, symbol: str, side: str, quantity: float, target: float, stop: float):
        # Binance OCO: SELL side example: target = limit price, stop = stop price, stop_limit = stop limit price
        try:
            qty = self.format_quantity(symbol, quantity)
            price = self.format_price(symbol, target)
            stop_p = self.format_price(symbol, stop)
            
            # Simple OCO implementation via REST client
            order = self.exchange.create_oco_order(
                symbol=symbol,
                side=side,
                quantity=qty,
                price=str(price),
                stopPrice=str(stop_p),
                stopLimitPrice=str(stop_p),
                stopLimitTimeInForce='GTC'
            )
            logger.info(f"OCO {side} order placed for {symbol}: {order['orderListId']}")
            return order
        except BinanceAPIException as e:
            logger.error(f"OCO order failed: {e}")
            return None

    def poll_order_status(self, symbol: str, order_id: int, timeout: int = 30):
        start_time = time.time()
        while time.time() - start_time < timeout:
            order = self.exchange.get_order_status(symbol, order_id)
            if order and order['status'] == 'FILLED':
                return order
            time.sleep(2)
        return None
