import time
import threading
import pandas as pd
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)

class DataFeed:
    def __init__(self, exchange):
        self.exchange = exchange
        self.ohlcv_data = {}
        self._data_lock = threading.Lock()  # protects ohlcv_data reads/writes
        self._last_error_log: dict[str, float] = {}
        self._subscribed_symbols: set[str] = set()
        self._current_interval = None
        self._current_callback = None
        self._last_reconnect = 0.0
        self._last_data_ts = time.time()
        self._last_reconnect_attempt = 0.0
        self._reconnect_delay = 2.0
        self._start_watchdog()

    def _start_watchdog(self):
        def _watchdog_loop():
            logger.info("Heartbeat watchdog thread started.")
            while True:
                time.sleep(5)
                # If we have subscribed symbols, check if we have received a stream message in the last 30s
                if self._subscribed_symbols:
                    now = time.time()
                    if now - self._last_data_ts > 30.0:
                        logger.warning("Heartbeat watchdog alert: No stream message received for 30s! Triggering stream reconnect...")
                        self._last_data_ts = now # Avoid rapid repeating triggers
                        self._reconnect_streams()
                        
        threading.Thread(target=_watchdog_loop, daemon=True, name="DataFeedWatchdog").start()

    def _reconnect_streams(self):
        if self.exchange.breaker and getattr(self.exchange.breaker, "state", "CLOSED") == "OPEN":
            logger.warning("WS reconnect bypassed: Circuit breaker is OPEN.")
            return
        if not self._subscribed_symbols or not self._current_interval or not self._current_callback:
            return
        
        now = time.time()
        if now - self._last_reconnect_attempt < self._reconnect_delay:
            logger.warning("WS reconnect throttled: waiting for retry delay of %.1fs...", self._reconnect_delay)
            return
        self._last_reconnect_attempt = now
        
        def _do_reconnect():
            try:
                time.sleep(2) # Give it a moment to clean up
                logger.info("Executing global websocket reconnect (delay was %.1fs)...", self._reconnect_delay)
                self.exchange.reconnect(configure_account=False)
                symbols = list(self._subscribed_symbols)
                self._subscribed_symbols.clear()
                self.start(symbols, self._current_interval, self._current_callback)
            except Exception as e:
                # Exponential backoff
                self._reconnect_delay = min(self._reconnect_delay * 2.0, 60.0)
                logger.error(f"Error during stream reconnect: {e}. Increased delay to {self._reconnect_delay}s")
                # Don't clear _subscribed_symbols on failure — watchdog will retry next cycle
        
        threading.Thread(target=_do_reconnect, daemon=True).start()

    def _update_cache(self, symbol, kline, interval):
        new_row = {
            'timestamp': pd.to_datetime(int(kline['t']), unit='ms'),
            'open': float(kline['o']),
            'high': float(kline['h']),
            'low': float(kline['l']),
            'close': float(kline['c']),
            'volume': float(kline['v']),
        }
        with self._data_lock:
            if symbol not in self.ohlcv_data or len(self.ohlcv_data[symbol]) < 50:
                raw = self.exchange.get_historical_ohlcv(symbol, interval, limit=300)
                if not raw:
                    logger.warning("[%s] Historical OHLCV fetch returned empty data — skipping cache update.", symbol)
                    return None
                self.ohlcv_data[symbol] = self.prepare_df(raw)
            else:
                new_df = pd.DataFrame([new_row]).set_index('timestamp')
                self.ohlcv_data[symbol] = pd.concat([self.ohlcv_data[symbol], new_df]).tail(300)
                self.ohlcv_data[symbol] = self.ohlcv_data[symbol][~self.ohlcv_data[symbol].index.duplicated(keep='last')]
            return self.ohlcv_data[symbol].copy()

    def handle_kline_message(self, msg, callback):
        """
        Callback from WebSocket
        msg format: { 'e': 'kline', 'k': { 's': 'BTCUSDT', 'i': '15m', 'o': '...', 'c': '...', 'x': True (closed) } }
        """
        self._last_data_ts = time.time()
        self._reconnect_delay = 2.0  # Reset backoff delay on successful data message
        if msg.get('e') == 'error':
            err_msg = str(msg.get('m', 'unknown websocket error'))
            err_type = str(msg.get('type', ''))
            now = time.time()
            if now - self._last_error_log.get(err_msg, 0.0) > 5.0:
                logger.error("WebSocket Error: %s (%s)", err_msg, err_type)
                self._last_error_log[err_msg] = now
            
            if "ReadLoopClosed" in err_type or "Read loop has been closed" in err_msg:
                if now - self._last_reconnect > 15.0:
                    self._last_reconnect = now
                    logger.warning("Triggering websocket reconnect due to ReadLoopClosed.")
                    self._reconnect_streams()
            return

        kline = msg.get('k', {})
        # Futures continuous streams can provide symbol in msg["ps"] (pair symbol)
        # instead of kline["s"], so we resolve in a permissive order.
        symbol = (
            kline.get('s')
            or msg.get('s')
            or msg.get('ps')
            or kline.get('ps')
        )
        if not symbol:
            logger.warning("Kline message missing symbol: %s", msg)
            return
        is_closed = kline['x']

        if is_closed:
            logger.info(f"New closed candle for {symbol}")
            df = self._update_cache(symbol, kline, kline['i'])
            callback(symbol, df)

    def prepare_df(self, ohlcv):
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_av', 'trades', 'tb_base_av', 'tb_quote_av', 'ignore'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        return df

    def start(self, symbols, interval, callback):
        self._current_interval = interval
        self._current_callback = callback
        for symbol in symbols:
            if symbol in self._subscribed_symbols:
                continue
            self.exchange.start_ohlcv_stream(
                callback=lambda msg, cb=callback: self.handle_kline_message(msg, cb),
                symbol=symbol,
                interval=interval,
            )
            self._subscribed_symbols.add(symbol)
