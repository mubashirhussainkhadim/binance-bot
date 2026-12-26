import os
import time
# Fix for broken certifi path in venv
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"]
import uuid
import threading
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import socket
import json

_original_getaddrinfo = socket.getaddrinfo
DNS_CACHE_FILE = "/Users/mubashirhussain/Documents/Binance_bot/data/dns_cache.json"

def patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host in ("api.binance.com", "fapi.binance.com"):
        try:
            res = _original_getaddrinfo(host, port, family, type, proto, flags)
            if res:
                try:
                    os.makedirs(os.path.dirname(DNS_CACHE_FILE), exist_ok=True)
                    cache = {}
                    if os.path.exists(DNS_CACHE_FILE):
                        with open(DNS_CACHE_FILE, "r") as f:
                            cache = json.load(f)
                    ips = list(set([r[4][0] for r in res if r[4]]))
                    if ips:
                        cache[host] = ips
                        with open(DNS_CACHE_FILE, "w") as f:
                            json.dump(cache, f)
                except Exception:
                    pass
            return res
        except socket.gaierror as e:
            try:
                if os.path.exists(DNS_CACHE_FILE):
                    with open(DNS_CACHE_FILE, "r") as f:
                        cache = json.load(f)
                    ips = cache.get(host)
                    if ips:
                        logger.warning("[DNS FALLBACK] DNS resolution failed for %s. Using cached IP: %s", host, ips[0])
                        fam = family if family != 0 else socket.AF_INET
                        sock_type = type if type != 0 else socket.SOCK_STREAM
                        sockaddr = (ips[0], port)
                        return [(fam, sock_type, proto, "", sockaddr)]
            except Exception:
                pass
            raise e
    return _original_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = patched_getaddrinfo


class CircuitBreaker:
    def __init__(self, fail_threshold=3, probe_interval=30):
        self.state = "CLOSED"  # CLOSED, OPEN
        self.consecutive_failures = 0
        self.fail_threshold = fail_threshold
        self.probe_interval = probe_interval
        self.last_probe_time = 0.0
        self.consecutive_successes_needed = 2
        self.consecutive_successes = 0
        self.network_status_file = "/Users/mubashirhussain/Documents/Binance_bot/data/network_status.json"

    def record_success(self):
        if self.state == "OPEN":
            self.consecutive_successes += 1
            logger.info("[CIRCUIT BREAKER] Success probe %d/%d", self.consecutive_successes, self.consecutive_successes_needed)
            if self.consecutive_successes >= self.consecutive_successes_needed:
                self.state = "CLOSED"
                self.consecutive_failures = 0
                self.consecutive_successes = 0
                logger.critical("[CIRCUIT BREAKER] Network recovered! Resetting to CLOSED state.")
                self._write_state()
                return True
        else:
            self.consecutive_failures = 0
        return False

    def record_failure(self, error):
        err_str = str(error).lower()
        is_conn_error = any(tok in err_str for tok in ("connection", "nameresolution", "gaierror", "disconnected", "timeout", "unreachable"))
        if is_conn_error or isinstance(error, (socket.gaierror, ConnectionError, socket.timeout)):
            self.consecutive_failures += 1
            logger.warning("[CIRCUIT BREAKER] Failure logged (%d/%d): %s", self.consecutive_failures, self.fail_threshold, error)
            if self.consecutive_failures >= self.fail_threshold and self.state != "OPEN":
                self.state = "OPEN"
                self.consecutive_successes = 0
                self.last_probe_time = time.time()
                logger.critical("[CIRCUIT BREAKER] %d consecutive network failures! Entering OPEN state. Last error: %s", self.consecutive_failures, error)
                self._write_state()
                return True
        return False

    def is_blocked(self) -> bool:
        if self.state == "OPEN":
            now = time.time()
            if now - self.last_probe_time >= self.probe_interval:
                logger.info("[CIRCUIT BREAKER] Probe interval reached: allowing a single probe through...")
                self.last_probe_time = now
                return False  # Allow the probe call through
            return True  # Block all other calls
        return False

    def _write_state(self):
        try:
            os.makedirs(os.path.dirname(self.network_status_file), exist_ok=True)
            with open(self.network_status_file, "w") as f:
                json.dump({"state": self.state}, f)
        except Exception:
            pass


from binance.client import Client
from binance.exceptions import BinanceAPIException
from binance import ThreadedWebsocketManager
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)

# Binance Demo Mode API endpoints (per official docs)
DEMO_REST_URL  = 'https://demo-api.binance.com/api'
DEMO_STREAM_URL = 'wss://demo-stream.binance.com/ws'


def _create_requests_session() -> requests.Session:
    """Create a persistent session with cookies and retry logic."""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=None  # Allows retrying all methods, including POST/DELETE for transient issues
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class Exchange:
    def __init__(self, auto_configure_account: bool = True):
        self.breaker = CircuitBreaker()
        self.consecutive_network_failures = 0
        self.network_circuit_breaker_tripped = False
        self.circuit_breaker_limit = 5
        self.bot_instance = None
        self.auto_configure_account = bool(auto_configure_account)
        self._total_weight_used = 0
        self._last_weight_log = 0.0
        self._twm_started = False
        self._http_session = _create_requests_session()
        self._cookies = {}
        self.reconnect()
        
    def reconnect(self, configure_account: bool | None = None):
        """Re-initializes the client using current settings/keys."""
        from trading_bot.config import settings, get_binance_api_key, get_binance_api_secret

        if configure_account is None:
            configure_account = self.auto_configure_account
        
        api_key = get_binance_api_key()
        api_secret = get_binance_api_secret()
        
        if not api_key or not api_secret:
            logger.warning("Missing Binance API credentials for current mode.")
            return
 
        if settings.DEMO_MODE and settings.TESTNET_MODE:
            logger.warning("Both DEMO_MODE and TESTNET_MODE are enabled; DEMO_MODE will be used for REST endpoint override.")
 
        # ── Point the client at the correct endpoint BEFORE init makes any request ──
        if settings.DEMO_MODE:
            Client.API_URL = DEMO_REST_URL
 
        self.client = Client(
            api_key,
            api_secret,
            testnet=settings.TESTNET_MODE,
            requests_params={
                'verify': True, 
                'cookies': self._http_session.cookies,
                'timeout': 20.0  # Increased timeout from 10s to 20s
            }
        )

        # Force instance-level override AFTER __init__ (python-binance resets it internally)
        if settings.DEMO_MODE:
            self.client.API_URL = DEMO_REST_URL
            logger.info("Exchange: RECONNECTED to Binance DEMO REST endpoint.")
        elif settings.TESTNET_MODE:
            logger.info("Exchange: RECONNECTED to Binance TESTNET endpoint.")
        else:
            logger.info("Exchange: RECONNECTED to Binance LIVE endpoint.")

        self.stop_streams()
        self._build_twm()
        self._symbol_info = {}
        self._all_prices_cache = {}
        self._all_prices_cache_ts = 0.0
        self._last_time_sync = 0.0
        self._error_backoff_until = 0.0
        self._error_backoff_seconds = 8.0
        self._last_error_log = {}
        self._rate_lock = threading.Lock()
        self._rate_events = []
        self._stream_lock = threading.Lock()
        
        # Preserve cookies across reconnects
        for k, v in self._cookies.items():
            self._http_session.cookies.set(k, v)

        self.sync_time()
        if configure_account:
            self.ensure_futures_account_config()

    @property
    def is_futures(self) -> bool:
        return settings.MARKET_TYPE == "FUTURES"

    def _log_throttled(self, key: str, level: str, message: str, *args, cooldown: float = 30.0):
        """Rate-limit repetitive logs for noisy network failures."""
        now = time.time()
        if now - self._last_error_log.get(key, 0.0) < cooldown:
            return
        self._last_error_log[key] = now
        if level == "warning":
            logger.warning(message, *args)
        elif level == "info":
            logger.info(message, *args)
        else:
            logger.error(message, *args)

    def _can_attempt_network(self) -> bool:
        return time.time() >= self._error_backoff_until

    def _record_network_failure(self):
        self._error_backoff_until = time.time() + self._error_backoff_seconds

    def _handle_api_success(self):
        if self.network_circuit_breaker_tripped:
            logger.warning("[CIRCUIT BREAKER] Network connectivity recovered! Resetting circuit breaker.")
            self.network_circuit_breaker_tripped = False
            if self.bot_instance:
                try:
                    self.bot_instance.notifier.alert_custom(
                        "🌐 Connectivity Restored",
                        "Network circuit breaker reset. Live execution has been safely re-enabled."
                    )
                except Exception as e:
                    logger.warning("Failed to send circuit breaker recovery alert: %s", e)
        self.consecutive_network_failures = 0

    def _handle_api_exhausted_failure(self, error):
        self.consecutive_network_failures += 1
        if self.consecutive_network_failures >= self.circuit_breaker_limit and not self.network_circuit_breaker_tripped:
            self.network_circuit_breaker_tripped = True
            logger.critical("[CIRCUIT BREAKER] %d consecutive network/API failures! TRIPPING CIRCUIT BREAKER. Trading paused (WATCH_ONLY mode). Last error: %s", 
                            self.consecutive_network_failures, error)
            if self.bot_instance:
                try:
                    self.bot_instance.notifier.alert_custom(
                        "🛑 Network Circuit Breaker Tripped!",
                        f"Warning: {self.consecutive_network_failures} consecutive network/API failures detected. Trading automatically paused for safety."
                    )
                except Exception as e:
                    logger.warning("Failed to send circuit breaker trip alert: %s", e)

    def _throttle_request(self, weight: int = 1):
        max_weight = max(1, settings.BINANCE_RATE_LIMIT_WEIGHT_PER_MINUTE - settings.BINANCE_RATE_LIMIT_SAFETY_MARGIN)
        while True:
            sleep_for = 0.0
            with self._rate_lock:
                now = time.time()
                self._rate_events = [(ts, w) for ts, w in self._rate_events if now - ts < 60.0]
                used = sum(w for _, w in self._rate_events)
                if used + weight <= max_weight:
                    self._rate_events.append((now, weight))
                    self._total_weight_used += weight
                    
                    # Periodic log of weight consumption
                    if now - self._last_weight_log > 300: # Every 5 mins
                        logger.info("Rate Limiter: Cumulative weight used in last hour: %d", 
                                    sum(w for _, w in self._rate_events))
                        self._last_weight_log = now
                    return
                oldest_ts = self._rate_events[0][0] if self._rate_events else now
                sleep_for = max(0.05, 60.0 - (now - oldest_ts))
            time.sleep(min(sleep_for, 1.0))

    def _api_call(self, fn, *args, weight: int = 1, max_retries: int = 4, **kwargs):
        if self.breaker.is_blocked():
            logger.debug("[CIRCUIT BREAKER] Call blocked (state=OPEN).")
            return None
        if not self._can_attempt_network():
            return None
        self._throttle_request(weight=weight)
        
        last_error = None
        backoffs = [1.0, 3.0, 7.0]
        for attempt in range(max_retries):
            try:
                result = fn(*args, **kwargs)
                self._error_backoff_until = 0.0
                recovered = self.breaker.record_success()
                if recovered and self.bot_instance:
                    try:
                        self.bot_instance.notifier.alert_custom(
                            "🌐 Connectivity Restored",
                            "Network circuit breaker reset. Live execution has been safely re-enabled."
                        )
                    except Exception as ex:
                        logger.warning("Failed to send circuit breaker recovery alert: %s", ex)
                self._handle_api_success()
                return result
            except BinanceAPIException as e:
                last_error = e
                code = getattr(e, "code", None)
                # Benign futures configuration responses (already in desired state).
                if code in (-4059, -4046):
                    self._log_throttled("binance_cfg_noop", "info", "Binance config noop: %s", e, cooldown=30.0)
                    return {"_noop": True, "code": code}
                # Order / state rejects: log but do not enter global REST backoff (would blank
                # balance/equity reads and heartbeats for several seconds on unrelated calls).
                if code in (-4067, -4130, -4136):
                    self._log_throttled(
                        "binance_order_state",
                        "error",
                        "Binance API call failed: %s",
                        e,
                        cooldown=10.0,
                    )
                    return None
                # Retry on transient errors
                if code in (-1003, 429, -1021, -1001):
                    if attempt < max_retries - 1:
                        if code == -1021:
                            # Force the next signed request to refresh against server time.
                            self._last_time_sync = 0.0
                        sleep_time = backoffs[attempt] if attempt < len(backoffs) else 7.0
                        logger.warning("Binance API transient error %s (attempt %d/%d) — retrying in %.1fs...", e, attempt + 1, max_retries, sleep_time)
                        time.sleep(sleep_time)
                        continue
                self._record_network_failure()
                self._handle_api_exhausted_failure(e)
                tripped = self.breaker.record_failure(e)
                if tripped and self.bot_instance:
                    try:
                        self.bot_instance.notifier.alert_custom(
                            "🛑 Network Circuit Breaker Tripped!",
                            "Warning: 3 consecutive network failures detected. Pausing trade execution."
                        )
                    except Exception as ex:
                        logger.warning("Failed to send circuit breaker trip alert: %s", ex)
                if code in (-1003, 429):
                    self._log_throttled("binance_rate_limit", "warning", "Binance rate limit hit: %s", e, cooldown=10.0)
                else:
                    self._log_throttled("binance_api_error", "error", "Binance API call failed: %s", e, cooldown=10.0)
                return None
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    sleep_time = backoffs[attempt] if attempt < len(backoffs) else 7.0
                    logger.warning("Network/API call failed %s (attempt %d/%d) — retrying in %.1fs...", e, attempt + 1, max_retries, sleep_time)
                    time.sleep(sleep_time)
                    continue
                self._record_network_failure()
                self._handle_api_exhausted_failure(e)
                tripped = self.breaker.record_failure(e)
                if tripped and self.bot_instance:
                    try:
                        self.bot_instance.notifier.alert_custom(
                            "🛑 Network Circuit Breaker Tripped!",
                            "Warning: 3 consecutive network failures detected. Pausing trade execution."
                        )
                    except Exception as ex:
                        logger.warning("Failed to send circuit breaker trip alert: %s", ex)
                self._log_throttled("binance_network_error", "error", "Network/API call failed: %s", e, cooldown=10.0)
                return None
        
        return None

    def sync_time(self):
        """Sync local client timestamp offset with Binance server time."""
        if not self._can_attempt_network():
            return
        try:
            payload = self._api_call(self.client.get_server_time, weight=1)
            if not payload:
                return
            server_time = int(payload["serverTime"])
            local_time = int(time.time() * 1000)
            self.client.timestamp_offset = server_time - local_time
            self._last_time_sync = time.time()
            self._error_backoff_until = 0.0
            logger.info("Exchange time synced (offset=%dms).", self.client.timestamp_offset)
        except Exception as e:
            self._record_network_failure()
            self._log_throttled("sync_time_fail", "warning", "Failed to sync exchange time: %s", e, cooldown=20.0)

    def _signed_params(self) -> dict:
        # Periodic resync protects against -1021 timestamp drift.
        sync_interval = float(getattr(settings, "EXCHANGE_TIME_SYNC_INTERVAL_SEC", 600) or 600)
        if time.time() - self._last_time_sync > sync_interval:
            self.sync_time()
        return {"recvWindow": 30000}

    def _build_twm(self):
        """Create a fresh ThreadedWebsocketManager (not yet started)."""
        from trading_bot.config import get_binance_api_key, get_binance_api_secret
        self.twm = ThreadedWebsocketManager(
            api_key=get_binance_api_key(),
            api_secret=get_binance_api_secret(),
            testnet=settings.TESTNET_MODE
        )
        self._twm_started = False

    def get_account_balance(self, asset='USDT'):
        if not self._can_attempt_network():
            return 0.0
        try:
            if self.is_futures:
                balances = self._api_call(self.client.futures_account_balance, weight=5) or []
                for b in balances:
                    if str(b.get("asset", "")).upper() == str(asset).upper():
                        return float(b.get("availableBalance", b.get("balance", 0.0)) or 0.0)
                return 0.0
            balance = self._api_call(self.client.get_asset_balance, asset=asset, **self._signed_params(), weight=5)
            if not balance:
                return 0.0
            return float(balance['free'])
        except Exception as e:
            self._record_network_failure()
            self._log_throttled("balance_error", "error", "Error fetching balance: %s", e, cooldown=20.0)
            return 0.0

    def get_all_prices(self):
        """Fetch all symbol prices in a single API call for bulk operations."""
        if not self._can_attempt_network():
            return {}
        ttl = float(getattr(settings, "ALL_PRICES_CACHE_TTL_SECONDS", 5) or 5)
        now = time.time()
        if self._all_prices_cache and (now - self._all_prices_cache_ts) < ttl:
            return dict(self._all_prices_cache)
        try:
            if self.is_futures:
                tickers = self._api_call(self.client.futures_symbol_ticker, weight=2)
            else:
                tickers = self._api_call(self.client.get_all_tickers, weight=2)
            if not tickers:
                return {}
            prices = {t['symbol']: float(t['price']) for t in tickers}
            self._all_prices_cache = dict(prices)
            self._all_prices_cache_ts = now
            return prices
        except Exception as e:
            self._record_network_failure()
            self._log_throttled("all_tickers_error", "error", "Error fetching all tickers: %s", e, cooldown=20.0)
            return {}

    def get_symbol_info(self, symbol):
        if symbol not in self._symbol_info:
            if self.is_futures:
                exch = self._api_call(self.client.futures_exchange_info, weight=1) or {}
                info = next((s for s in exch.get("symbols", []) if s.get("symbol") == symbol), None)
            else:
                info = self._api_call(self.client.get_symbol_info, symbol, weight=1)
            if info:
                self._symbol_info[symbol] = info
            else:
                return None
        return self._symbol_info[symbol]

    def get_historical_ohlcv(self, symbol, interval, limit=100):
        if self.is_futures:
            candles = self._api_call(self.client.futures_klines, symbol=symbol, interval=interval, limit=limit, weight=2)
        else:
            candles = self._api_call(self.client.get_klines, symbol=symbol, interval=interval, limit=limit, weight=2)
        return candles or []

    def get_futures_hedge_position_qty(self, symbol: str, position_side: str) -> float | None:
        """USD-M hedge mode: abs(positionAmt) for the LONG or SHORT row; 0 if flat. None on API error."""
        if not self.is_futures:
            return None
        try:
            raw = None
            for attempt in range(2):
                raw = self._api_call(
                    self.client.futures_position_information,
                    symbol=symbol,
                    weight=5,
                )
                if raw is not None:
                    break
                if attempt == 0:
                    time.sleep(0.12)
            if raw is None:
                return None

            want = (position_side or "LONG").upper()
            for p in raw:
                if str(p.get("symbol", "")).upper() != symbol.upper():
                    continue
                ps = str(p.get("positionSide", "BOTH")).upper()
                if ps != want:
                    continue
                return abs(float(p.get("positionAmt", 0) or 0))
            return 0.0
        except Exception:
            return None

    def start_ohlcv_stream(self, callback, symbol, interval):
        """Start the TWM only once, then register individual kline sockets."""
        with self._stream_lock:
            if not self._twm_started:
                self.twm.start()
                self._twm_started = True
            if self.is_futures:
                self.twm.start_kline_futures_socket(callback=callback, symbol=symbol, interval=interval)
            else:
                self.twm.start_kline_socket(callback=callback, symbol=symbol, interval=interval)
        logger.info(f"Started WebSocket stream for {symbol} {interval}")

    def stop_streams(self):
        if not hasattr(self, 'twm'):
            return
        try:
            self.twm.stop()
        except Exception as e:
            logger.warning(f"Error stopping streams: {e}")

    def create_order(self, symbol, side, order_type, quantity, price=None, stop_price=None, client_order_id=None):
        params = {
            'symbol': symbol,
            'side': side,
            'type': order_type,
            'quantity': quantity,
            'recvWindow': self._signed_params()["recvWindow"],
            # Helps protect against accidental duplicate submissions on retries.
            'newClientOrderId': client_order_id or f"tb_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        }
        if price:
            params['price'] = price
            params['timeInForce'] = 'GTC'
        if stop_price:
            params['stopPrice'] = stop_price
        if self.is_futures:
            return self._api_call(self.client.futures_create_order, weight=1, **params)
        return self._api_call(self.client.create_order, weight=1, **params)

    def create_futures_order(self, **kwargs):
        return self._api_call(self.client.futures_create_order, weight=1, **kwargs)

    def get_order_status(self, symbol, order_id):
        if self.is_futures:
            return self._api_call(self.client.futures_get_order, symbol=symbol, orderId=order_id, weight=1)
        return self._api_call(self.client.get_order, symbol=symbol, orderId=order_id, **self._signed_params(), weight=1)

    def get_account(self):
        if self.is_futures:
            return self._api_call(self.client.futures_account, weight=5)
        return self._api_call(self.client.get_account, **self._signed_params(), weight=10)

    def get_asset_balance(self, asset):
        if self.is_futures:
            balances = self._api_call(self.client.futures_account_balance, weight=5) or []
            for b in balances:
                if str(b.get("asset", "")).upper() == str(asset).upper():
                    return {"asset": asset, "free": b.get("availableBalance", "0"), "locked": "0"}
            return None
        return self._api_call(self.client.get_asset_balance, asset=asset, **self._signed_params(), weight=5)

    def get_symbol_ticker(self, symbol):
        if self.is_futures:
            return self._api_call(self.client.futures_symbol_ticker, symbol=symbol, weight=1)
        return self._api_call(self.client.get_symbol_ticker, symbol=symbol, weight=1)

    def get_my_trades(self, symbol: str, limit: int = 500, **kwargs):
        """Fetch Spot trade history for a symbol."""
        if self.is_futures:
            return []
        return self._api_call(self.client.get_my_trades, symbol=symbol, limit=limit, weight=10, **kwargs) or []

    def get_futures_trades(self, symbol: str, limit: int = 500, **kwargs):
        """Fetch Futures trade history for a symbol."""
        if not self.is_futures:
            return []
        return self._api_call(self.client.futures_account_trades, symbol=symbol, limit=limit, weight=20, **kwargs) or []

    def get_trade_symbols(self) -> list[str]:
        """
        Discover symbols that have historical trades by checking account balances 
        and recent ticker activity.
        """
        symbols = set()
        try:
            if self.is_futures:
                # For futures, we can check position information or just get all perpetuals
                # but better to check symbols that actually have some history.
                # Unfortunately, there's no "get all traded symbols" endpoint without iterating.
                # We'll use the discovery logic but maybe expand it.
                info = self._api_call(self.client.futures_exchange_info, weight=10)
                if info:
                    symbols.update([s['symbol'] for s in info['symbols'] if s['quoteAsset'] == 'USDT'])
            else:
                account = self.get_account()
                if account:
                    for balance in account.get('balances', []):
                        asset = balance.get('asset')
                        if float(balance.get('free', 0)) > 0 or float(balance.get('locked', 0)) > 0:
                            if asset != 'USDT':
                                symbols.add(f"{asset}USDT")
            
            # Also add symbols already in our database if any
            return list(symbols)
        except Exception as e:
            logger.error(f"Error discovering trade symbols: {e}")
            return []

    def futures_mark_ticker(self, symbol: str):
        if not self.is_futures:
            return None
        return self._api_call(self.client.futures_mark_price, symbol=symbol, weight=1)

    def get_futures_market_snapshot(self, symbol: str, depth: int = 10) -> dict:
        """Return a compact futures market snapshot for the dashboard front view."""
        if not self.is_futures:
            return {}

        sym = str(symbol or "").upper().strip()
        if not sym:
            return {}

        try:
            depth = max(5, min(int(depth or 10), 20))
        except (TypeError, ValueError):
            depth = 10

        def _num(value, default: float = 0.0) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        mark = self._api_call(self.client.futures_mark_price, symbol=sym, weight=1) or {}
        open_interest = self._api_call(self.client.futures_open_interest, symbol=sym, weight=1) or {}
        order_book = self._api_call(self.client.futures_order_book, symbol=sym, limit=depth, weight=2) or {}
        book_ticker = self._api_call(self.client.futures_orderbook_ticker, symbol=sym, weight=1) or {}

        bids = order_book.get("bids") or []
        asks = order_book.get("asks") or []
        best_bid = _num(book_ticker.get("bidPrice") or (bids[0][0] if bids else 0.0))
        best_ask = _num(book_ticker.get("askPrice") or (asks[0][0] if asks else 0.0))

        mark_price = _num(mark.get("markPrice"))
        index_price = _num(mark.get("indexPrice"))
        settle_price = _num(mark.get("estimatedSettlePrice"))
        funding_rate = _num(mark.get("lastFundingRate"))
        next_funding_ms = int(_num(mark.get("nextFundingTime"), 0.0)) or None

        oi_units = _num(open_interest.get("openInterest"))
        oi_notional = oi_units * mark_price if mark_price > 0 else 0.0

        bid_notional = sum(_num(p) * _num(q) for p, q in bids[:depth])
        ask_notional = sum(_num(p) * _num(q) for p, q in asks[:depth])
        denom = bid_notional + ask_notional
        imbalance = ((bid_notional - ask_notional) / denom * 100.0) if denom > 0 else 0.0

        mid = (best_bid + best_ask) / 2.0 if best_bid > 0 and best_ask > 0 else 0.0
        spread_pct = ((best_ask - best_bid) / mid * 100.0) if mid > 0 else 0.0

        return {
            "symbol": sym,
            "market_type": "FUTURES",
            "supported": True,
            "source": "Binance Futures",
            "depth_levels": depth,
            "mark_price": round(mark_price, 8) if mark_price > 0 else None,
            "index_price": round(index_price, 8) if index_price > 0 else None,
            "estimated_settle_price": round(settle_price, 8) if settle_price > 0 else None,
            "last_funding_rate": round(funding_rate, 8),
            "last_funding_rate_pct": round(funding_rate * 100.0, 4),
            "next_funding_time_ms": next_funding_ms,
            "open_interest": round(oi_units, 8),
            "open_interest_notional": round(oi_notional, 4),
            "best_bid_price": round(best_bid, 8) if best_bid > 0 else None,
            "best_ask_price": round(best_ask, 8) if best_ask > 0 else None,
            "bid_qty": _num(book_ticker.get("bidQty")) if book_ticker.get("bidQty") is not None else None,
            "ask_qty": _num(book_ticker.get("askQty")) if book_ticker.get("askQty") is not None else None,
            "spread_pct": round(spread_pct, 4),
            "order_book_imbalance_pct": round(imbalance, 2),
            "bid_notional": round(bid_notional, 4),
            "ask_notional": round(ask_notional, 4),
            "snapshot_ts_ms": int(time.time() * 1000),
        }

    def cancel_open_orders(self, symbol):
        if self.is_futures:
            # Classic working-type orders on the symbol order book
            self._api_call(
                self.client.futures_cancel_all_open_orders,
                symbol=symbol,
                weight=1,
            )
            # STOP_MARKET / TAKE_PROFIT_MARKET go through the algo (conditional) endpoint since
            # python-binance 2025+ routing — must clear these before placing new SL/TP or Binance
            # returns -4130 (GTE closePosition conflict) and TP appears "missing" / duplicates stack.
            self._api_call(
                self.client.futures_cancel_all_open_orders,
                symbol=symbol,
                conditional=True,
                weight=1,
            )
            return
        return self._api_call(self.client.cancel_open_orders, symbol=symbol, **self._signed_params(), weight=1)

    def create_oco_order(self, **kwargs):
        return self._api_call(self.client.create_oco_order, weight=1, **kwargs)

    def get_active_usdt_pairs(
        self,
        min_volume_usdt: float = 5_000_000,
        max_pairs: int = 50,
        exclude_tokens: tuple = ('UP', 'DOWN', 'BULL', 'BEAR', '3L', '3S'),
    ) -> list:
        """
        Fetch ALL active USDT spot pairs from Binance, ranked by 24h quote volume.
        Filters out:
          - Leveraged/derivative tokens (UP/DOWN/BULL/BEAR)
          - Stablecoins and forex base assets (USDC, FDUSD, EUR, etc.)
          - Non-ASCII symbols (e.g. Chinese character tokens)
          - Pairs below min_volume_usdt
          - USD-M: only ``contractType == PERPETUAL`` (excludes TradFi / quarterly, which need extra agreements)
        Returns up to max_pairs symbols.
        """
        # Stablecoins, forex, synthetic assets — never trade these
        _EXCLUDE_BASES = {
            'USDC', 'BUSD', 'TUSD', 'FDUSD', 'RLUSD', 'USD1', 'USDP', 'USDD',
            'DAI', 'FRAX', 'GUSD', 'EUR', 'GBP', 'AUD', 'BRL', 'TRY', 'ZAR',
            'PLN', 'RON', 'UAH', 'PAXG', 'XAUT', 'WBTC',  # gold/wrapped tokens
        }
        try:
            if self.is_futures:
                info = self._api_call(self.client.futures_exchange_info, weight=10)
                raw_tickers = self._api_call(self.client.futures_ticker, weight=40)
            else:
                info = self._api_call(self.client.get_exchange_info, weight=10)
                raw_tickers = self._api_call(self.client.get_ticker, weight=40)
            if not info or not raw_tickers:
                raise RuntimeError("Exchange discovery API unavailable")
            tickers = {t['symbol']: float(t['quoteVolume']) for t in raw_tickers}

            pairs = []
            for s in info['symbols']:
                sym    = s['symbol']
                status = s.get('status', '')
                quote  = s.get('quoteAsset', '')
                base   = s.get('baseAsset', '')

                if status != 'TRADING':
                    continue
                if quote != 'USDT':
                    continue
                # TradFi / structured perps need a separate account agreement (-4411 if unsigned).
                if self.is_futures and s.get("contractType") != "PERPETUAL":
                    continue
                # Skip leveraged/derivative tokens
                if any(tok in base for tok in exclude_tokens):
                    continue
                # Skip stablecoins and forex
                if base.upper() in _EXCLUDE_BASES:
                    continue
                # Skip anything that looks like a stablecoin (USD prefix/suffix)
                b_up = base.upper()
                if b_up.startswith('USD') or b_up.endswith('USD') or b_up.endswith('USDT'):
                    continue
                # Skip non-ASCII symbols AND non-ASCII base assets (Chinese tokens etc.)
                if not sym.isascii() or not base.isascii():
                    continue
                # Skip symbols with numbers embedded in base (e.g. BROCCOLI714, BROCCOLI, QKC)
                # Only allow purely-alphabetic base assets (real coins)
                if not base.isalpha():
                    continue
                vol = tickers.get(sym, 0)
                if vol < min_volume_usdt:
                    continue
                pairs.append((sym, vol))

            pairs.sort(key=lambda x: x[1], reverse=True)
            result = [p[0] for p in pairs[:max_pairs]]
            logger.info("Dynamic pair discovery: %d pairs found (min vol $%.0fM).",
                        len(result), min_volume_usdt / 1e6)
            return result

        except Exception as e:
            logger.error("get_active_usdt_pairs failed: %s. Falling back to defaults.", e)
            return ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT']

    def ensure_futures_symbol_config(self, symbol: str, leverage: int | None = None) -> None:
        if not self.is_futures:
            return
        lev = max(1, int(leverage)) if leverage is not None else max(1, int(settings.FUTURES_LEVERAGE))
        raw_margin = str(settings.FUTURES_MARGIN_TYPE or "CROSS").strip().upper()
        # Binance USD-M expects CROSSED or ISOLATED.
        margin_type = "CROSSED" if raw_margin in {"CROSS", "CROSSED"} else "ISOLATED"
        try:
            self._api_call(
                self.client.futures_change_margin_type,
                symbol=symbol,
                marginType=margin_type,
                weight=1,
            )
        except Exception:
            # Already configured or unsupported on symbol; safe to continue.
            pass
        try:
            self._api_call(
                self.client.futures_change_leverage,
                symbol=symbol,
                leverage=lev,
                weight=1,
            )
        except Exception:
            pass

    def ensure_futures_account_config(self) -> None:
        if not self.is_futures:
            return
        dual_side = settings.FUTURES_POSITION_MODE == "HEDGE"
        try:
            open_orders = self._has_futures_open_orders()
            if open_orders is None:
                logger.info("Skipping futures position-mode sync because open orders could not be verified safely.")
                return
            if open_orders:
                logger.info("Skipping futures position-mode sync while open orders are active.")
                return
            current = self.get_futures_dual_side_mode()
            if current is None:
                logger.info("Skipping futures position-mode sync because current mode could not be read safely.")
                return
            if current == dual_side:
                return
            self._api_call(
                self.client.futures_change_position_mode,
                dualSidePosition="true" if dual_side else "false",
                weight=1,
            )
        except Exception:
            # Already in desired mode or unsupported by account permissions.
            pass

    def _has_futures_open_orders(self) -> bool | None:
        if not self.is_futures:
            return False
        try:
            raw = self._api_call(self.client.futures_get_open_orders, weight=5)
        except Exception as exc:
            logger.debug("Could not verify futures open orders: %s", exc)
            return None
        if raw is None:
            return None
        if isinstance(raw, list):
            return len(raw) > 0
        return bool(raw)

    def get_futures_dual_side_mode(self) -> bool | None:
        """
        True = hedge (dual-side), False = one-way, None = could not read.
        Used so the bot does not open positionSide orders unless the account matches HEDGE.
        """
        if not self.is_futures:
            return None
        raw = self._api_call(self.client.futures_get_position_mode, weight=30)
        if not raw:
            return None
        v = raw.get("dualSidePosition")
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        try:
            return bool(int(v))
        except (TypeError, ValueError):
            return None

    # ── Cookie Management ─────────────────────────────────────────────────────
    def get_cookies(self) -> dict:
        """Return a copy of current session cookies."""
        return dict(self._http_session.cookies)

    def set_cookie(self, key: str, value: str, **kwargs) -> None:
        """Set a cookie in the session and persist it."""
        self._http_session.cookies.set(key, value, **kwargs)
        self._cookies[key] = value

    def clear_cookies(self) -> None:
        """Clear all cookies from session and memory."""
        self._http_session.cookies.clear()
        self._cookies.clear()
        logger.info("Session cookies cleared.")

    @property
    def http_session(self) -> requests.Session:
        """Access the underlying requests session for custom requests."""
        return self._http_session
