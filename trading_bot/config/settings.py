import os
from pathlib import Path
from typing import List, Optional
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Path to the .env file
ENV_PATH = Path(__file__).resolve().parent / ".env"

# Ensure .env is loaded for local process use
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

class BotSettings(BaseSettings):
    """
    Central configuration for the Trading Bot.
    Uses pydantic-settings to load values from environment variables or .env file.
    """
    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding='utf-8',
        extra='ignore'
    )

    # --- BINANCE KEYS ---
    LIVE_API_KEY: str = ""
    LIVE_API_SECRET: str = ""
    TEST_API_KEY: str = ""
    TEST_API_SECRET: str = ""

    # --- CORE ---
    TRADING_MODE: str = "TEST"
    MARKET_TYPE: str = "FUTURES"
    WATCH_ONLY: bool = False
    # When true: smaller positions, tighter min R:R, require MTF for entries, block AI risk HIGH,
    # higher minimum AI confidence for NIM-gated entries, stricter approve streak, no HOLD exploratory NIM.
    DISCIPLINE_STRICT: bool = False

    @field_validator("MARKET_TYPE", mode="before")
    @classmethod
    def _normalize_market_type(cls, v) -> str:
        """
        Accept common .env variants so ``Future`` / ``futures`` map to USD-M perps (FUTURES).
        Internal code compares to exactly ``FUTURES`` or ``SPOT``.
        """
        if v is None:
            return "FUTURES"
        s = str(v).strip().upper()
        if not s:
            return "FUTURES"
        if s in ("FUTURES", "FUTURE", "PERP", "PERPETUAL", "PERPS", "USD-M", "USDM", "UM"):
            return "FUTURES"
        if s in ("SPOT", "SPOT_ONLY"):
            return "SPOT"
        return s

    DASHBOARD_PORT: int = 9900
    DASHBOARD_CONFIRM_POSITION_CLOSE: bool = True
    DEMO_MODE: bool = False
    TESTNET_MODE: bool = False
    
    # --- AI (NIM default; Bedrock fallback supported) ---
    AI_ENABLED: bool = True
    AI_SHADOW_MODE: bool = False
    AI_PROVIDER: str = "nim"
    NVIDIA_API_KEY: str = ""
    BEDROCK_API_KEY: str = ""
    BEDROCK_REGION: str = "eu-north-1"
    BEDROCK_BASE_URL: str = ""
    BEDROCK_RUNTIME_BASE_URL: str = ""
    BEDROCK_REASONING_MODEL: str = "anthropic.claude-opus-4-7"
    BEDROCK_REASONING_FALLBACK_MODELS: str = "openai.gpt-oss-120b,openai.gpt-oss-20b"
    BEDROCK_SIGNAL_EVAL_MODEL: str = ""
    BEDROCK_FAST_MODEL: str = "openai.gpt-oss-20b"
    BEDROCK_EMBEDDING_MODEL: str = "amazon.titan-embed-text-v2:0"
    # Bedrock Titan embeddings are RPM-limited; keep requests spaced out.
    BEDROCK_EMBEDDING_MIN_INTERVAL_SECONDS: float = 1.5
    BEDROCK_USE_FAST_MODEL_FOR_SIGNAL_EVAL: bool = False
    BEDROCK_USE_OPENAI_JSON_RESPONSE_FORMAT: bool = True
    NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NIM_REASONING_MODEL: str = "meta/llama-3.1-8b-instruct"
    NIM_REASONING_FALLBACK_MODELS: str = "meta/llama-3.2-3b-instruct"
    NIM_USE_SINGLE_REASONING_MODEL: bool = True
    NIM_CLUSTER_VOTING: bool = False
    NIM_FAST_MODEL: str = "meta/llama-3.2-3b-instruct"
    NIM_USE_FAST_MODEL_FOR_SIGNAL_EVAL: bool = False
    NIM_SIGNAL_MAX_TOKENS: int = 4096
    NIM_EMBEDDING_MODEL: str = "nvidia/nv-embedqa-e5-v5"
    NIM_EVAL_TIMEOUT_SECONDS: int = 300
    NIM_EXPLORE_ON_HOLD: bool = True
    NIM_EXPLORE_ON_HOLD_MIN_SECONDS: int = 60
    NIM_EXPLORE_BURST_MAX: int = 6
    NIM_EXPLORE_BURST_WINDOW_SECONDS: int = 120
    NIM_GATE_POSITION_REVIEW: bool = True
    NIM_GATE_ENTRIES: bool = True

    # --- RAG / MEMORY ---
    RAG_MAX_TRADE_DOCS: int = 120
    RAG_MAX_AI_DOCS: int = 60
    RAG_MAX_NEW_EMBEDDINGS_PER_REBUILD: int = 20
    
    # --- RATE LIMITS & SAFETY ---
    BINANCE_RATE_LIMIT_WEIGHT_PER_MINUTE: int = 1000
    BINANCE_RATE_LIMIT_SAFETY_MARGIN: int = 100
    DEGRADE_MAX_CRITICAL_ERRORS: int = 5
    DEGRADE_ERROR_WINDOW_SECONDS: int = 180
    PORTFOLIO_MAX_SPIKE_FACTOR: float = 1.5

    # --- TRADING ---
    TRADING_PAIRS: str = "AUTO"
    TIMEFRAME: str = "15m"
    EMA_FAST: int = 9
    EMA_SLOW: int = 21
    RSI_PERIOD: int = 14
    MAX_OPEN_TRADES: int = 3
    ACTIVE_TRADE_AI_INTERVAL_SECONDS: int = 60
    MTF_REQUIRED_FOR_AI: bool = False
    AUTO_DISCOVER_PAIRS: bool = True
    
    # --- PAIR DISCOVERY ---
    MIN_PAIR_VOLUME_USDT: float = 5000000
    MAX_PAIRS: int = 30
    PAIR_REDISCOVER_HOURS: float = 0.25
    
    # --- FUTURES ---
    FUTURES_POSITION_MODE: str = "HEDGE"
    FUTURES_MARGIN_TYPE: str = "CROSS"
    FUTURES_LEVERAGE: int = 20
    # Used when FUTURES_LEVERAGE_RAMP_DISABLED is false, until win-rate / min-closes gate passes.
    FUTURES_LEVERAGE_CONSERVATIVE: int = 5
    FUTURES_LEVERAGE_WIN_RATE_THRESHOLD_PCT: int = 45
    MIN_CLOSED_TRADES_FOR_HIGH_LEVERAGE: int = 5
    # When true, always use FUTURES_LEVERAGE (ignore conservative / win-rate ramp).
    FUTURES_LEVERAGE_RAMP_DISABLED: bool = False
    # USD-M: place Binance STOP_MARKET (closePosition) at SL after each entry; resync when trailing moves SL.
    FUTURES_EXCHANGE_STOP_LOSS: bool = True
    # USD-M: TAKE_PROFIT_MARKET is always placed in the same cycle as STOP_MARKET (fallback TP if stored TP invalid).
    FUTURES_EXCHANGE_TAKE_PROFIT: bool = True
    # If true and FUTURES_POSITION_MODE=HEDGE, do not open new trades unless Binance reports dual-side mode.
    REQUIRE_VERIFIED_FUTURES_HEDGE: bool = True
    # Require finite SL/TP that correctly bracket entry before any new open (LONG/SHORT).
    REQUIRE_SL_TP_BRACKET_BEFORE_OPEN: bool = True

    # --- RISK & CIRCUIT BREAKERS ---
    RISK_PER_TRADE: float = 0.02
    # Fixed order size target (USDT) used as both floor and cap.
    MIN_ORDER_NOTIONAL_USDT: float = 500.0
    # Keep this equal to the minimum when you want every trade to size at 500 USDT.
    MAX_ORDER_NOTIONAL_USDT: float = 500.0
    DAILY_LOSS_LIMIT: float = 0.03
    DAILY_PROFIT_LOCK: float = 0.05
    MAX_DRAWDOWN: float = 0.06
    CONSECUTIVE_LOSS_LIMIT: int = 3
    # Set to 0 to disable the daily trade-count circuit breaker entirely.
    MAX_TRADES_PER_DAY: int = 30
    MIN_RR_RATIO: float = 1.5
    # When true, every new entry uses only FIXED_STOP_LOSS_PCT / FIXED_TAKE_PROFIT_PCT from
    # entry (ATR and TP_REWARD_R_* are ignored). Recovery SL/TP uses the same rule.
    USE_FIXED_SL_TP_PCT: bool = True
    # Fraction of entry price, e.g. 0.02 = 2% stop distance, 0.04 = 4% take-profit distance.
    FIXED_STOP_LOSS_PCT: float = 0.03
    FIXED_TAKE_PROFIT_PCT: float = 0.18
    # Trailing stop is disabled; the bot uses fixed SL/TP only.
    ENABLE_TRAILING_STOP: bool = False
    # Trailing stop configuration kept for reference if re-enabled later.
    TRAIL_START_PCT: float = 0.02  # start trailing after 2% profit
    TRAIL_LOCK_PCT: float = 0.015  # keep stop 1.5% below recent high
    TRAIL_RETRACE_PCT: float = 0.01  # only trail after price gives back 1% from the best move
    TRAIL_BREAKEVEN_PCT: float = 0.01  # move stop to entry after 1% gain to avoid big giveback
    DYNAMIC_TRAIL_BUFFER: bool = False  # enable ATR‑based dynamic buffer for trailing stops

    # Reconciliation settings
    RECONCILIATION_INTERVAL_SEC: int = 60  # how often to run reconciliation loop
    DESYNC_BREAKER_PAUSE_SECONDS: int = 120  # pause new entries after persistent desync
    HEARTBEAT_INTERVAL_SEC: int = 30  # how often to log heartbeat / health status
    DASHBOARD_HEALTH_REFRESH_SEC: int = 60  # minimum time between fresh dashboard account snapshots
    EXCHANGE_TIME_SYNC_INTERVAL_SEC: int = 600  # periodic server time resync to reduce churn
    SL_MONITOR_INTERVAL_SECONDS: int = 10  # stop monitor polling cadence
    PORTFOLIO_FUTURES_EQUITY_TTL_SECONDS: int = 60  # cache futures equity briefly to reduce REST load
    ALL_PRICES_CACHE_TTL_SECONDS: int = 5  # cache bulk tickers briefly to reduce repeated REST calls
    # Minimum expected USDT profit if TP fills (linear approx: |TP−entry|×qty), before fees.
    MIN_TAKE_PROFIT_PROFIT_USDT: float = 20.0
    # Take-profit distance as reward:risk multiple (per trade), from AI confidence and regime.
    TP_REWARD_R_MIN: float = 1.5
    TP_REWARD_R_MAX: float = 2.75
    TP_REWARD_R_CAP: float = 4.0
    TP_REGIME_TRENDING_BONUS_R: float = 0.35
    TP_REGIME_RANGING_ADJUST_R: float = -0.2
    TP_REGIME_HIGH_VOL_ADJUST_R: float = -0.15
    GLOBAL_MAX_UNREALIZED_LOSS_PCT: float = -0.03
    HARD_BLOCK_LOW_VOLUME: bool = False
    # Keep this off by default; ranging markets already get smaller size in RiskManager
    # instead of being fully blocked from entry.
    BLOCK_RANGING_REGIME: bool = False
    MIN_MARKET_CAP: float = 50_000_000.0
    
    # --- INDICATOR THRESHOLDS ---
    VOLUME_HIGH_THRESHOLD: float = 1.5
    VOLUME_LOW_THRESHOLD: float = 0.5
    ADX_STRONG_TREND: float = 25.0
    ADX_TREND_START: float = 20.0
    RSI_BUY_SWEET_SPOT_MIN: float = 40.0
    RSI_BUY_SWEET_SPOT_MAX: float = 70.0
    RSI_SELL_SWEET_SPOT_MIN: float = 75.0
    RSI_SELL_SWEET_SPOT_MAX: float = 100.0
    LONG_ENTRY_RSI_MIN: float = 0.1
    LONG_ENTRY_RSI_MAX: float = 100.0
    LONG_ENTRY_MACD_MIN: float = -99999.0
    SHORT_ENTRY_RSI_MIN: float = 0.1
    SHORT_ENTRY_RSI_MAX: float = 100.0
    SHORT_ENTRY_MACD_MAX: float = 99999.0
    
    # --- COOLDOWNS ---
    SYMBOL_ENTRY_COOLDOWN_MINUTES: int = 30
    SYMBOL_LOSS_COOLDOWN_HOURS: int = 4
    SIGNAL_FLIP_SKIPS_EXIT_COOLDOWN: bool = True
    
    # --- AI CONSISTENCY ---
    AI_BLOCK_LAST_THREE_WAIT_REJECT: bool = True
    AI_CONSISTENCY_HISTORY_LEN: int = 3
    AI_APPROVE_STREAK_REQUIRED: int = 2
    AI_BLOCK_FLIP_FLOP_APPROVE: bool = True

    # --- STRATEGY PARAMETERS ---
    EMA_FILTER: int = 50
    DONCHIAN_PERIOD: int = 20
    VOLUME_FACTOR: float = 1.2
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9
    BB_PERIOD: int = 20
    BB_STD: float = 2.0
    REQUIRE_MACD_CONFIRMATION: bool = False
    REQUIRE_BB_FILTER: bool = False
    EMA_BUY_RSI_MIN: float = 40.0
    EMA_BUY_RSI_MAX: float = 70.0
    EMA_SELL_RSI_MIN: float = 75.0
    EMA_SELL_RSI_MAX: float = 100.0
    RSI_ENTRY_OVERSOLD: float = 42.0
    RSI_EXIT_OVERBOUGHT: float = 62.0

    # --- DB & PATHS ---
    BASE_DIR: Path = BASE_DIR
    
    @property
    def DB_PATH(self) -> Path:
        """Returns separate DB paths for LIVE vs TEST modes to prevent stat contamination."""
        name = "trading_bot_live.db" if self.TRADING_MODE == "LIVE" else "trading_bot_test.db"
        db_path = self.BASE_DIR / "data" / name
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path
    
    # --- PORTFOLIO & SPIKES ---
    PORTFOLIO_DUST_THRESHOLD_USDT: float = 1.0
    PORTFOLIO_HOLDINGS_TTL_SECONDS: float = 300.0
    PORTFOLIO_SPIKE_TOLERANCE_PCT: float = 0.02
    PORTFOLIO_SPIKE_CONFIRMATIONS: int = 3

    # --- AI EMBEDDING TYPES ---
    NIM_EMBED_INPUT_TYPE_PASSAGE: str = "passage"
    NIM_EMBED_INPUT_TYPE_QUERY: str = "query"
    NIM_TIMEOUT_SECONDS: float = 30.0
    NIM_MAX_ACCEPTABLE_LATENCY_SECONDS: float = 180.0

    # --- TELEGRAM (personal chat via @BotFather bot) ---
    TELEGRAM_BOT_TOKEN: Optional[str] = None
    TELEGRAM_CHAT_ID: Optional[str] = None
    TELEGRAM_ENABLED: bool = False
    TELEGRAM_NOTIFY_SIGNALS: bool = True
    TELEGRAM_NOTIFY_TRADES: bool = True
    TELEGRAM_NOTIFY_ALERTS: bool = True
    
    # --- EMAIL (SMTP) ---
    MAIL_ENABLED: bool = True
    MAIL_HOST: str = ""
    MAIL_PORT: int = 465
    MAIL_USERNAME: str = ""
    MAIL_PASSWORD: str = ""
    MAIL_ENCRYPTION: str = "ssl"  # ssl (465) or tls (587)
    MAIL_FROM_ADDRESS: str = ""
    MAIL_FROM_NAME: str = "PeacePanda"
    EMAIL_NOTIFY_RECIPIENTS: str = ""
    EMAIL_NOTIFY_CONFIRMED_SIGNALS: bool = True

    # --- BRANDING ---
    BOT_NAME: str = "PeacePanda"

    # --- UI & LOGGING ---
    DASHBOARD_SHOW_TRADING_MODE_TOGGLE: bool = True
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    @property
    def trading_pairs_list(self) -> List[str]:
        if self.TRADING_PAIRS.upper() == "AUTO":
            return []
        return [p.strip() for p in self.TRADING_PAIRS.split(",") if p.strip()]

    @property
    def email_recipients_list(self) -> List[str]:
        return [p.strip() for p in (self.EMAIL_NOTIFY_RECIPIENTS or "").split(",") if p.strip()]

# Singleton instance
settings = BotSettings()

# Runtime validation to debug persistent AttributeErrors
_core_attrs = ["BB_PERIOD", "EMA_FILTER", "DONCHIAN_PERIOD", "TIMEFRAME", "RSI_PERIOD"]
for attr in _core_attrs:
    if not hasattr(settings, attr):
        from trading_bot.utils.logger import setup_logger
        _l = setup_logger("ConfigAudit")
        _l.error(f"CRITICAL: BotSettings is missing required attribute: {attr}")

def get_binance_api_key():
    """Helper to get the active API key based on trading mode."""
    if settings.TRADING_MODE == "LIVE":
        return settings.LIVE_API_KEY
    return settings.TEST_API_KEY

def get_binance_api_secret():
    """Helper to get the active API secret based on trading mode."""
    if settings.TRADING_MODE == "LIVE":
        return settings.LIVE_API_SECRET
    return settings.TEST_API_SECRET
