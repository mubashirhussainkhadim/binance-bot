# PeacePanda

Production-oriented Binance trading bot with:
- live WebSocket market feed,
- single-strategy EMA crossover engine,
- AI-assisted trade filtering,
- strict risk controls,
- real-time dashboard,
- and runtime safety degradation.

---

## How It Works

The bot pipeline:

`Market Data (WebSocket + REST refresh) -> Strategy Engine -> AI Filter -> Risk Manager -> Order Execution -> Monitoring/Reporting`

Core flow:
- `DataFeed` streams candles per symbol and refreshes OHLCV snapshots.
- Strategy is fixed to `EMA Crossover` only:
  - `EMA Crossover` for the active trading engine
- AI layer reviews signals (with memory context) and can approve/reject/wait.
- Risk manager validates position size and circuit breakers.
- Orders are executed through Binance with formatting + min-notional checks.
- Portfolio, health, notifications, and dashboard stay in sync continuously.

---

## Safety Features

- Position sizing based on `RISK_PER_TRADE`
- ATR-based stop loss + risk/reward validation
- Take profit and trailing stop logic
- Daily loss limit, max drawdown, consecutive-loss circuit breaker
- Max open trades limit
- Startup safety checklist and live-mode preflight validation
- Open-position recovery on restart
- Partial-fill handling
- Runtime fail-safe mode:
  - auto-switches to watch-only behavior after repeated critical errors

---

## Binance Reliability Controls

- Server time synchronization to prevent timestamp drift issues
- Signed requests with `recvWindow`
- Centralized API wrapper for exchange calls
- Rolling request-weight throttling (rate-limit protection)
- Network backoff and log throttling for noisy failures

---

## AI + RAG Layer (NIM default)

- Default inference uses **NVIDIA NIM** for signal validation, fast checks, and embeddings.
- **Amazon Bedrock** remains available if you switch the provider in config.
- `MarketInsightAI` — sentiment + signal evaluation over the active cloud provider.
- Memory-aware context via `RAGEngine` + `BotMemory`; embeddings follow the active provider.
- Async calls with exponential backoff retries on transient API errors.
- Session self-improvement report generation.

---

## Dashboard + Reporting

- Live health heartbeat (uptime, equity, open trades, latency)
- Pair status grid and signal feed
- Position monitoring
- Risk settings visibility
- Session HTML report generation on shutdown

---

## Project Structure

```text
trading_bot/
├── ai/               # AI insight, memory, RAG
├── backtester/       # Historical strategy backtesting tools
├── config/           # Environment + settings
├── core/             # Exchange, data feed, risk, order, portfolio, health
├── dashboard/        # Frontend assets
├── strategies/       # Strategy implementations
├── utils/            # DB, notifier, reports, logging
├── dashboard_api.py  # Dashboard backend API
└── main.py           # Bot entrypoint
```

---

## Setup

1. Create virtualenv and activate:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r trading_bot/requirements.txt
```

3. Configure environment:
- Edit `trading_bot/config/.env`
- Set API keys and mode (`LIVE` or `TEST`)
- Review risk controls before running live

---

## Run

From project root:

```bash
python run.py
```

This launcher installs requirements, validates environment, starts dashboard API, and starts the trading bot.

---

## Backtesting

```bash
python trading_bot/backtester/engine.py
```

---

## Important Environment Flags

- `TRADING_MODE=LIVE|TEST`
- `WATCH_ONLY=true|false`
- `RISK_PER_TRADE`
- `DAILY_LOSS_LIMIT` (`0` disables the daily loss stop)
- `MAX_TRADES_PER_DAY` (`0` disables the daily trade-count stop)
- `MAX_DRAWDOWN`
- `MAX_OPEN_TRADES`
- `AI_PROVIDER` (`bedrock` or `nim`)
- `BEDROCK_API_KEY` or `bedrock_API_KEY` (required for Bedrock AI)
- `BEDROCK_REGION` (defaults to `eu-north-1`)
- `BEDROCK_BASE_URL` / `BEDROCK_RUNTIME_BASE_URL` (optional overrides)
- `BEDROCK_REASONING_MODEL`, `BEDROCK_FAST_MODEL`, `BEDROCK_EMBEDDING_MODEL`
- `NVIDIA_API_KEY` (only needed if you switch back to NIM)
- `NIM_BASE_URL` / `NIM_API_BASE_URL` (legacy NIM compatibility)
- `NIM_REASONING_MODEL`, `NIM_FAST_MODEL`, `NIM_EMBEDDING_MODEL` (legacy fallback)
- `NIM_TIMEOUT_SECONDS`, `NIM_MAX_RETRIES`, `NIM_RETRY_BACKOFF_MIN`, `NIM_RETRY_BACKOFF_MAX`
- `BINANCE_RATE_LIMIT_WEIGHT_PER_MINUTE`
- `DEGRADE_MAX_CRITICAL_ERRORS`

---

## Disclaimer

This software is provided for educational/research purposes. Live trading carries significant financial risk. Use only with capital you can afford to lose.
