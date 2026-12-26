"""
BotMemory — Episodic Memory for the Trading Bot.

Stores trade events, AI decisions, and market contexts in SQLite.
Used by the RAG engine to retrieve semantically similar past experiences
and inject them into AI prompts to improve decision quality.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger("BotMemory")

_MEMORY_DB_PATH = settings.BASE_DIR / "data" / "bot_memory.db"


class BotMemory:
    """
    Thread-safe episodic memory store.

    Stores:
    - Trade outcomes  (symbol, strategy, regime, PnL, AI decision)
    - AI evaluations  (approve/reject/wait decisions with context)
    - Market episodes (regime + indicator snapshots)

    Provides similarity-based retrieval via the RAG engine.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = str(db_path or _MEMORY_DB_PATH)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        logger.info("BotMemory initialised → %s", self._db_path)

    # ── Schema ───────────────────────────────────────────────────────────────

    def _create_tables(self):
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript("""
                CREATE TABLE IF NOT EXISTS trade_memory (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol      TEXT    NOT NULL,
                    side        TEXT    NOT NULL,
                    strategy    TEXT,
                    regime      TEXT,
                    rsi         REAL,
                    ema_trend   TEXT,
                    vol_profile TEXT,
                    ai_decision TEXT,
                    ai_conf     REAL,
                    ai_quality  TEXT,
                    ai_confidence_adjustment INTEGER,
                    ai_risk_level TEXT,
                    adx         REAL,
                    mfi         REAL,
                    macd        REAL,
                    atr         REAL,
                    entry_price REAL,
                    exit_price  REAL,
                    pnl         REAL,
                    pnl_pct     REAL,
                    outcome     TEXT,          -- WIN / LOSS / OPEN
                    context_text TEXT,         -- human-readable summary for embedding
                    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS ai_memory (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol      TEXT    NOT NULL,
                    signal      TEXT,
                    strategy    TEXT,
                    regime      TEXT,
                    rsi         REAL,
                    ema_trend   TEXT,
                    vol_profile TEXT,
                    decision    TEXT,
                    confidence  REAL,
                    quality     TEXT,
                    confidence_adjustment INTEGER,
                    reason      TEXT,
                    context     TEXT,
                    context_text TEXT,
                    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS coin_profiles (
                    symbol                  TEXT    PRIMARY KEY,
                    total_trades            INTEGER DEFAULT 0,
                    wins                    INTEGER DEFAULT 0,
                    losses                  INTEGER DEFAULT 0,
                    win_rate                REAL    DEFAULT 0.0,
                    total_pnl               REAL    DEFAULT 0.0,
                    avg_pnl                 REAL    DEFAULT 0.0,
                    avg_win                 REAL    DEFAULT 0.0,
                    avg_loss                REAL    DEFAULT 0.0,
                    best_strategy           TEXT    DEFAULT '',
                    best_regime             TEXT    DEFAULT '',
                    avg_rsi_at_entry        REAL    DEFAULT 50.0,
                    avg_vol_profile_score   REAL    DEFAULT 0.0,
                    trending_wr             REAL    DEFAULT 0.0,
                    ranging_wr              REAL    DEFAULT 0.0,
                    high_vol_wr             REAL    DEFAULT 0.0,
                    consecutive_wins        INTEGER DEFAULT 0,
                    consecutive_losses      INTEGER DEFAULT 0,
                    max_consecutive_wins    INTEGER DEFAULT 0,
                    max_consecutive_losses  INTEGER DEFAULT 0,
                    personality             TEXT    DEFAULT 'unknown',
                    trade_notes             TEXT    DEFAULT '',
                    last_trade_ts           DATETIME,
                    created_at              DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at              DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_table TEXT   NOT NULL,  -- trade_memory / ai_memory
                    source_id   INTEGER NOT NULL,
                    provider    TEXT    NOT NULL DEFAULT '',
                    model       TEXT    NOT NULL DEFAULT '',
                    embedding   TEXT    NOT NULL,  -- JSON array of floats
                    UNIQUE(source_table, source_id)
                );

                CREATE INDEX IF NOT EXISTS idx_trade_sym  ON trade_memory (symbol);
                CREATE INDEX IF NOT EXISTS idx_trade_out  ON trade_memory (outcome);
                CREATE INDEX IF NOT EXISTS idx_ai_sym     ON ai_memory    (symbol);
                CREATE INDEX IF NOT EXISTS idx_ai_dec     ON ai_memory    (decision);
            """)
            self._conn.commit()

            # Migration: Ensure ai_memory has quality and confidence_adjustment columns
            try:
                cur.execute("PRAGMA table_info(ai_memory)")
                columns = [row[1] for row in cur.fetchall()]
                if columns:
                    if "quality" not in columns:
                        logger.info("Migrating ai_memory: adding 'quality' column")
                        cur.execute("ALTER TABLE ai_memory ADD COLUMN quality TEXT")
                    if "confidence_adjustment" not in columns:
                        logger.info("Migrating ai_memory: adding 'confidence_adjustment' column")
                        cur.execute("ALTER TABLE ai_memory ADD COLUMN confidence_adjustment INTEGER")
            except Exception as e:
                logger.warning("ai_memory migration skipped: %s", e)

            # Migration: Ensure trade_memory has AI-related columns
            try:
                cur.execute("PRAGMA table_info(trade_memory)")
                trade_columns = [row[1] for row in cur.fetchall()]
                if trade_columns:
                    missing_trade_cols = {
                        "ai_quality": "TEXT",
                        "ai_confidence_adjustment": "INTEGER",
                        "ai_risk_level": "TEXT",
                        "adx": "REAL",
                        "mfi": "REAL",
                        "macd": "REAL",
                        "atr": "REAL"
                    }
                    for col, col_type in missing_trade_cols.items():
                        if col not in trade_columns:
                            logger.info("Migrating trade_memory: adding '%s' column", col)
                            cur.execute(f"ALTER TABLE trade_memory ADD COLUMN {col} {col_type}")
                self._conn.commit()
            except Exception as e:
                logger.warning("trade_memory migration skipped: %s", e)

            # Migration: Add embedding provider/model metadata for cache isolation.
            try:
                cur.execute("PRAGMA table_info(memory_embeddings)")
                embedding_columns = [row[1] for row in cur.fetchall()]
                if embedding_columns:
                    if "provider" not in embedding_columns:
                        logger.info("Migrating memory_embeddings: adding 'provider' column")
                        cur.execute("ALTER TABLE memory_embeddings ADD COLUMN provider TEXT NOT NULL DEFAULT ''")
                    if "model" not in embedding_columns:
                        logger.info("Migrating memory_embeddings: adding 'model' column")
                        cur.execute("ALTER TABLE memory_embeddings ADD COLUMN model TEXT NOT NULL DEFAULT ''")
                    self._conn.commit()
            except Exception as e:
                logger.warning("memory_embeddings migration skipped: %s", e)

    # ── Write helpers ─────────────────────────────────────────────────────────

    def record_trade_open(
        self,
        symbol: str,
        side: str,
        strategy: str,
        regime: str,
        rsi: float,
        ema_trend: str,
        vol_profile: str,
        ai_decision: str,
        ai_conf: float,
        entry_price: float,
        ai_quality: str = "MEDIUM",
        ai_confidence_adjustment: int = 0,
        ai_risk_level: str = "MEDIUM",
        adx: float = 0.0,
        mfi: float = 50.0,
        macd: float = 0.0,
        atr: float = 0.0,
    ) -> int:
        """Call when a trade is opened. Returns the memory row ID."""
        logger.info("[VERSION] BotMemory.record_trade_open v1.1 called for %s", symbol)
        ctx = (
            f"Opened {side} on {symbol}. Strategy={strategy}, Regime={regime}, "
            f"RSI={rsi:.1f}, EMA={ema_trend}, Vol={vol_profile}, "
            f"AI={ai_decision}(q={ai_quality}, adj={ai_confidence_adjustment:+d}, "
            f"risk={ai_risk_level}, conf={ai_conf:.2f}), Entry={entry_price:.6f}. "
            f"Indicators: ADX={adx:.1f}, MFI={mfi:.1f}, MACD={macd:.4f}, ATR={atr:.4f}."
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO trade_memory
                   (symbol, side, strategy, regime, rsi, ema_trend, vol_profile,
                    ai_decision, ai_conf, ai_quality, ai_confidence_adjustment,
                    ai_risk_level, adx, mfi, macd, atr, entry_price, outcome, context_text)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'OPEN',?)""",
                (symbol, side, strategy, regime, rsi, ema_trend, vol_profile,
                 ai_decision, ai_conf, ai_quality, ai_confidence_adjustment,
                 ai_risk_level, adx, mfi, macd, atr, entry_price, ctx),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        logger.debug("Memory: trade_open recorded id=%d for %s", row_id, symbol)
        return row_id

    def record_trade_close(
        self,
        memory_id: int,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
    ):
        """Update a previously recorded trade with its outcome."""
        outcome = "WIN" if pnl >= 0 else "LOSS"
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT context_text FROM trade_memory WHERE id=?", (memory_id,))
            row = cur.fetchone()
            old_ctx = row["context_text"] if row else ""
            new_ctx = (
                old_ctx.rstrip(".")
                + f". Closed at {exit_price:.6f}. PnL=${pnl:.2f} ({pnl_pct:.2f}%). Outcome={outcome}."
            )
            cur.execute(
                """UPDATE trade_memory
                   SET exit_price=?, pnl=?, pnl_pct=?, outcome=?, context_text=?
                   WHERE id=?""",
                (exit_price, pnl, pnl_pct, outcome, new_ctx, memory_id),
            )
            self._conn.commit()
        logger.debug("Memory: trade_close updated id=%d outcome=%s", memory_id, outcome)

    def record_ai_decision(
        self,
        symbol: str,
        signal: str,
        strategy: str,
        regime: str,
        rsi: float,
        ema_trend: str,
        vol_profile: str,
        decision: str,
        confidence: float,
        reason: str,
        context: str = "",
        quality: str = "MEDIUM",
        confidence_adjustment: int = 0
    ) -> int:
        """Record every AI evaluate_signal call for future retrieval."""
        ctx = (
            f"AI {decision} (quality={quality}, adj={confidence_adjustment:+d}) for {symbol} {signal}. "
            f"Strategy={strategy}, Regime={regime}, RSI={rsi:.1f}, EMA={ema_trend}, "
            f"Vol={vol_profile}, Conf={confidence:.2f}. Reason: {reason}"
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO ai_memory
                   (symbol, signal, strategy, regime, rsi, ema_trend, vol_profile,
                    decision, confidence, quality, confidence_adjustment, reason, context, context_text)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (symbol, signal, strategy, regime, rsi, ema_trend, vol_profile,
                 decision, confidence, quality, confidence_adjustment, reason, context, ctx),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return row_id

    def store_embedding(
        self,
        source_table: str,
        source_id: int,
        embedding: list[float],
        provider: str = "",
        model: str = "",
    ):
        """Persist an embedding vector alongside its source row."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT OR REPLACE INTO memory_embeddings (source_table, source_id, provider, model, embedding)
                   VALUES (?,?,?,?,?)""",
                (source_table, source_id, provider, model, json.dumps(embedding)),
            )
            self._conn.commit()

    # ── Read helpers ──────────────────────────────────────────────────────────

    def get_recent_trades(self, limit: int = 20) -> list[dict]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """SELECT * FROM trade_memory ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_trade_history_for_symbol(self, symbol: str, limit: int = 5) -> list[dict]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """SELECT * FROM trade_memory WHERE symbol=? AND outcome != 'OPEN'
                   ORDER BY timestamp DESC LIMIT ?""",
                (symbol, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_recent_ai_decisions(self, limit: int = 50) -> list[dict]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """SELECT * FROM ai_memory ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def analyze_nim_accuracy(self) -> dict:
        """Analyze AI decision accuracy vs actual trade outcomes for feedback loop."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                SELECT 
                    a.decision,
                    a.confidence,
                    t.outcome,
                    t.pnl_pct
                FROM ai_memory a
                JOIN trade_memory t ON a.symbol = t.symbol 
                    AND a.timestamp < t.timestamp
                    AND a.timestamp > datetime(t.timestamp, '-1 hour')
                WHERE t.outcome IN ('WIN', 'LOSS')
                ORDER BY a.timestamp DESC
                LIMIT 100
            """)
            rows = cur.fetchall()
            
        if not rows:
            return {"status": "insufficient_data", "sample_size": 0}
        
        decisions = {}
        for row in rows:
            dec = row["decision"]
            if dec not in decisions:
                decisions[dec] = {"total": 0, "wins": 0, "avg_pnl": 0, "pnl_sum": 0}
            decisions[dec]["total"] += 1
            decisions[dec]["pnl_sum"] += row["pnl_pct"] or 0
            if row["outcome"] == "WIN":
                decisions[dec]["wins"] += 1
        
        for dec in decisions:
            total = decisions[dec]["total"]
            decisions[dec]["win_rate"] = decisions[dec]["wins"] / total if total > 0 else 0
            decisions[dec]["avg_pnl"] = decisions[dec]["pnl_sum"] / total if total > 0 else 0
        
        return {
            "status": "ok",
            "sample_size": len(rows),
            "by_decision": decisions,
        }

    def get_all_embeddings(self) -> list[dict]:
        """Return all stored embeddings with their source context text."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                SELECT e.source_table, e.source_id, e.provider, e.model, e.embedding,
                       CASE e.source_table
                           WHEN 'trade_memory' THEN t.symbol
                           WHEN 'ai_memory'    THEN a.symbol
                           ELSE ''
                       END AS symbol,
                       CASE e.source_table
                           WHEN 'trade_memory' THEN t.outcome
                           ELSE ''
                       END AS outcome,
                       CASE e.source_table
                           WHEN 'trade_memory' THEN t.pnl
                           ELSE NULL
                       END AS pnl,
                       CASE e.source_table
                           WHEN 'ai_memory' THEN a.decision
                           ELSE ''
                       END AS decision,
                       CASE e.source_table
                           WHEN 'trade_memory' THEN t.context_text
                           WHEN 'ai_memory'    THEN a.context_text
                           ELSE ''
                       END AS context_text
                FROM memory_embeddings e
                LEFT JOIN trade_memory t ON e.source_table='trade_memory' AND e.source_id=t.id
                LEFT JOIN ai_memory    a ON e.source_table='ai_memory'    AND e.source_id=a.id
            """)
            rows = []
            for r in cur.fetchall():
                rows.append({
                    "source_table": r["source_table"],
                    "source_id":    r["source_id"],
                    "provider":     r["provider"] or "",
                    "model":        r["model"] or "",
                    "embedding":    json.loads(r["embedding"]),
                    "symbol":       r["symbol"] or "",
                    "outcome":      r["outcome"] or "",
                    "pnl":          r["pnl"],
                    "decision":     r["decision"] or "",
                    "context_text": r["context_text"] or "",
                })
            return rows

    def get_performance_summary(self) -> dict:
        """Aggregate stats from memory for dashboard / AI context."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                SELECT
                    COUNT(*)                                       AS total,
                    SUM(CASE WHEN outcome='WIN'  THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN outcome='LOSS' THEN 1 ELSE 0 END) AS losses,
                    ROUND(SUM(CASE WHEN pnl IS NOT NULL THEN pnl ELSE 0 END), 2) AS total_pnl,
                    ROUND(AVG(CASE WHEN outcome='WIN'  THEN pnl ELSE NULL END), 2) AS avg_win,
                    ROUND(AVG(CASE WHEN outcome='LOSS' THEN pnl ELSE NULL END), 2) AS avg_loss
                FROM trade_memory
                WHERE outcome IN ('WIN','LOSS')
            """)
            r = cur.fetchone()
            total  = r["total"]  or 0
            wins   = r["wins"]   or 0
            losses = r["losses"] or 0
            return {
                "total_closed": total,
                "wins":         wins,
                "losses":       losses,
                "win_rate":     round(wins / total * 100, 1) if total else 0.0,
                "total_pnl":    r["total_pnl"]  or 0.0,
                "avg_win":      r["avg_win"]    or 0.0,
                "avg_loss":     r["avg_loss"]   or 0.0,
            }

    def cleanup_old_data(self, days: int = 30):
        """Purge trade and AI records older than N days."""
        with self._lock:
            cur = self._conn.cursor()
            # 1. Clean trade_memory
            cur.execute("DELETE FROM trade_memory WHERE timestamp < datetime('now', ?)", (f'-{days} days',))
            # 2. Clean ai_memory
            cur.execute("DELETE FROM ai_memory WHERE timestamp < datetime('now', ?)", (f'-{days} days',))
            # 3. Clean orphaned embeddings
            cur.execute("""
                DELETE FROM memory_embeddings 
                WHERE (source_table='trade_memory' AND source_id NOT IN (SELECT id FROM trade_memory))
                   OR (source_table='ai_memory'    AND source_id NOT IN (SELECT id FROM ai_memory))
            """)
            self._conn.commit()
            cur.execute("VACUUM")
            self._conn.commit()
        logger.info("BotMemory: cleaned records older than %d days.", days)

    def cap_ai_memory(self, max_rows: int = 10000):
        """Ensure ai_memory table does not grow unboundedly."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT COUNT(*) FROM ai_memory")
            count = cur.fetchone()[0]
            if count > max_rows:
                to_delete = count - max_rows
                cur.execute("""
                    DELETE FROM ai_memory WHERE id IN (
                        SELECT id FROM ai_memory ORDER BY timestamp ASC LIMIT ?
                    )
                """, (to_delete,))
                self._conn.commit()
                logger.info("BotMemory: capped ai_memory (deleted %d old records).", to_delete)

    # ── Coin Profiles ─────────────────────────────────────────────────────────

    def update_coin_profile(self, symbol: str, trade_data: dict) -> None:
        """
        Update or create a coin's personality profile after a trade closes.
        Tracks win rate, preferred regime/strategy, volatility behavior,
        consecutive streaks, and generates a personality classification.
        """
        pnl = float(trade_data.get("pnl", 0) or 0)
        pnl_pct = float(trade_data.get("pnl_pct", 0) or 0)
        outcome = "WIN" if pnl >= 0 else "LOSS"
        strategy = str(trade_data.get("strategy", "UNKNOWN") or "UNKNOWN")
        regime = str(trade_data.get("regime", "UNKNOWN") or "UNKNOWN")
        rsi = float(trade_data.get("rsi", 50) or 50)
        vol_profile = str(trade_data.get("vol_profile", "NORMAL") or "NORMAL")
        vol_score_map = {"HIGH": 1.0, "NORMAL": 0.0, "LOW": -1.0}

        with self._lock:
            cur = self._conn.cursor()

            # Load existing profile
            cur.execute("SELECT * FROM coin_profiles WHERE symbol=?", (symbol,))
            existing = cur.fetchone()

            if existing:
                total = int(existing["total_trades"]) + 1
                wins = int(existing["wins"]) + (1 if outcome == "WIN" else 0)
                losses = int(existing["losses"]) + (1 if outcome == "LOSS" else 0)
                total_pnl = float(existing["total_pnl"]) + pnl
                avg_pnl = total_pnl / total if total > 0 else 0.0
                win_rate = wins / total * 100 if total > 0 else 0.0

                # Consecutive streaks
                if outcome == "WIN":
                    consec_wins = int(existing["consecutive_wins"]) + 1
                    consec_losses = 0
                    max_wins = max(int(existing["max_consecutive_wins"]), consec_wins)
                else:
                    consec_losses = int(existing["consecutive_losses"]) + 1
                    consec_wins = 0
                    max_losses = max(int(existing["max_consecutive_losses"]), consec_losses)

                # Regime-specific win rates (exponential moving average)
                alpha = 0.3
                trending_wr = float(existing["trending_wr"])
                ranging_wr = float(existing["ranging_wr"])
                high_vol_wr = float(existing["high_vol_wr"])

                if regime == "TRENDING":
                    trending_wr = trending_wr * (1 - alpha) + (100 if outcome == "WIN" else 0) * alpha
                if regime == "RANGING":
                    ranging_wr = trending_wr * (1 - alpha) + (100 if outcome == "WIN" else 0) * alpha
                if regime == "HIGH_VOLATILITY":
                    high_vol_wr = high_vol_wr * (1 - alpha) + (100 if outcome == "WIN" else 0) * alpha

                # Average RSI at entry (exponential moving average)
                avg_rsi = float(existing["avg_rsi_at_entry"]) * 0.9 + rsi * 0.1

                # Volatility profile score: 1=HIGH, 0=NORMAL, -1=LOW
                vol_score_map = {"HIGH": 1.0, "NORMAL": 0.0, "LOW": -1.0}
                vol_score = vol_score_map.get(vol_profile, 0.0)
                avg_vol = float(existing["avg_vol_profile_score"]) * 0.9 + vol_score * 0.1

                # Determine best strategy and regime for this coin
                cur.execute("""
                    SELECT strategy, COUNT(*) as cnt,
                           SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END) as w
                    FROM trade_memory WHERE symbol=? AND outcome IN ('WIN','LOSS')
                    GROUP BY strategy ORDER BY cnt DESC
                """, (symbol,))
                strat_rows = cur.fetchall()
                best_strat = existing["best_strategy"]
                if strat_rows:
                    best_strat = max(strat_rows, key=lambda r: r["w"] / r["cnt"] if r["cnt"] > 0 else 0)["strategy"]

                cur.execute("""
                    SELECT regime, COUNT(*) as cnt,
                           SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END) as w
                    FROM trade_memory WHERE symbol=? AND outcome IN ('WIN','LOSS')
                    GROUP BY regime ORDER BY cnt DESC
                """, (symbol,))
                regime_rows = cur.fetchall()
                best_reg = existing["best_regime"]
                if regime_rows:
                    best_reg = max(regime_rows, key=lambda r: r["w"] / r["cnt"] if r["cnt"] > 0 else 0)["regime"]

                # Personality classification
                personality = self._classify_personality(
                    win_rate, avg_pnl, trending_wr, ranging_wr, high_vol_wr,
                    avg_rsi, avg_vol, total
                )

                # Trade notes
                notes = self._generate_trade_notes(
                    symbol, win_rate, total_pnl, best_strat, best_reg,
                    personality, consec_wins, consec_losses
                )

                cur.execute("""
                    UPDATE coin_profiles SET
                        total_trades=?, wins=?, losses=?, win_rate=?, total_pnl=?,
                        avg_pnl=?, avg_win=?, avg_loss=?, best_strategy=?, best_regime=?,
                        avg_rsi_at_entry=?, avg_vol_profile_score=?,
                        trending_wr=?, ranging_wr=?, high_vol_wr=?,
                        consecutive_wins=?, consecutive_losses=?,
                        max_consecutive_wins=?, max_consecutive_losses=?,
                        personality=?, trade_notes=?, last_trade_ts=?, updated_at=CURRENT_TIMESTAMP
                    WHERE symbol=?
                """, (
                    total, wins, losses, round(win_rate, 1), round(total_pnl, 2),
                    round(avg_pnl, 2),
                    round(float(existing["avg_win"]) * (wins - 1) / wins + (pnl if pnl > 0 else 0) / wins, 2) if wins > 0 else 0.0,
                    round(float(existing["avg_loss"]) * (losses - 1) / losses + (pnl if pnl < 0 else 0) / losses, 2) if losses > 0 else 0.0,
                    best_strat, best_reg,
                    round(avg_rsi, 1), round(avg_vol, 2),
                    round(trending_wr, 1), round(ranging_wr, 1), round(high_vol_wr, 1),
                    consec_wins, consec_losses,
                    max_wins if outcome == "WIN" else int(existing["max_consecutive_wins"]),
                    max_losses if outcome == "LOSS" else int(existing["max_consecutive_losses"]),
                    personality, notes, datetime.now().isoformat(), symbol
                ))
            else:
                # New coin profile
                personality = "unknown"
                notes = f"New coin — first trade {'won' if outcome == 'WIN' else 'lost'} (${pnl:.2f})."

                cur.execute("""
                    INSERT INTO coin_profiles (
                        symbol, total_trades, wins, losses, win_rate, total_pnl, avg_pnl,
                        avg_win, avg_loss, best_strategy, best_regime,
                        avg_rsi_at_entry, avg_vol_profile_score,
                        trending_wr, ranging_wr, high_vol_wr,
                        consecutive_wins, consecutive_losses,
                        max_consecutive_wins, max_consecutive_losses,
                        personality, trade_notes, last_trade_ts
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    symbol, 1,
                    1 if outcome == "WIN" else 0,
                    1 if outcome == "LOSS" else 0,
                    100.0 if outcome == "WIN" else 0.0,
                    round(pnl, 2), round(pnl, 2),
                    pnl if pnl > 0 else 0.0,
                    pnl if pnl < 0 else 0.0,
                    strategy, regime,
                    rsi, vol_score_map.get(vol_profile, 0.0),
                    100.0 if regime == "TRENDING" and outcome == "WIN" else 0.0,
                    100.0 if regime == "RANGING" and outcome == "WIN" else 0.0,
                    100.0 if regime == "HIGH_VOLATILITY" and outcome == "WIN" else 0.0,
                    1 if outcome == "WIN" else 0,
                    1 if outcome == "LOSS" else 0,
                    1 if outcome == "WIN" else 0,
                    1 if outcome == "LOSS" else 0,
                    personality, notes, datetime.now().isoformat()
                ))

            self._conn.commit()
        logger.info(
            "Coin profile updated: %s | %d trades | WR=%.1f%% | PnL=$%.2f | personality=%s",
            symbol, total if existing else 1,
            win_rate if existing else (100.0 if outcome == "WIN" else 0.0),
            total_pnl if existing else pnl,
            personality,
        )

    def clear_all_coin_profiles(self) -> None:
        """Clear all coin profiles from the database."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM coin_profiles")
            self._conn.commit()
            logger.info("Cleared all coin profiles from memory.")

    def _classify_personality(
        self, win_rate, avg_pnl, trending_wr, ranging_wr, high_vol_wr,
        avg_rsi, avg_vol, total_trades
    ) -> str:
        """Classify a coin's trading personality based on accumulated data."""
        if total_trades < 3:
            return "unknown"

        profiles = []

        # Trending specialist
        if trending_wr > 60 and trending_wr > ranging_wr and trending_wr > high_vol_wr:
            profiles.append("trend_follower")

        # Range trader
        if ranging_wr > 60 and ranging_wr > trending_wr:
            profiles.append("range_trader")

        # Volatility trader
        if high_vol_wr > 60 and high_vol_wr > trending_wr:
            profiles.append("volatility_trader")

        # High RSI momentum
        if avg_rsi > 65:
            profiles.append("momentum_coin")

        # Low RSI mean-reverter
        if avg_rsi < 40:
            profiles.append("mean_reverter")

        # High volatility preference
        if avg_vol > 0.3:
            profiles.append("high_vol_preference")

        # Low volatility preference
        if avg_vol < -0.3:
            profiles.append("low_vol_preference")

        # Win rate based
        if win_rate >= 70:
            profiles.append("high_win_rate")
        elif win_rate <= 35:
            profiles.append("low_win_rate")

        # Profitability
        if avg_pnl > 50:
            profiles.append("profitable")
        elif avg_pnl < -50:
            profiles.append("unprofitable")

        return ",".join(profiles) if profiles else "neutral"

    def _generate_trade_notes(
        self, symbol, win_rate, total_pnl, best_strat, best_reg,
        personality, consec_wins, consec_losses
    ) -> str:
        """Generate concise human-readable notes about this coin."""
        notes = []

        if win_rate >= 70:
            notes.append(f"Strong performer ({win_rate:.0f}% WR)")
        elif win_rate <= 35:
            notes.append(f"Struggles ({win_rate:.0f}% WR) — consider reducing size")

        if total_pnl > 0:
            notes.append(f"+${total_pnl:.0f} total PnL")
        elif total_pnl < 0:
            notes.append(f"-${abs(total_pnl):.0f} total PnL")

        if best_strat and best_strat != "UNKNOWN":
            notes.append(f"Best: {best_strat}")

        if best_reg and best_reg != "UNKNOWN":
            notes.append(f"Best regime: {best_reg}")

        if consec_wins >= 3:
            notes.append(f"🔥 {consec_wins} win streak")
        if consec_losses >= 3:
            notes.append(f"⚠️ {consec_losses} loss streak — pause trading")

        if personality and personality != "unknown":
            notes.append(f"Profile: {personality}")

        return "; ".join(notes) if notes else "Insufficient data"

    def get_open_memory_id_for_symbol(self, symbol: str) -> Optional[int]:
        """Find the ID of the most recent open trade memory record for a symbol."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT id FROM trade_memory WHERE symbol=? AND outcome='OPEN' ORDER BY timestamp DESC LIMIT 1",
                (symbol,)
            )
            row = cur.fetchone()
            return row["id"] if row else None

    def get_coin_profile(self, symbol: str) -> dict | None:
        """Retrieve the full profile for a specific coin."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM coin_profiles WHERE symbol=?", (symbol,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_all_coin_profiles(self, min_trades: int = 1) -> list[dict]:
        """Retrieve all coin profiles, optionally filtered by minimum trade count."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM coin_profiles WHERE total_trades >= ? ORDER BY total_pnl DESC",
                (min_trades,),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_coin_personality_summary(self, symbol: str) -> str:
        """
        Generate a human-readable personality summary for AI prompt injection.
        Returns empty string if no profile exists.
        """
        profile = self.get_coin_profile(symbol)
        if not profile:
            return ""

        total = profile["total_trades"]
        if total < 2:
            return ""

        lines = [f"[{symbol} Coin Profile]:"]
        lines.append(f"  • {total} trades | Win Rate: {profile['win_rate']:.1f}% | Total PnL: ${profile['total_pnl']:.2f}")

        if profile["avg_win"] > 0 or profile["avg_loss"] < 0:
            lines.append(f"  • Avg Win: ${profile['avg_win']:.2f} | Avg Loss: ${profile['avg_loss']:.2f}")

        if profile["best_strategy"] and profile["best_strategy"] != "UNKNOWN":
            lines.append(f"  • Best Strategy: {profile['best_strategy']}")

        if profile["best_regime"] and profile["best_regime"] != "UNKNOWN":
            lines.append(f"  • Best Regime: {profile['best_regime']}")

        regime_hints = []
        if profile["trending_wr"] > 55:
            regime_hints.append(f"trending={profile['trending_wr']:.0f}% WR")
        if profile["ranging_wr"] > 55:
            regime_hints.append(f"ranging={profile['ranging_wr']:.0f}% WR")
        if profile["high_vol_wr"] > 55:
            regime_hints.append(f"high_vol={profile['high_vol_wr']:.0f}% WR")
        if regime_hints:
            lines.append(f"  • Regime Performance: {', '.join(regime_hints)}")

        if profile["avg_rsi_at_entry"] != 50.0:
            lines.append(f"  • Typical Entry RSI: {profile['avg_rsi_at_entry']:.1f}")

        if profile["consecutive_wins"] >= 3:
            lines.append(f"  • 🔥 Current win streak: {profile['consecutive_wins']}")
        if profile["consecutive_losses"] >= 3:
            lines.append(f"  • ⚠️ Current loss streak: {profile['consecutive_losses']} — HIGH RISK")

        if profile["personality"] and profile["personality"] != "unknown":
            lines.append(f"  • Personality: {profile['personality']}")

        if profile["trade_notes"]:
            lines.append(f"  • Notes: {profile['trade_notes']}")

        return "\n".join(lines)
