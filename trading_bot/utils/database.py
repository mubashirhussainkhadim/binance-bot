import sqlite3
import json
import threading
from datetime import datetime
from typing import Any
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)

_local = threading.local()

class Database:
    def __init__(self):
        self._lock = threading.Lock()
        conn = self._get_conn()
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA busy_timeout=5000')
        self.create_tables()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(_local, "conn") or _local.conn is None:
            _local.conn = sqlite3.connect(settings.DB_PATH, check_same_thread=False, timeout=10)
            _local.conn.execute('PRAGMA journal_mode=WAL')
            _local.conn.execute('PRAGMA synchronous=NORMAL')
            _local.conn.execute('PRAGMA busy_timeout=5000')
        return _local.conn

    def cleanup_old_data(self, days: int = 7) -> None:
        """Purge signals and errors older than N days to keep DB small."""
        try:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM signals WHERE timestamp < datetime('now', ?)", (f'-{days} days',))
            cursor.execute("DELETE FROM errors WHERE timestamp < datetime('now', ?)", (f'-{days} days',))
            conn.commit()
            cursor.execute("VACUUM")
            conn.commit()
        except Exception:
            pass

    def create_tables(self) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # Trades Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                entry_price REAL,
                exit_price REAL,
                pnl REAL,
                strategy TEXT,
                status TEXT,
                ai_confidence REAL,
                regime TEXT,
                exchange_id TEXT UNIQUE,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Signals Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                strategy TEXT,
                signal TEXT,
                confidence REAL,
                indicators_snapshot TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Errors Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS errors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                error_type TEXT,
                message TEXT,
                context TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS strategy_stats (
                strategy TEXT PRIMARY KEY,
                trade_count INTEGER DEFAULT 0,
                wins INTEGER DEFAULT 0,
                losses INTEGER DEFAULT 0,
                total_pnl REAL DEFAULT 0.0,
                avg_pnl REAL DEFAULT 0.0,
                win_rate REAL DEFAULT 0.0,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS bot_state (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Migration: Ensure exchange_id exists
        try:
            cursor.execute("PRAGMA table_info(trades)")
            columns = [row[1] for row in cursor.fetchall()]
            if "exchange_id" not in columns:
                cursor.execute("ALTER TABLE trades ADD COLUMN exchange_id TEXT")
                cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_exchange_id ON trades (exchange_id)")
        except Exception:
            pass

        conn.commit()

    def log_trade(self, symbol: str, side: str, quantity: float, entry_price: float, strategy: str, status: str = 'OPEN', ai_confidence: float = 0.0, regime: str = '', exchange_id: str = None) -> int:
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO trades (symbol, side, quantity, entry_price, strategy, status, ai_confidence, regime, exchange_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (symbol, side, quantity, entry_price, strategy, status, ai_confidence, regime, exchange_id))
        conn.commit()
        return cursor.lastrowid

    def import_trade(self, trade_data: dict) -> bool:
        """Import an external trade from Binance. Returns True if inserted, False if duplicate."""
        try:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR IGNORE INTO trades (symbol, side, quantity, entry_price, exit_price, pnl, strategy, status, exchange_id, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                trade_data['symbol'],
                trade_data['side'],
                trade_data['quantity'],
                trade_data['entry_price'],
                trade_data.get('exit_price'),
                trade_data.get('pnl'),
                trade_data.get('strategy', 'EXTERNAL'),
                trade_data.get('status', 'CLOSED'),
                trade_data['exchange_id'],
                trade_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            ))
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            logger.error(f"Error importing trade: {e}")
            return False

    def update_trade_exit(self, trade_id: int, exit_price: float, pnl: float, status: str = 'CLOSED') -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE trades 
            SET exit_price = ?, pnl = ?, status = ?, timestamp = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (exit_price, pnl, status, trade_id))
        conn.commit()

    def log_signal(self, symbol: str, strategy: str, signal: str, confidence: float, indicators: dict[str, Any]) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO signals (symbol, strategy, signal, confidence, indicators_snapshot)
            VALUES (?, ?, ?, ?, ?)
        ''', (symbol, strategy, signal, confidence, json.dumps(indicators)))
        conn.commit()

    def log_error(self, error_type: str, message: str, context: str) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO errors (error_type, message, context)
            VALUES (?, ?, ?)
        ''', (error_type, message, context))
        conn.commit()

    def get_daily_pnl(self) -> float:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT SUM(pnl) FROM trades 
            WHERE timestamp >= date('now', 'start of day') AND status = 'CLOSED'
        ''')
        return cursor.fetchone()[0] or 0.0

    def get_consecutive_losses(self) -> int:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT pnl FROM trades 
            WHERE status = 'CLOSED' 
            ORDER BY timestamp DESC 
            LIMIT 100
        ''')
        pnls = [row[0] for row in cursor.fetchall() if row and row[0] is not None]
        streak = 0
        for pnl in pnls:
            if pnl < 0:
                streak += 1
                if streak >= settings.CONSECUTIVE_LOSS_LIMIT:
                    return streak
            else:
                break
        return streak

    def get_daily_trade_count(self) -> int:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT COUNT(*) FROM trades 
            WHERE timestamp >= date('now', 'start of day')
        ''')
        return cursor.fetchone()[0] or 0

    def get_overall_win_rate(self) -> float:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins
            FROM trades
            WHERE status != 'OPEN'
        ''')
        row = cursor.fetchone()
        if not row or row[0] == 0:
            return 0.0
        total, wins = row
        return (wins * 100.0) / total

    def get_closed_trade_count(self) -> int:
        """Non-open rows in ``trades`` (used for futures leverage ramp-up gating)."""
        cursor = self._get_conn().cursor()
        cursor.execute("SELECT COUNT(*) FROM trades WHERE status != 'OPEN'")
        row = cursor.fetchone()
        return int(row[0] or 0) if row else 0

    def get_trade_count(self) -> int:
        cursor = self._get_conn().cursor()
        cursor.execute('SELECT COUNT(*) FROM trades')
        return cursor.fetchone()[0]

    def get_open_trade_count(self) -> int:
        cursor = self._get_conn().cursor()
        cursor.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN'")
        return cursor.fetchone()[0]

    def get_open_trade(self, symbol: str) -> dict[str, Any] | None:
        """Return the most recent OPEN trade for a symbol, or None."""
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT id, symbol, side, quantity, entry_price, ai_confidence, regime
            FROM trades
            WHERE symbol = ? AND status = 'OPEN'
            ORDER BY timestamp DESC
            LIMIT 1
        ''', (symbol,))
        row = cursor.fetchone()
        if not row:
            return None
        return {
            "id": row[0], "symbol": row[1], "side": row[2],
            "quantity": row[3], "entry_price": row[4],
            "ai_confidence": row[5], "regime": row[6],
        }


    def get_recent_trades(self, limit: int = 10) -> list[dict[str, Any]]:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT id, symbol, side, quantity, entry_price, exit_price, pnl, strategy, status, ai_confidence, regime, timestamp
            FROM trades
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        rows = cursor.fetchall()
        return [
            {
                "id": r[0],
                "symbol": r[1],
                "side": r[2],
                "quantity": r[3],
                "entry_price": r[4],
                "exit_price": r[5],
                "pnl": r[6],
                "strategy": r[7],
                "status": r[8],
                "ai_confidence": r[9],
                "regime": r[10],
                "timestamp": r[11],
            }
            for r in rows
        ]

    def get_latest_signal_snapshot(self) -> dict[str, Any] | None:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT confidence, indicators_snapshot
            FROM signals
            ORDER BY timestamp DESC
            LIMIT 1
        ''')
        row = cursor.fetchone()
        if not row:
            return None
        confidence, indicators_raw = row
        indicators = {}
        try:
            indicators = json.loads(indicators_raw) if indicators_raw else {}
        except Exception:
            indicators = {}
        return {
            "confidence": confidence,
            "indicators": indicators
        }

    def update_strategy_stats(self, strategy: str, won: bool, pnl: float) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO strategy_stats (strategy, trade_count, wins, losses, total_pnl, avg_pnl, win_rate, updated_at)
            VALUES (?, 1, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(strategy) DO UPDATE SET
                trade_count = strategy_stats.trade_count + 1,
                wins = strategy_stats.wins + excluded.wins,
                losses = strategy_stats.losses + excluded.losses,
                total_pnl = strategy_stats.total_pnl + excluded.total_pnl,
                avg_pnl = (strategy_stats.total_pnl + excluded.total_pnl) / (strategy_stats.trade_count + 1.0),
                win_rate = ((strategy_stats.wins + excluded.wins) * 100.0) / (strategy_stats.trade_count + 1.0),
                updated_at = CURRENT_TIMESTAMP
        ''', (strategy, 1 if won else 0, 0 if won else 1, pnl, pnl, 100.0 if won else 0.0))
        conn.commit()

    def get_strategy_stats(self) -> list[dict[str, Any]]:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT strategy, trade_count, wins, losses, total_pnl, avg_pnl, win_rate
            FROM strategy_stats
            ORDER BY trade_count DESC, strategy ASC
        ''')
        rows = cursor.fetchall()
        return [
            {
                "strategy": r[0],
                "trade_count": r[1],
                "wins": r[2],
                "losses": r[3],
                "total_pnl": r[4],
                "avg_pnl": r[5],
                "win_rate": r[6],
            }
            for r in rows
        ]
    def get_latest_signals_for_all_symbols(self) -> list[dict[str, Any]]:
        cursor = self._get_conn().cursor()
        cursor.execute('''
            SELECT s1.symbol, s1.strategy, s1.signal, s1.confidence, s1.indicators_snapshot, s1.timestamp
            FROM signals s1
            JOIN (
                SELECT symbol, MAX(timestamp) as max_ts
                FROM signals
                GROUP BY symbol
            ) s2 ON s1.symbol = s2.symbol AND s1.timestamp = s2.max_ts
        ''')
        rows = cursor.fetchall()
        result = []
        for r in rows:
            indicators = {}
            try:
                indicators = json.loads(r[4]) if r[4] else {}
            except Exception:
                pass
            result.append({
                "symbol": r[0],
                "strategy": r[1],
                "signal": r[2],
                "confidence": r[3],
                "indicators": indicators,
                "timestamp": r[5]
            })
        return result
