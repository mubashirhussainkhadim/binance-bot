"""
Self-Learning System for Trading Bot
Analyzes past trades, adjusts strategy weights, and improves AI prompts.
"""
import json
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger("SelfLearner")


class SelfLearningEngine:
    """
    Daily analysis and parameter adjustment based on trade performance.
    """

    def __init__(self, memory, db):
        self.memory = memory
        self.db = db
        self._last_analysis_ts = 0.0
        self._analysis_interval = float(getattr(settings, "SELF_LEARN_INTERVAL_HOURS", 24)) * 3600

    def should_run_analysis(self) -> bool:
        now = time.time()
        return (now - self._last_analysis_ts) >= self._analysis_interval

    def run_daily_analysis(self) -> Dict[str, Any]:
        """Main analysis entry point - run daily or after sufficient trades."""
        if not self.should_run_analysis():
            return {"status": "skipped", "reason": "interval_not_elapsed"}

        logger.info("Starting daily self-learning analysis...")
        self._last_analysis_ts = time.time()

        results = {
            "timestamp": datetime.now().isoformat(),
            "performance": self._analyze_performance(),
            "strategy_weights": self._analyze_strategy_performance(),
            "regime_performance": self._analyze_regime_performance(),
            "nim_accuracy": self._analyze_nim_accuracy(),
            "recommendations": [],
        }

        results["recommendations"] = self._generate_recommendations(results)
        
        self._save_analysis_results(results)
        logger.info("Self-learning analysis complete: %s", json.dumps(results["recommendations"]))
        return results

    def _analyze_performance(self) -> Dict[str, Any]:
        """Overall performance metrics."""
        trades = self.memory.get_recent_trades(limit=100)
        if not trades:
            return {"status": "insufficient_data", "sample_size": 0}

        completed = [t for t in trades if t.get("outcome") in ("WIN", "LOSS")]
        if not completed:
            return {"status": "no_closed_trades", "sample_size": 0}

        wins = [t for t in completed if t.get("outcome") == "WIN"]
        losses = [t for t in completed if t.get("outcome") == "LOSS"]

        total_pnl = sum(t.get("pnl", 0) or 0 for t in completed)
        avg_pnl = total_pnl / len(completed) if completed else 0

        return {
            "sample_size": len(completed),
            "win_rate": len(wins) / len(completed) if completed else 0,
            "total_trades": len(completed),
            "wins": len(wins),
            "losses": len(losses),
            "total_pnl": total_pnl,
            "avg_pnl": avg_pnl,
            "avg_win": sum(t.get("pnl", 0) for t in wins) / len(wins) if wins else 0,
            "avg_loss": sum(t.get("pnl", 0) for t in losses) / len(losses) if losses else 0,
        }

    def _analyze_strategy_performance(self) -> Dict[str, Any]:
        """Per-strategy win rates for weight adjustment."""
        trades = self.memory.get_recent_trades(limit=100)
        completed = [t for t in trades if t.get("outcome") in ("WIN", "LOSS")]
        
        strategy_stats = {}
        for t in completed:
            strat = t.get("strategy", "unknown")
            if strat not in strategy_stats:
                strategy_stats[strat] = {"wins": 0, "losses": 0, "total_pnl": 0, "trades": 0}
            
            outcome = t.get("outcome")
            pnl = t.get("pnl", 0) or 0
            
            strategy_stats[strat]["trades"] += 1
            strategy_stats[strat]["total_pnl"] += pnl
            if outcome == "WIN":
                strategy_stats[strat]["wins"] += 1
            else:
                strategy_stats[strat]["losses"] += 1

        for strat, stats in strategy_stats.items():
            total = stats["wins"] + stats["losses"]
            stats["win_rate"] = stats["wins"] / total if total > 0 else 0
            stats["avg_pnl"] = stats["total_pnl"] / total if total > 0 else 0

        return strategy_stats

    def _analyze_regime_performance(self) -> Dict[str, Any]:
        """Per-regime (TRENDING/RANGING/HIGH_VOL) win rates."""
        trades = self.memory.get_recent_trades(limit=100)
        completed = [t for t in trades if t.get("outcome") in ("WIN", "LOSS")]

        regime_stats = {}
        for t in completed:
            regime = t.get("regime", "unknown")
            if regime not in regime_stats:
                regime_stats[regime] = {"wins": 0, "losses": 0, "total_pnl": 0}

            outcome = t.get("outcome")
            pnl = t.get("pnl", 0) or 0

            regime_stats[regime]["total_pnl"] += pnl
            if outcome == "WIN":
                regime_stats[regime]["wins"] += 1
            else:
                regime_stats[regime]["losses"] += 1

        for regime, stats in regime_stats.items():
            total = stats["wins"] + stats["losses"]
            stats["win_rate"] = stats["wins"] / total if total > 0 else 0

        return regime_stats

    def _analyze_nim_accuracy(self) -> Dict[str, Any]:
        """Analyze AI decision quality vs actual outcomes."""
        return self.memory.analyze_nim_accuracy()

    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate actionable recommendations based on analysis."""
        recs = []

        perf = results.get("performance", {})
        if perf.get("win_rate", 0) < 0.4 and perf.get("sample_size", 0) >= 10:
            recs.append("WIN_RATE_LOW: Consider being more selective or reducing position size")

        if perf.get("avg_loss", 0) > abs(perf.get("avg_win", 0)) * 1.5:
            recs.append("ASYMMETRIC_LOSSES: Tighten stop losses or reduce risk per trade")

        strat_perf = results.get("strategy_weights", {})
        for strat, stats in strat_perf.items():
            if stats.get("win_rate", 0) > 0.65:
                recs.append(f"STRATEGY_BOOST_{strat}: Increase weight for {strat} (win_rate={stats['win_rate']:.1%})")
            elif stats.get("win_rate", 0) < 0.35:
                recs.append(f"STRATEGY_REDUCE_{strat}: Reduce weight for {strat} (win_rate={stats['win_rate']:.1%})")

        regime_perf = results.get("regime_performance", {})
        best_regime = max(regime_perf.items(), key=lambda x: x[1].get("win_rate", 0), default=(None, {}))
        worst_regime = min(regime_perf.items(), key=lambda x: x[1].get("win_rate", 0), default=(None, {}))
        
        if best_regime[0] and best_regime[1].get("win_rate", 0) > 0.6:
            recs.append(f"PREFERRING_REGIME_{best_regime[0]}: Best performing regime")
        if worst_regime[0] and worst_regime[1].get("win_rate", 0) < 0.3:
            recs.append(f"AVOID_REGIME_{worst_regime[0]}: Worst performing regime - consider filtering")

        nim_acc = results.get("nim_accuracy", {})
        if nim_acc.get("status") == "ok":
            by_dec = nim_acc.get("by_decision", {})
            approve_wr = by_dec.get("APPROVE", {}).get("win_rate", 0)
            if approve_wr < 0.4:
                recs.append(f"AI_TOO_LENIENT: APPROVE decisions only win {approve_wr:.1%} - consider being stricter")
            elif approve_wr > 0.7:
                recs.append(f"AI_ACCURATE: APPROVE decisions win {approve_wr:.1%} - AI is working well")

        return recs

    def _save_analysis_results(self, results: Dict) -> None:
        """Persist analysis results to database."""
        try:
            conn = self.db._get_conn()
            with self.db._lock:
                cur = conn.cursor()
                cur.execute(
                    """INSERT INTO bot_state (key, value, updated_at)
                       VALUES (?, ?, CURRENT_TIMESTAMP)
                       ON CONFLICT(key) DO UPDATE SET value=?, updated_at=CURRENT_TIMESTAMP""",
                    ("self_learning_last_results", json.dumps(results), json.dumps(results)),
                )
                conn.commit()
        except Exception as e:
            logger.warning("Could not save self-learning results: %s", e)

    def get_current_weights(self) -> Dict[str, float]:
        """Get current strategy weights from settings or DB."""
        return {
            "EMA_CROSSOVER": getattr(settings, "WEIGHT_EMA", 0.4),
            "RSI_MEAN_REVERT": getattr(settings, "WEIGHT_RSI", 0.3),
            "BREAKOUT": getattr(settings, "WEIGHT_BREAKOUT", 0.3),
        }

    def apply_weight_adjustment(self, strategy: str, adjustment: float) -> bool:
        """Adjust a strategy's weight (e.g., +0.1 or -0.1)."""
        current = self.get_current_weights()
        if strategy not in current:
            return False

        new_weight = max(0.1, min(0.8, current[strategy] + adjustment))
        setattr(settings, f"WEIGHT_{strategy.upper()}", new_weight)
        logger.info("Adjusted %s weight from %.2f to %.2f", strategy, current[strategy], new_weight)
        return True


class SelfLearnRunner:
    """Thread-safe runner for self-learning analysis."""

    def __init__(self, bot):
        self.bot = bot
        self.engine = SelfLearningEngine(bot.bot_memory, bot.db)
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def trigger_async(self) -> None:
        """Trigger analysis in background thread."""
        if self._thread and self._thread.is_alive():
            logger.debug("Self-learning already running")
            return
        
        self._thread = threading.Thread(target=self._run_analysis, daemon=True, name="SelfLearn")
        self._thread.start()

    def _run_analysis(self) -> None:
        try:
            results = self.engine.run_daily_analysis()
            if results.get("recommendations"):
                for rec in results["recommendations"]:
                    if rec.startswith("STRATEGY_BOOST_"):
                        strat = rec.split("_")[-1]
                        self.engine.apply_weight_adjustment(strat, 0.1)
                    elif rec.startswith("STRATEGY_REDUCE_"):
                        strat = rec.split("_")[-1]
                        self.engine.apply_weight_adjustment(strat, -0.1)
        except Exception as e:
            logger.error("Self-learning analysis failed: %s", e)
