import time
import psutil
import asyncio
from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger("HealthMonitor")

class HealthMonitor:
    """
    Tracks system vitals and bot health metrics.
    """
    def __init__(self, exchange, ai_insight):
        self.exchange = exchange
        self.ai = ai_insight
        self.start_time = time.time()
        self._last_ping = 0.0
        self._ping_ms = 0
        self._cached_status = {}
        self._cached_status_ts = 0.0
        
    async def get_status(self) -> dict:
        """Returns a snapshot of system health."""
        uptime = time.time() - self.start_time
        refresh_ttl = float(getattr(settings, "HEARTBEAT_INTERVAL_SEC", 30) or 30)
        now = time.time()
        
        # 1. API Latency (Binance Ping)
        if self._cached_status and (now - self._cached_status_ts) < refresh_ttl:
            api_status = self._cached_status.get("api_status", "Disconnected")
            self._ping_ms = int(self._cached_status.get("api_latency_ms", -1) or -1)
        else:
            try:
                start = time.time()
                res = self.exchange._api_call(self.exchange.client.ping, weight=1)
                if res is None:
                    api_status = "Connected"
                else:
                    api_status = "Disconnected"
                self._ping_ms = int((time.time() - start) * 1000)
            except Exception:
                api_status = "Disconnected"
                self._ping_ms = -1

        # 2. Memory/CPU
        process = psutil.Process()
        mem_mb = process.memory_info().rss / (1024 * 1024)
        cpu_pct = psutil.cpu_percent()

        # 3. AI Status
        ai_status = "Active" if self.ai.is_active else "Disabled"
        
        payload = {
            "uptime_seconds": int(uptime),
            "api_status": api_status,
            "api_latency_ms": self._ping_ms,
            "memory_mb": round(mem_mb, 1),
            "cpu_pct": cpu_pct,
            "ai_status": ai_status,
            "timestamp": time.strftime("%H:%M:%S")
        }
        self._cached_status = dict(payload)
        self._cached_status_ts = now
        return payload
