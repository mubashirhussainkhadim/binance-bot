from __future__ import annotations

import html
from datetime import datetime

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from trading_bot.config import settings
from trading_bot.utils.email_sender import email_configured, send_smtp_email
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)


def _create_notifier_session() -> requests.Session:
    """Create a persistent session with retries for outbound notifications."""
    session = requests.Session()
    retry_strategy = Retry(total=2, backoff_factor=0.3, status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _escape_html(text: object) -> str:
    return html.escape(str(text or ""), quote=False)


class Notifier:
    def __init__(self):
        self.api_url = f"http://localhost:{settings.DASHBOARD_PORT}/api/notifications"
        self._last_health_push = 0.0
        self._session = _create_notifier_session()
        self._cookies = {}
        self._telegram_enabled = bool(
            getattr(settings, "TELEGRAM_ENABLED", True)
            and settings.TELEGRAM_BOT_TOKEN
            and settings.TELEGRAM_CHAT_ID
        )
        self._telegram_url = (
            f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
            if settings.TELEGRAM_BOT_TOKEN
            else ""
        )
        self._email_enabled = email_configured()

    def set_cookie(self, key: str, value: str) -> None:
        """Set a cookie for subsequent dashboard requests."""
        self._session.cookies.set(key, value)
        self._cookies[key] = value

    def get_cookies(self) -> dict:
        """Return copy of current cookies."""
        return dict(self._session.cookies)

    @property
    def telegram_enabled(self) -> bool:
        return self._telegram_enabled

    @property
    def email_enabled(self) -> bool:
        return self._email_enabled

    def send_telegram(self, message: str, *, parse_mode: str = "HTML") -> bool:
        """Send a message to the configured personal Telegram chat."""
        if not self._telegram_enabled:
            return False
        text = (message or "").strip()
        if not text:
            return False
        payload = {
            "chat_id": str(settings.TELEGRAM_CHAT_ID).strip(),
            "text": text[:4096],
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        try:
            resp = self._session.post(self._telegram_url, json=payload, timeout=10)
            data = resp.json() if resp.content else {}
            if resp.ok and data.get("ok"):
                return True
            logger.error(
                "Telegram send failed (%s): %s",
                resp.status_code,
                data.get("description") or resp.text[:200],
            )
        except Exception as exc:
            logger.error("Telegram send error: %s", exc)
        return False

    def send_startup_ping(self) -> None:
        """Notify personal chat when the bot connects successfully."""
        if not self._telegram_enabled:
            return
        mode = getattr(settings, "TRADING_MODE", "TEST")
        market = getattr(settings, "MARKET_TYPE", "FUTURES")
        watch = "WATCH ONLY" if getattr(settings, "WATCH_ONLY", False) else "LIVE"
        msg = (
            f"🤖 <b>{_escape_html(settings.BOT_NAME)} online</b>\n"
            f"Mode: <b>{_escape_html(mode)}</b> | Market: <b>{_escape_html(market)}</b> | {watch}\n"
            f"Timeframe: {_escape_html(getattr(settings, 'TIMEFRAME', '15m'))}"
        )
        self.send_telegram(msg)

    def _should_telegram(self, msg_type: str) -> bool:
        if not self._telegram_enabled:
            return False
        t = str(msg_type or "alert").lower()
        if t == "signal":
            return bool(getattr(settings, "TELEGRAM_NOTIFY_SIGNALS", True))
        if t in {"trade_open", "trade_close", "success", "info"}:
            return bool(getattr(settings, "TELEGRAM_NOTIFY_TRADES", True))
        return bool(getattr(settings, "TELEGRAM_NOTIFY_ALERTS", True))

    def _format_telegram_message(self, msg_type: str, message: str, item: dict | None = None) -> str:
        item = item or {}
        t = str(msg_type or "alert").lower()

        if t == "signal":
            sig = str(item.get("signal", "")).upper()
            sym = _escape_html(item.get("symbol", ""))
            strategy = _escape_html(item.get("strategy", ""))
            regime = _escape_html(item.get("regime", ""))
            conf = item.get("confidence", 0)
            try:
                conf_f = float(conf)
                conf_txt = f"{conf_f * 100:.0f}%" if conf_f <= 1.0 else f"{conf_f:.0f}%"
            except (TypeError, ValueError):
                conf_txt = _escape_html(conf)
            emoji = "🟢" if sig == "BUY" else "🔴" if sig == "SELL" else "⚪"
            lines = [
                f"{emoji} <b>Signal — {sym}</b>",
                f"Action: <b>{_escape_html(sig)}</b>",
                f"Strategy: {strategy}",
                f"Confidence: {conf_txt}",
            ]
            if regime:
                lines.append(f"Regime: {regime}")
            ind = item.get("indicators") or {}
            if ind:
                rsi = ind.get("rsi", "—")
                score = ind.get("score", "—")
                lines.append(f"RSI: {rsi} | Score: {score}")
            reason = item.get("reason") or item.get("signal_reason")
            if reason:
                lines.append(f"Note: {_escape_html(reason)}")
            return "\n".join(lines)

        if t in {"trade_open", "trade_close"}:
            prefix = "📈" if t == "trade_open" else "📉"
            return f"{prefix} <b>{_escape_html(t.replace('_', ' ').title())}</b>\n{_escape_html(message)}"

        if t == "error":
            return f"🚨 <b>Alert</b>\n{_escape_html(message)}"

        if t == "success":
            return f"✅ {_escape_html(message)}"

        if t == "info":
            return f"ℹ️ {_escape_html(message)}"

        return _escape_html(message)

    @staticmethod
    def _fmt_confidence(conf) -> str:
        try:
            v = float(conf)
            return f"{v * 100:.0f}%" if v <= 1.0 else f"{v:.0f}%"
        except (TypeError, ValueError):
            return str(conf or "—")

    @staticmethod
    def _fmt_price(px) -> str:
        try:
            v = float(px)
        except (TypeError, ValueError):
            return str(px or "—")
        av = abs(v)
        if av >= 1000:
            return f"{v:.2f}"
        if av >= 1:
            return f"{v:.4f}"
        return f"{v:.6f}"

    def _format_confirmed_signal_email(self, message: str, item: dict) -> tuple[str, str]:
        sym = item.get("symbol", "")
        sig = str(item.get("signal", "")).upper()
        action = item.get("pick_action", sig)
        strategy = item.get("strategy", "")
        regime = item.get("regime", "")
        ai_reason = item.get("ai_reason", "")
        entry = item.get("entry_price")
        sl = item.get("stop_loss")
        tp = item.get("take_profit")
        strat_conf = self._fmt_confidence(item.get("confidence"))
        ai_conf = self._fmt_confidence(item.get("ai_confidence"))
        ind = item.get("indicators") or {}
        rsi = ind.get("rsi", "—")
        score = ind.get("score", "—")
        watch = " (watch-only — no execution)" if getattr(settings, "WATCH_ONLY", False) else ""

        text = (message or "").strip() or (
            f"TRADE PICK CONFIRMED — {sig} on {sym}\n"
            f"Action: {action}\nStrategy: {strategy}\nRegime: {regime}\n"
            f"Strategy confidence: {strat_conf} | AI confidence: {ai_conf}\n"
            f"Entry: {self._fmt_price(entry)} | SL: {self._fmt_price(sl)} | TP: {self._fmt_price(tp)}\n"
            f"AI reason: {ai_reason}{watch}"
        )

        html = f"""
        <html><body style="font-family:Arial,sans-serif;line-height:1.5;color:#111;">
          <h2 style="color:#0a7c42;">✅ {settings.BOT_NAME} — Trade Pick Confirmed</h2>
          <table cellpadding="6" cellspacing="0" style="border-collapse:collapse;">
            <tr><td><b>Symbol</b></td><td>{_escape_html(sym)}</td></tr>
            <tr><td><b>Signal</b></td><td>{_escape_html(sig)}</td></tr>
            <tr><td><b>Action</b></td><td>{_escape_html(action)}</td></tr>
            <tr><td><b>Strategy</b></td><td>{_escape_html(strategy)}</td></tr>
            <tr><td><b>Regime</b></td><td>{_escape_html(regime)}</td></tr>
            <tr><td><b>Strategy conf.</b></td><td>{_escape_html(strat_conf)}</td></tr>
            <tr><td><b>AI conf.</b></td><td>{_escape_html(ai_conf)}</td></tr>
            <tr><td><b>RSI / Score</b></td><td>{_escape_html(rsi)} / {_escape_html(score)}</td></tr>
            <tr><td><b>Entry</b></td><td>{_escape_html(self._fmt_price(entry))}</td></tr>
            <tr><td><b>Stop loss</b></td><td>{_escape_html(self._fmt_price(sl))}</td></tr>
            <tr><td><b>Take profit</b></td><td>{_escape_html(self._fmt_price(tp))}</td></tr>
          </table>
          <p><b>AI reason:</b> {_escape_html(ai_reason)}</p>
          <p style="color:#666;font-size:12px;">Passed the same rules as live trade picking.{_escape_html(watch)}</p>
        </body></html>
        """
        return text, html

    def send_confirmed_signal_email(self, item: dict) -> bool:
        if not self._email_enabled or not getattr(settings, "EMAIL_NOTIFY_CONFIRMED_SIGNALS", True):
            return False
        sym = item.get("symbol", "?")
        sig = str(item.get("signal", "")).upper() or "SIGNAL"
        subject = f"[{settings.BOT_NAME}] Confirmed {sig} — {sym}"
        message = str(item.get("message", ""))
        text, html = self._format_confirmed_signal_email(message, item)
        return send_smtp_email(subject=subject, body_text=text, body_html=html)

    def dispatch_notification(self, item: dict) -> None:
        """Forward queued notifications to Telegram and email when enabled."""
        if not item or item.get("endpoint"):
            return
        msg_type = str(item.get("type", "alert"))
        message = str(item.get("message", ""))

        if self._should_telegram(msg_type):
            text = self._format_telegram_message(msg_type, message, item)
            self.send_telegram(text)

        if msg_type == "confirmed_signal":
            self.send_confirmed_signal_email(item)

    def send_to_frontend(self, msg_type, message):
        try:
            payload = {
                "type": msg_type,
                "message": message,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            self._session.post(self.api_url, json=payload, timeout=5)
        except Exception as e:
            logger.error("Failed to send notification to frontend: %s", e)

        if self._should_telegram(str(msg_type).lower()):
            text = self._format_telegram_message(str(msg_type).lower(), str(message))
            self.send_telegram(text)

        logger.info("NOTIFICATION [%s]: %s", msg_type, message)

    @staticmethod
    def _fmt_level(px) -> str:
        try:
            v = float(px)
        except (TypeError, ValueError):
            return str(px)
        av = abs(v)
        if av >= 1000:
            return f"{v:.2f}"
        if av >= 1:
            return f"{v:.4f}"
        return f"{v:.6f}"

    def alert_trade_opened(self, symbol, side, price, quantity, stop, target, extra_info=""):
        msg = (
            f"{settings.BOT_NAME} Opened {side} on {symbol} at {self._fmt_level(price)} "
            f"(qty={quantity}) | SL={self._fmt_level(stop)} | TP={self._fmt_level(target)}"
        )
        if extra_info:
            msg += f" | {extra_info}"
        self.send_to_frontend("trade_open", msg)

    def alert_trade_closed(self, symbol, pnl_val, pnl_pct, reason):
        status = "Profit" if pnl_val > 0 else "Loss"
        msg = f"{settings.BOT_NAME} Closed {symbol} | {status}: ${pnl_val:.2f} ({pnl_pct:.2f}%) | {reason}"
        self.send_to_frontend("trade_close", msg)

    def alert_circuit_breaker(self, reason):
        msg = f"⚠️ CIRCUIT BREAKER TRIGGERED | Reason: {reason}"
        self.send_to_frontend("ERROR", msg)

    def alert_error(self, error_type, message):
        msg = f"🚨 SYSTEM ERROR | Type: {error_type} | Msg: {message}"
        self.send_to_frontend("ERROR", msg)

    def alert_custom(self, title: str, message: str):
        msg = f"{title}\n{message}" if message else str(title)
        self.send_to_frontend("alert", msg)
