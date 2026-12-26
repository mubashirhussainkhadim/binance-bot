from __future__ import annotations

import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger(__name__)


def email_configured() -> bool:
    return bool(
        getattr(settings, "MAIL_ENABLED", False)
        and settings.MAIL_HOST
        and settings.MAIL_USERNAME
        and settings.MAIL_PASSWORD
        and settings.email_recipients_list
    )


def send_smtp_email(
    *,
    subject: str,
    body_text: str,
    body_html: str | None = None,
    recipients: list[str] | None = None,
) -> bool:
    """Send email via configured SMTP (SSL on 465 or STARTTLS on 587)."""
    if not email_configured():
        return False

    to_addrs = [r.strip() for r in (recipients or settings.email_recipients_list) if r.strip()]
    if not to_addrs:
        return False

    from_addr = (settings.MAIL_FROM_ADDRESS or settings.MAIL_USERNAME).strip()
    from_name = (settings.MAIL_FROM_NAME or settings.BOT_NAME or "PeacePanda").strip()
    enc = str(settings.MAIL_ENCRYPTION or "ssl").lower().strip()

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject[:200]
    msg["From"] = formataddr((from_name, from_addr))
    msg["To"] = ", ".join(to_addrs)

    text = (body_text or "").strip()
    html = (body_html or "").strip()
    if text:
        msg.attach(MIMEText(text, "plain", "utf-8"))
    if html:
        msg.attach(MIMEText(html, "html", "utf-8"))
    if not text and not html:
        return False

    host = settings.MAIL_HOST.strip()
    port = int(settings.MAIL_PORT or (465 if enc == "ssl" else 587))
    user = settings.MAIL_USERNAME.strip()
    password = settings.MAIL_PASSWORD

    try:
        if enc == "ssl" or port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20, context=ssl.create_default_context()) as smtp:
                smtp.login(user, password)
                smtp.sendmail(from_addr, to_addrs, msg.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=20) as smtp:
                smtp.ehlo()
                smtp.starttls(context=ssl.create_default_context())
                smtp.ehlo()
                smtp.login(user, password)
                smtp.sendmail(from_addr, to_addrs, msg.as_string())
        logger.info("Email sent to %s | subject=%s", ", ".join(to_addrs), subject[:80])
        return True
    except Exception as exc:
        logger.error("Email send failed: %s", exc)
        return False


def verify_smtp_login() -> tuple[bool, str]:
    """Test SMTP credentials without sending mail."""
    if not getattr(settings, "MAIL_ENABLED", False):
        return True, "disabled"
    if not settings.MAIL_HOST or not settings.MAIL_USERNAME or not settings.MAIL_PASSWORD:
        return True, "not configured"

    enc = str(settings.MAIL_ENCRYPTION or "ssl").lower().strip()
    host = settings.MAIL_HOST.strip()
    port = int(settings.MAIL_PORT or (465 if enc == "ssl" else 587))
    user = settings.MAIL_USERNAME.strip()
    password = settings.MAIL_PASSWORD

    try:
        if enc == "ssl" or port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context()) as smtp:
                smtp.login(user, password)
        else:
            with smtplib.SMTP(host, port, timeout=15) as smtp:
                smtp.ehlo()
                smtp.starttls(context=ssl.create_default_context())
                smtp.ehlo()
                smtp.login(user, password)
        return True, "ok"
    except Exception as exc:
        return False, str(exc)
