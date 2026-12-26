import logging
import sys
import os
from trading_bot.config import settings

def _resolve_formatter() -> logging.Formatter:
    """
    Return a safe logging formatter.

    Some local env files set LOG_FORMAT=json, which is not a valid printf-style
    formatter string for logging.Formatter. Fall back to a sane human-readable
    format instead of failing imports.
    """
    fmt = getattr(settings, "LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    if isinstance(fmt, str) and fmt.strip().lower() == "json":
        fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    try:
        return logging.Formatter(fmt)
    except Exception:
        return logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def setup_logger(name: str):
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(settings.LOG_LEVEL)
    formatter = _resolve_formatter()

    # ── Console handler (always present) ────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # ── File handler (best-effort — never crash the bot) ────
    log_dir  = settings.BASE_DIR / 'logs'
    log_file = log_dir / 'bot.log'
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        # Ensure file is writable (fix macOS lock flags)
        if log_file.exists():
            os.chmod(log_file, 0o644)
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    except Exception as e:
        logger.warning(f"[Logger] Could not open log file ({log_file}): {e} — console-only logging active.")

    return logger
