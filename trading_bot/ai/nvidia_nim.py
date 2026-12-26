"""
Provider-agnostic AI inference layer for the trading bot.

Default provider: NVIDIA NIM for reasoning, fast models, and embeddings.
Amazon Bedrock remains available as an explicit fallback when configured.

Bedrock chat uses the OpenAI-compatible ``bedrock-mantle`` endpoint and the
Responses API when available.
Bedrock embeddings use the native ``bedrock-runtime`` ``Invoke`` API.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import threading
from typing import Any, List, Dict, Optional

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
)

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger

logger = setup_logger("AI_Cloud")


def _normalize_provider(raw: Optional[str] = None) -> str:
    provider = (raw or os.getenv("AI_PROVIDER") or getattr(settings, "AI_PROVIDER", "") or "").strip().lower()
    if provider in ("bedrock", "aws", "anthropic", "claude"):
        return "bedrock"
    if provider in ("nim", "nvidia"):
        return "nim"
    return "nim" if _resolved_nim_api_key(None) else ("bedrock" if _resolved_bedrock_api_key(None) else "nim")


def ai_provider_slug() -> str:
    return _normalize_provider()


def ai_provider_label(provider: Optional[str] = None) -> str:
    return "Amazon Bedrock" if _normalize_provider(provider) == "bedrock" else "NVIDIA NIM"


def _resolved_bedrock_region() -> str:
    region = (os.getenv("BEDROCK_REGION") or getattr(settings, "BEDROCK_REGION", "") or "eu-north-1").strip()
    return region or "eu-north-1"


def _resolved_bedrock_api_key(explicit: Optional[str]) -> Optional[str]:
    key = (
        explicit
        or os.getenv("BEDROCK_API_KEY")
        or os.getenv("bedrock_API_KEY")
        or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        or getattr(settings, "BEDROCK_API_KEY", "")
        or ""
    ).strip()
    return key or None


def _resolved_nim_api_key(explicit: Optional[str]) -> Optional[str]:
    key = (explicit or os.getenv("NVIDIA_API_KEY") or settings.NVIDIA_API_KEY or "").strip()
    return key or None


def _resolved_api_key(explicit: Optional[str], provider: Optional[str] = None) -> Optional[str]:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return _resolved_bedrock_api_key(explicit)
    return _resolved_nim_api_key(explicit)


def _resolved_base_url(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        base = (os.getenv("BEDROCK_BASE_URL") or getattr(settings, "BEDROCK_BASE_URL", "") or "").strip()
        if base:
            return base.rstrip("/")
        region = _resolved_bedrock_region()
        return f"https://bedrock-mantle.{region}.api.aws/v1"
    return (
        os.getenv("NIM_API_BASE_URL")
        or getattr(settings, "NIM_BASE_URL", None)
        or "https://integrate.api.nvidia.com/v1"
    ).rstrip("/")


def _resolved_runtime_base_url(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        base = (os.getenv("BEDROCK_RUNTIME_BASE_URL") or getattr(settings, "BEDROCK_RUNTIME_BASE_URL", "") or "").strip()
        if base:
            return base.rstrip("/")
        region = _resolved_bedrock_region()
        return f"https://bedrock-runtime.{region}.amazonaws.com"
    return _resolved_base_url(p)


def _provider_reasoning_model(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return (getattr(settings, "BEDROCK_REASONING_MODEL", None) or "").strip()
    return (getattr(settings, "NIM_REASONING_MODEL", None) or "").strip()


def _provider_fast_model(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return (getattr(settings, "BEDROCK_FAST_MODEL", None) or "").strip()
    return (getattr(settings, "NIM_FAST_MODEL", None) or "").strip()


def _provider_signal_eval_model(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return (getattr(settings, "BEDROCK_SIGNAL_EVAL_MODEL", None) or "").strip()
    return (getattr(settings, "NIM_SIGNAL_EVAL_MODEL", None) or "").strip()


def _provider_reasoning_fallback_models(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return (getattr(settings, "BEDROCK_REASONING_FALLBACK_MODELS", "") or "").strip()
    return (getattr(settings, "NIM_REASONING_FALLBACK_MODELS", "") or "").strip()


def _provider_embedding_model(provider: Optional[str] = None) -> str:
    p = _normalize_provider(provider)
    if p == "bedrock":
        return (getattr(settings, "BEDROCK_EMBEDDING_MODEL", None) or "").strip()
    return (getattr(settings, "NIM_EMBEDDING_MODEL", None) or "").strip()


def ai_reasoning_model_id(provider: Optional[str] = None) -> str:
    return _provider_reasoning_model(provider)


def ai_fast_model_id(provider: Optional[str] = None) -> str:
    return _provider_fast_model(provider)


def ai_embedding_model_id(provider: Optional[str] = None) -> str:
    return _provider_embedding_model(provider)


def ai_base_url(provider: Optional[str] = None) -> str:
    return _resolved_base_url(provider)


def ai_runtime_base_url(provider: Optional[str] = None) -> str:
    return _resolved_runtime_base_url(provider)


def ai_signal_eval_model_id(provider: Optional[str] = None) -> str:
    """
    Model used for one-shot signal / position JSON evaluation.

    Priority: explicit signal-eval model -> fast model if enabled -> reasoning model.
    """
    p = _normalize_provider(provider)
    explicit = _provider_signal_eval_model(p)
    if explicit:
        return explicit
    use_fast = bool(
        getattr(
            settings,
            "BEDROCK_USE_FAST_MODEL_FOR_SIGNAL_EVAL" if p == "bedrock" else "NIM_USE_FAST_MODEL_FOR_SIGNAL_EVAL",
            False,
        )
    )
    if use_fast:
        fm = _provider_fast_model(p)
        if fm:
            return fm
    return _provider_reasoning_model(p)


nim_signal_eval_model_id = ai_signal_eval_model_id


def _nim_signal_max_tokens() -> int:
    try:
        n = int(getattr(settings, "NIM_SIGNAL_MAX_TOKENS", 1536) or 1536)
    except (TypeError, ValueError):
        n = 1536
    return max(256, min(8192, n))


def _embedding_model_needs_input_type(model_id: str) -> bool:
    """NVIDIA asymmetric QA embedders require ``input_type`` (passage vs query)."""
    mid = (model_id or "").lower()
    return any(tok in mid for tok in ("nv-embed", "embedqa", "e5-v"))


def _parse_json_from_content(raw: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from model output (plain JSON, markdown fences, or trailing prose)."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    def as_dict(obj: Any) -> Optional[Dict[str, Any]]:
        return obj if isinstance(obj, dict) else None

    def try_load(s: str) -> Optional[Dict[str, Any]]:
        s = (s or "").strip()
        if not s:
            return None
        try:
            return as_dict(json.loads(s))
        except json.JSONDecodeError:
            return None

    parsed = try_load(text)
    if parsed is not None:
        return parsed

    if "```" in text:
        rest = text
        while "```" in rest:
            i = rest.index("```")
            block = rest[i + 3 :]
            nl = block.find("\n")
            if nl >= 0:
                block = block[nl + 1 :]
            j = block.find("```")
            if j < 0:
                break
            inner = block[:j].strip()
            parsed = try_load(inner)
            if parsed is not None:
                return parsed
            rest = block[j + 3 :]

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return try_load(text[start : end + 1])
    return None


def _reasoning_model_candidates(primary: Optional[str], provider: Optional[str] = None) -> List[str]:
    """Primary model plus optional fallbacks (deduped). Uses provider-specific fallback config."""
    p = _normalize_provider(provider)
    head = (primary or _provider_reasoning_model(p)).strip()
    raw = _provider_reasoning_fallback_models(p)
    tail = [p.strip() for p in raw.split(",") if p.strip()]
    out: List[str] = []
    seen: set[str] = set()
    for m in [head] + tail:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _is_model_not_found(exc: BaseException) -> bool:
    if isinstance(exc, NotFoundError):
        return True
    if isinstance(exc, APIStatusError):
        return getattr(exc, "status_code", None) == 404
    return False


def _is_model_unavailable(exc: BaseException) -> bool:
    """True when the error means the model is not usable for this account."""
    text = str(exc).lower()
    if any(tok in text for tok in ("access_denied", "permission_denied", "not available for this account")):
        return True
    if _is_model_not_found(exc):
        return True
    if isinstance(exc, APIStatusError):
        return getattr(exc, "status_code", None) in (401, 403, 404)
    return False


def _response_output_text(response: Any) -> str:
    """Best-effort extraction of a plain text response body from OpenAI Responses API."""
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    try:
        output = getattr(response, "output", None) or []
        chunks: list[str] = []
        for item in output:
            item_type = getattr(item, "type", None) or getattr(item, "kind", None)
            if item_type not in ("message", "assistant_message", "output_message"):
                continue
            for content in getattr(item, "content", None) or []:
                ctype = getattr(content, "type", None)
                if ctype in ("output_text", "text"):
                    chunk = getattr(content, "text", None)
                    if isinstance(chunk, str) and chunk:
                        chunks.append(chunk)
        joined = "".join(chunks).strip()
        if joined:
            return joined
    except Exception:
        pass

    return ""


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", None) or 0
        return code in (408, 425, 429, 500, 502, 503, 504)
    return False


def _embedding_extra_body(input_type: Optional[str]) -> Optional[dict[str, str]]:
    """NVIDIA asymmetric QA embedders require input_type (e.g. passage vs query)."""
    if not (input_type or "").strip():
        return None
    return {"input_type": input_type.strip()}


class NVIDIANIMClient:
    """
    Async OpenAI-compatible client for the active AI provider.
    Retries transient failures with exponential backoff; never retries auth or bad requests.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.provider = _normalize_provider()
        self.provider_label = ai_provider_label(self.provider)
        self.api_key = _resolved_api_key(api_key, self.provider)
        self.base_url = _resolved_base_url(self.provider)
        self.runtime_base_url = _resolved_runtime_base_url(self.provider)
        self.reasoning_model = _provider_reasoning_model(self.provider)
        self.fast_model = _provider_fast_model(self.provider)
        self.embedding_model = _provider_embedding_model(self.provider)
        self.max_retries = max(1, int(getattr(settings, "NIM_MAX_RETRIES", 5)))
        self.backoff_min = float(getattr(settings, "NIM_RETRY_BACKOFF_MIN", 1.0))
        self.backoff_max = float(getattr(settings, "NIM_RETRY_BACKOFF_MAX", 32.0))
        self.embedding_min_interval_seconds = max(
            0.0,
            float(getattr(settings, "BEDROCK_EMBEDDING_MIN_INTERVAL_SECONDS", 1.5) or 0.0),
        )
        self._embedding_lock = threading.Lock()
        self._next_embedding_request_ts = 0.0
        self._embedding_rate_limited_until = 0.0
        timeout = float(getattr(settings, "NIM_TIMEOUT_SECONDS", 60))

        if not self.api_key:
            logger.warning("%s API key is not set — AI inference disabled.", self.provider_label)
            self.client = None
            return

        self.semaphore = asyncio.Semaphore(5)
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,
        )
        self._sync_client = None # Lazy init
        logger.info(
            "%s client ready | base=%s | reasoning=%s | fast=%s",
            self.provider_label,
            self.base_url,
            self.reasoning_model,
            self.fast_model,
        )

    def is_active(self) -> bool:
        return self.client is not None

    async def _sleep_backoff(self, attempt: int) -> None:
        delay = min(self.backoff_max, self.backoff_min * (2 ** max(0, attempt - 1)))
        await asyncio.sleep(delay)

    def _wait_for_embedding_slot(self) -> None:
        """Serialize Bedrock embedding calls to stay under RPM quotas."""
        if self.provider != "bedrock" or self.embedding_min_interval_seconds <= 0:
            return
        with self._embedding_lock:
            now = time.time()
            if now < self._embedding_rate_limited_until:
                time.sleep(self._embedding_rate_limited_until - now)
                now = time.time()
            wait_for = self._next_embedding_request_ts - now
            if wait_for > 0:
                time.sleep(wait_for)
            # Reserve the next slot before the request starts so concurrent callers queue up.
            self._next_embedding_request_ts = max(now, self._next_embedding_request_ts) + self.embedding_min_interval_seconds

    def _mark_embedding_rate_limited(self, cooldown_seconds: float = 600.0) -> None:
        if self.provider != "bedrock":
            return
        cooldown = max(60.0, float(cooldown_seconds or 0.0))
        self._embedding_rate_limited_until = max(self._embedding_rate_limited_until, time.time() + cooldown)

    def is_embedding_rate_limited(self) -> bool:
        return self.provider == "bedrock" and time.time() < self._embedding_rate_limited_until

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        audit_data: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        import time
        if not self.client:
            return None

        async with self.semaphore:
            candidates = _reasoning_model_candidates(model, self.provider)
            if self.provider == "bedrock":
                for cand_idx, use_model in enumerate(candidates):
                    for attempt in range(1, self.max_retries + 1):
                        start_time = time.time()
                        try:
                            response = await self.client.responses.create(
                                model=use_model,
                                input=messages,
                                max_output_tokens=max_tokens,
                            )
                            content = _response_output_text(response)
                            latency = time.time() - start_time
                            if not content:
                                logger.warning(
                                    "%s returned empty response text (model=%s)",
                                    self.provider_label,
                                    use_model,
                                )
                                return None
                            if json_mode:
                                parsed = _parse_json_from_content(content)
                                if parsed is None:
                                    snippet = (content or "")[:800]
                                    logger.error(
                                        "%s JSON parse failed (model=%s): %s",
                                        self.provider_label,
                                        use_model,
                                        snippet,
                                    )
                                    return None
                                if audit_data:
                                    self._log_ai_audit_file(audit_data, messages, content, parsed, latency)
                                return parsed
                            if audit_data:
                                self._log_ai_audit_file(audit_data, messages, content, {"decision": "APPROVE"}, latency)
                            return {"content": content}

                        except AuthenticationError as e:
                            if cand_idx < len(candidates) - 1 and _is_model_unavailable(e):
                                logger.warning(
                                    "%s model not available for this account (%s): %s — trying fallback %s",
                                    self.provider_label,
                                    getattr(e, "status_code", "auth"),
                                    use_model,
                                    candidates[cand_idx + 1],
                                )
                                break
                            logger.error("%s authentication failed — check API key: %s", self.provider_label, e)
                            return None
                        except APIStatusError as e:
                            if cand_idx < len(candidates) - 1 and _is_model_unavailable(e):
                                logger.warning(
                                    "%s model not available for this account (%s): %s — trying fallback %s",
                                    self.provider_label,
                                    getattr(e, "status_code", "HTTP"),
                                    use_model,
                                    candidates[cand_idx + 1],
                                )
                                break
                            if not _retryable(e) or attempt >= self.max_retries:
                                logger.error(
                                    "%s response completion failed (model=%s, attempt=%s/%s): %s",
                                    self.provider_label,
                                    use_model,
                                    attempt,
                                    self.max_retries,
                                    e,
                                )
                                return None
                            logger.warning(
                                "%s transient HTTP error (model=%s), retry %s/%s: %s",
                                self.provider_label,
                                use_model,
                                attempt,
                                self.max_retries,
                                e,
                            )
                            await self._sleep_backoff(attempt)
                        except Exception as e:
                            if cand_idx < len(candidates) - 1 and _is_model_unavailable(e):
                                logger.warning(
                                    "%s model not available for this account: %s — trying fallback %s",
                                    self.provider_label,
                                    use_model,
                                    candidates[cand_idx + 1],
                                )
                                break
                            if not _retryable(e) or attempt >= self.max_retries:
                                logger.error(
                                    "%s response completion failed (model=%s, attempt=%s/%s): %s",
                                    self.provider_label,
                                    use_model,
                                    attempt,
                                    self.max_retries,
                                    e,
                                )
                                return None
                            logger.warning(
                                "%s transient error (model=%s), retry %s/%s: %s",
                                self.provider_label,
                                use_model,
                                attempt,
                                self.max_retries,
                                e,
                            )
                            await self._sleep_backoff(attempt)
                return None

            prefer_json_schema = json_mode and bool(
                getattr(
                    settings,
                    "NIM_USE_OPENAI_JSON_RESPONSE_FORMAT",
                    False,
                )
            )

            for cand_idx, use_model in enumerate(candidates):
                async def _create(m: str, with_response_json: bool):
                    kwargs: Dict[str, Any] = {
                        "model": m,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if with_response_json:
                        kwargs["response_format"] = {"type": "json_object"}
                    return await self.client.chat.completions.create(**kwargs)

                for attempt in range(1, self.max_retries + 1):
                    start_time = time.time()
                    try:
                        used_rf = False
                        try:
                            response = await _create(use_model, prefer_json_schema)
                            used_rf = prefer_json_schema
                        except BadRequestError as e:
                            if json_mode and prefer_json_schema:
                                logger.warning(
                                    "%s rejected response_format json_object (model=%s): %s — retrying without it",
                                    self.provider_label,
                                    use_model,
                                    e,
                                )
                                response = await _create(use_model, False)
                            else:
                                logger.error("%s bad request (model=%s): %s", self.provider_label, use_model, e)
                                return None

                        content = response.choices[0].message.content
                        latency = time.time() - start_time
                        if content is None:
                            logger.warning("%s returned empty message content (model=%s)", self.provider_label, use_model)
                            return None
                        if json_mode:
                            parsed = _parse_json_from_content(content)
                            if parsed is None:
                                snippet = (content or "")[:800]
                                logger.error(
                                    "%s JSON parse failed (model=%s, response_format=%s): %s",
                                    self.provider_label,
                                    use_model,
                                    used_rf,
                                    snippet,
                                )
                                return None
                            if audit_data:
                                self._log_ai_audit_file(audit_data, messages, content, parsed, latency)
                            return parsed
                        if audit_data:
                            self._log_ai_audit_file(audit_data, messages, content, {"decision": "APPROVE"}, latency)
                        return {"content": content}

                    except AuthenticationError as e:
                        logger.error("%s authentication failed — check API key: %s", self.provider_label, e)
                        return None
                    except APIStatusError as e:
                        if _is_model_not_found(e) and cand_idx < len(candidates) - 1:
                            logger.warning(
                                "%s chat model not available for this account (404): %s — trying fallback %s",
                                self.provider_label,
                                use_model,
                                candidates[cand_idx + 1],
                            )
                            break
                        if not _retryable(e) or attempt >= self.max_retries:
                            logger.error(
                                "%s chat completion failed (model=%s, attempt=%s/%s): %s",
                                self.provider_label,
                                use_model,
                                attempt,
                                self.max_retries,
                                e,
                            )
                            return None
                        logger.warning(
                            "%s transient HTTP error (model=%s), retry %s/%s: %s",
                            self.provider_label,
                            use_model,
                            attempt,
                            self.max_retries,
                            e,
                        )
                        await self._sleep_backoff(attempt)
                    except Exception as e:
                        if not _retryable(e) or attempt >= self.max_retries:
                            logger.error(
                                "%s chat completion failed (model=%s, attempt=%s/%s): %s",
                                self.provider_label,
                                use_model,
                                attempt,
                                self.max_retries,
                                e,
                            )
                            return None
                        logger.warning(
                            "%s transient error (model=%s), retry %s/%s: %s",
                            self.provider_label,
                            use_model,
                            attempt,
                            self.max_retries,
                            e,
                        )
                        await self._sleep_backoff(attempt)

            return None

    def _log_ai_audit_file(self, audit_data: dict, messages: list, content: str, parsed: dict, latency: float):
        try:
            import datetime
            now = datetime.datetime.utcnow()
            dir_path = "/Users/mubashirhussain/Documents/Binance_bot/logs/ai_audit"
            os.makedirs(dir_path, exist_ok=True)
            filename = now.strftime("%Y-%m-%d_%H.jsonl")
            filepath = os.path.join(dir_path, filename)
            
            prompt_str = messages[0]["content"] if messages else ""
            decision = str(parsed.get("decision", "WAIT")).upper().strip()
            
            indicators = {
                "rsi": audit_data.get("rsi"),
                "macd": audit_data.get("macd"),
                "adx": audit_data.get("adx"),
                "atr": audit_data.get("atr"),
                "volume_mfi": audit_data.get("volume_mfi"),
                "volume_profile": audit_data.get("volume_profile"),
            }
            
            entry = {
                "timestamp": now.isoformat() + "Z",
                "symbol": audit_data.get("symbol"),
                "regime": audit_data.get("regime"),
                "signal": audit_data.get("signal"),
                "indicators": indicators,
                "prompt": prompt_str,
                "response": content,
                "decision": decision,
                "latency": round(latency, 3),
                "shadow_mode": getattr(settings, "AI_SHADOW_MODE", False),
            }
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.error("Failed to write AI audit log: %s", e)

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
    ) -> List[List[float]]:
        if not self.client or not texts:
            return []

        if self.provider == "bedrock":
            return await asyncio.to_thread(self.get_embeddings_sync, texts, model, input_type)

        async with self.semaphore:
            use_model = model or _provider_embedding_model(self.provider)
            extra = _embedding_extra_body(input_type)
            last_error: Optional[BaseException] = None

            for attempt in range(1, self.max_retries + 1):
                try:
                    kwargs: dict[str, Any] = {"model": use_model, "input": texts}
                    if extra:
                        kwargs["extra_body"] = extra
                    response = await self.client.embeddings.create(**kwargs)
                    return [d.embedding for d in response.data]
                except AuthenticationError as e:
                    logger.error("%s embedding auth failed: %s", self.provider_label, e)
                    return []
                except BadRequestError as e:
                    logger.error("%s embedding bad request (model=%s): %s", self.provider_label, use_model, e)
                    return []
                except Exception as e:
                    last_error = e
                    if not _retryable(e) or attempt >= self.max_retries:
                        logger.error(
                            "%s embedding failed (model=%s, attempt=%s/%s): %s",
                            self.provider_label,
                            use_model,
                            attempt,
                            self.max_retries,
                            e,
                        )
                        return []
                    logger.warning(
                        "%s embedding transient error, retry %s/%s: %s",
                        self.provider_label,
                        attempt,
                        self.max_retries,
                        e,
                    )
                    await self._sleep_backoff(attempt)

            logger.error("%s embedding exhausted retries: %s", self.provider_label, last_error)
            return []

    def get_embeddings_sync(
        self,
        texts: List[str],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
    ) -> List[List[float]]:
        """Synchronous version for RAG/LangChain thread pool workers."""
        if not self.api_key or not texts:
            return []

        if self.provider == "bedrock":
            if self.is_embedding_rate_limited():
                logger.debug("%s embeddings paused during cooldown.", self.provider_label)
                return []
            return self._bedrock_embeddings_sync(texts, model=model)

        import requests
        use_model = model or _provider_embedding_model(self.provider)
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": use_model,
            "input": texts
        }
        extra = _embedding_extra_body(input_type)
        if extra:
            payload.update(extra)

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=settings.NIM_EVAL_TIMEOUT_SECONDS)
                r.raise_for_status()
                data = r.json()
                # Sort by index just in case
                sorted_data = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
                return [d["embedding"] for d in sorted_data]
            except Exception as e:
                last_error = e
                if attempt >= self.max_retries:
                    break
                time_to_sleep = min(self.backoff_max, self.backoff_min * (2 ** (attempt - 1)))
                import time
                time.sleep(time_to_sleep)

        logger.error("%s sync embedding failed after %d retries: %s", self.provider_label, self.max_retries, last_error)
        return []

    def _bedrock_embeddings_sync(self, texts: List[str], model: Optional[str] = None) -> List[List[float]]:
        import requests
        use_model = model or _provider_embedding_model(self.provider)
        url = f"{self.runtime_base_url}/model/{use_model}/invoke"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        vectors: List[List[float]] = []

        last_error: Optional[BaseException] = None
        for text in texts:
            payload = {"inputText": text}
            for attempt in range(1, self.max_retries + 1):
                try:
                    self._wait_for_embedding_slot()
                    r = requests.post(url, headers=headers, json=payload, timeout=settings.NIM_EVAL_TIMEOUT_SECONDS)
                    r.raise_for_status()
                    data = r.json()
                    emb = data.get("embedding") or data.get("embeddings") or data.get("vector")
                    if isinstance(emb, list) and emb and isinstance(emb[0], list):
                        emb = emb[0]
                    if not isinstance(emb, list):
                        raise ValueError(f"Unexpected Bedrock embedding response: {data}")
                    vectors.append([float(x) for x in emb])
                    break
                except Exception as e:
                    last_error = e
                    status_code = getattr(getattr(e, "response", None), "status_code", None)
                    if status_code == 429 or "too many requests" in str(e).lower():
                        self._mark_embedding_rate_limited()
                        logger.warning(
                            "%s embedding rate-limited (model=%s); backing off before retrying.",
                            self.provider_label,
                            use_model,
                        )
                        return []
                    if attempt >= self.max_retries:
                        logger.error(
                            "%s embedding failed (model=%s, text=%d/%d): %s",
                            self.provider_label,
                            use_model,
                            len(vectors) + 1,
                            len(texts),
                            e,
                        )
                        return []
                    time_to_sleep = min(self.backoff_max, self.backoff_min * (2 ** (attempt - 1)))
                    import time
                    time.sleep(time_to_sleep)

        if not vectors and last_error:
            logger.error("%s Bedrock embeddings exhausted retries: %s", self.provider_label, last_error)
        return vectors

def _truncate_agent_text(text: str, max_len: int = 4000) -> str:
    s = (text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _normalize_position_review_decision(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map model output to CLOSE | HOLD | WAIT for open-position reviews."""
    if not isinstance(raw, dict):
        return {"decision": "WAIT", "confidence": 0, "reason": "Invalid response", "risk_level": "HIGH"}
    out = dict(raw)
    d = str(out.get("decision", "WAIT")).upper().strip()
    if d in ("CLOSE", "HOLD", "WAIT"):
        out["decision"] = d
        return out
    if d in ("APPROVE", "BUY", "KEEP", "STAY"):
        out["decision"] = "HOLD"
        return out
    if d in ("SELL", "EXIT", "CLOSE"):
        out["decision"] = "CLOSE"
        return out
    if d == "REJECT":
        out["decision"] = "WAIT"
        return out
    out["decision"] = "WAIT"
    return out


def _normalize_entry_decision(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure entry-path NIM output uses APPROVE | REJECT | WAIT only."""
    if not isinstance(raw, dict):
        return {"decision": "WAIT", "confidence": 0, "reason": "Invalid response", "risk_level": "HIGH"}
    out = dict(raw)
    d = str(out.get("decision", "WAIT")).upper().strip()
    if d not in ("APPROVE", "REJECT", "WAIT"):
        out["decision"] = "WAIT"
    return out


# ── Single-call NIM evaluation ────────────────────────────────────────────────


class NIMAgentCluster:
    """
    One HTTP call: structured JSON plus a single transcript for the dashboard.
    Model is ``ai_signal_eval_model_id()`` (reasoning vs fast vs explicit override).
    """

    def __init__(self, client: NVIDIANIMClient):
        self.client = client

    async def evaluate_signal_cluster(self, data: dict, rag_context: str) -> Dict[str, Any]:
        """Evaluate entry or open-position context via one AI completion."""
        if not self.client.is_active():
            return {"decision": "WAIT", "confidence": 0, "reason": "AI is not active.", "risk_level": "HIGH"}

        verdict = await self._evaluate_signal_nim(data, rag_context)
        if not isinstance(verdict, dict):
            verdict = {
                "decision": "WAIT",
                "confidence": 0,
                "reason": "AI returned an invalid response.",
                "risk_level": "HIGH",
            }
        if data.get("position_review"):
            return _normalize_position_review_decision(verdict)
        return _normalize_entry_decision(verdict)

    async def _evaluate_signal_nim(self, data: dict, rag_context: str) -> Dict[str, Any]:
        """Single chat completion: technical + context + risk + final decision as JSON."""
        rag = _truncate_agent_text((rag_context or "").strip(), 3500)
        pos = bool(data.get("position_review"))
        scan_note = ""
        if data.get("exploratory_hold"):
            scan_note = (
                "CONTEXT: Strategy bar is HOLD (no entry signal). "
                "Use APPROVE/REJECT/WAIT as whether you would favor a trade if a signal existed.\n\n"
            )

        if pos:
            dec_rule = (
                'Final "decision" MUST be exactly one of: CLOSE, HOLD, WAIT '
                "(CLOSE=exit position now, HOLD=keep, WAIT=uncertain)."
            )
        else:
            dec_rule = (
                'Final "decision" MUST be exactly one of: APPROVE, REJECT, WAIT '
                "(entry quality for this bar)."
            )

        user = f"""You are a TRADE VALIDATOR (NOT a decision maker). Your role is to VALIDATE trade quality, NOT to decide BUY/SELL.

VALIDATION CONTEXT:
- Strategy has ALREADY generated a signal: {data.get("signal")}
- Your job is to FILTER, VALIDATE, or ADJUST confidence - not replace the strategy
- Output whether this is HIGH QUALITY, MEDIUM, or LOW QUALITY setup

Structured Market Data:
- Symbol: {data.get("symbol")}
- Signal: {data.get("signal")} (from strategy)
- Regime: {data.get("regime")} (TRENDING/RANGING/HIGH_VOL)
- Strategy: {data.get("strategy")}
- Price context: RSI={data.get("rsi")}, MACD={data.get("macd")}, ADX={data.get("adx")}, ATR={data.get("atr")}
- Volume: MFI={data.get("volume_mfi")}, Profile={data.get("volume_profile")}
- Trend: EMA={data.get("ema_trend")}
- Strategy confidence: {data.get("confidence")}/100

Output ONLY valid JSON (no free text):
"quality": "HIGH | MEDIUM | LOW (how good is this setup)",
"risk": "LOW | MEDIUM | HIGH (primary risk factor)",
"decision": "APPROVE (validate), REJECT (block), or WAIT (uncertain)",
"confidence": 0-100 (your confidence in this trade)",
"confidence_adjustment": -30 to +30 (how much to adjust strategy confidence)",
"reason": "One sentence validation reason",
"risk_level": "LOW, MEDIUM, or HIGH"
{dec_rule}
{scan_note}
"""

        if pos:
            user += (
                f"OPEN POSITION: side={data.get('position_side')} entry={data.get('entry_price')} "
                f"unrealized_pct={data.get('unrealized_pnl_pct')}\n\n"
            )

        user += f"Memory / RAG (may be empty):\n{rag}\n"

        model = nim_signal_eval_model_id()
        if not model:
            return {
                "decision": "WAIT",
                "confidence": 0,
                "reason": "No AI model configured for signal eval.",
                "risk_level": "HIGH",
            }

        logger.info(
            "%s eval | %s | mode=%s | model=%s | max_tokens=%s",
            self.client.provider_label,
            data.get("symbol"),
            "position" if pos else "signal",
            model,
            _nim_signal_max_tokens(),
        )

        raw = await self.client.chat_completion(
            messages=[{"role": "user", "content": user}],
            model=model,
            temperature=0.15,
            max_tokens=_nim_signal_max_tokens(),
            json_mode=True,
            audit_data=data,
        )
        if not isinstance(raw, dict):
            return {"decision": "WAIT", "confidence": 0, "reason": "AI returned empty or invalid JSON.", "risk_level": "HIGH"}

        tech = str(raw.get("technical") or raw.get("technical_analysis") or "").strip()
        ctx = str(raw.get("context") or "").strip()
        risk = str(raw.get("risk") or raw.get("risk_analysis") or "").strip()
        analysis = str(raw.get("analysis") or "").strip()
        try:
            conf = int(round(float(raw.get("confidence", 0) or 0)))
        except (TypeError, ValueError):
            conf = 0
        conf = max(0, min(100, conf))
        decision = str(raw.get("decision", "WAIT")).upper().strip()
        reason = str(raw.get("reason") or "").strip() or "No rationale."
        risk_level = str(raw.get("risk_level", "HIGH")).upper().strip()
        if risk_level not in ("LOW", "MEDIUM", "HIGH"):
            risk_level = "HIGH"
        
        quality = str(raw.get("quality", "MEDIUM")).upper().strip()
        if quality not in ("HIGH", "MEDIUM", "LOW"):
            quality = "MEDIUM"
        
        try:
            conf_adj = int(round(float(raw.get("confidence_adjustment", 0) or 0)))
        except (TypeError, ValueError):
            conf_adj = 0
        conf_adj = max(-30, min(30, conf_adj))

        verdict: Dict[str, Any] = {
            "decision": decision,
            "confidence": conf,
            "reason": reason,
            "risk_level": risk_level,
            "quality": quality,
            "confidence_adjustment": conf_adj,
        }
        dec = decision
        conf_n = float(conf)
        header = f"VALIDATOR: {dec} ({conf_n:.0f}%) | QUALITY: {quality} | ADJUST: {conf_adj:+d} | RISK: {risk_level}\n{reason}"
        if analysis:
            detail = analysis
        else:
            detail = f"TECH: {tech}\nREGIME: {ctx}\nRISK: {risk}"
        
        full = _truncate_agent_text(f"{header}\n\n{detail}", 8000)
        verdict["agent_chat"] = [{"agent": self.client.provider_label, "content": full}]
        return verdict


def _base_url_is_nvidia_integrate_api(base: str) -> bool:
    return "integrate.api.nvidia.com" in (base or "").lower()


def ai_connectivity_probe_sync() -> bool:
    """
    Lightweight startup check.

    Performs a minimal real inference call against the active provider so startup
    only succeeds when the configured model path can actually answer.
    """
    provider = ai_provider_slug()
    key = _resolved_api_key(None, provider)
    try:
        if not key:
            return True

        probe_client = NVIDIANIMClient(api_key=key)
        probe_client.max_retries = 1

        async def _probe() -> Optional[Dict[str, Any]]:
            return await asyncio.wait_for(
                probe_client.chat_completion(
                    [{"role": "user", "content": "Reply with one word: ok"}],
                    model=ai_signal_eval_model_id(provider),
                    temperature=0.0,
                    max_tokens=1,
                    json_mode=False,
                ),
                timeout=15.0,
            )

        result = asyncio.run(_probe())
        return bool(result)
    except Exception as exc:
        logger.warning("%s connectivity probe failed (%s)", ai_provider_label(provider), exc)
        return False


nim_connectivity_probe_sync = ai_connectivity_probe_sync
