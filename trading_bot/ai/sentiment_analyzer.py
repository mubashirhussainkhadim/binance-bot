from __future__ import annotations

import asyncio
import json
import time
from typing import Optional, Dict, Any

from trading_bot.config import settings
from trading_bot.utils.logger import setup_logger
from trading_bot.ai.nvidia_nim import (
    NVIDIANIMClient,
    NIMAgentCluster,
    ai_provider_label,
    ai_reasoning_model_id,
    ai_signal_eval_model_id,
    ai_fast_model_id,
)

logger = setup_logger("AI_Insight")


def _normalize_signal_eval(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map heterogeneous model JSON keys/shapes to the schema the bot expects."""
    low = {str(k).lower().strip(): v for k, v in raw.items()}
    d_raw = low.get("decision") or low.get("verdict") or low.get("action")
    if isinstance(d_raw, str):
        decision = d_raw.strip().upper()
    elif d_raw is None:
        decision = "WAIT"
    else:
        decision = str(d_raw).strip().upper()
    if decision not in ("APPROVE", "REJECT", "WAIT", "CLOSE", "HOLD"):
        decision = "WAIT"

    conf_raw = low.get("confidence")
    try:
        confidence = int(round(float(conf_raw)))
    except (TypeError, ValueError):
        confidence = 0
    confidence = max(0, min(100, confidence))

    risk_raw = low.get("risk_level") or low.get("risk")
    if isinstance(risk_raw, str):
        risk_level = risk_raw.strip().upper()
    elif risk_raw is None:
        risk_level = "HIGH"
    else:
        risk_level = str(risk_raw).strip().upper()
    if risk_level not in ("LOW", "MEDIUM", "HIGH"):
        risk_level = "HIGH"

    reason = low.get("reason") or low.get("rationale") or low.get("summary") or ""
    if not isinstance(reason, str):
        reason = str(reason)

    return {
        "decision": decision,
        "confidence": confidence,
        "reason": reason,
        "risk_level": risk_level,
    }


class MarketInsightAI:
    def __init__(self, rag_engine=None):
        self.nim_client = NVIDIANIMClient()
        self.agent_cluster = NIMAgentCluster(self.nim_client)
        self.rag_engine = rag_engine
        self.is_active = self.nim_client.is_active()
        self.provider_label = ai_provider_label(self.nim_client.provider if hasattr(self.nim_client, "provider") else None)
        self.reasoning_model = ai_reasoning_model_id(self.nim_client.provider if hasattr(self.nim_client, "provider") else None)
        self.signal_model = ai_signal_eval_model_id(self.nim_client.provider if hasattr(self.nim_client, "provider") else None)
        self.fast_model = ai_fast_model_id(self.nim_client.provider if hasattr(self.nim_client, "provider") else None)
        
        if self.is_active:
            logger.info(
                "MarketInsightAI: %s reasoning=%s | signal eval=%s | sentiment=%s",
                self.provider_label,
                self.reasoning_model,
                self.signal_model,
                self.fast_model,
            )
        else:
            logger.warning("MarketInsightAI: %s client inactive.", self.provider_label)

    def _get_rag_context(self, ai_data: dict) -> str:
        if self.rag_engine is None:
            return ""
        try:
            return self.rag_engine.get_context_for_signal(ai_data)
        except Exception as e:
            logger.debug("RAG context fetch failed: %s", e)
            return ""

    async def get_market_sentiment(self, symbol: str, df) -> tuple[str, float, str]:
        """Analyze price action using the active AI provider."""
        if not self.is_active or df is None or df.empty:
            return "Neutral", 0.5, "AI inactive or no data."

        try:
            last = df.tail(5)
            price_data = last[['close', 'rsi', 'macd']].round(4).to_dict(orient='records')
            rag_ctx = self._get_rag_context({"symbol": symbol})
            
            messages = [
                {"role": "system", "content": (
                    "You are a professional crypto market analyst. Your goal is to provide institutional-grade market sentiment "
                    "analysis based on price action and technical indicators. Be concise but insightful."
                )},
                {"role": "user", "content": (
                    f"### Market Sentiment Analysis for {symbol}\n"
                    f"#### Price Action Data (Last 5 candles):\n{json.dumps(price_data)}\n\n"
                    f"#### Macro Context (RAG):\n{rag_ctx}\n\n"
                    "### Requirements:\n"
                    "1. Evaluate the short-term trend based on price and EMA/MACD (if available in data).\n"
                    "2. Identify potential overbought/oversold conditions using RSI.\n"
                    "3. Provide a sentiment score from 0.0 (Extremely Bearish) to 1.0 (Extremely Bullish).\n\n"
                    "Return JSON: {\"sentiment\": \"Bullish|Bearish|Neutral\", \"score\": 0.0-1.0, \"commentary\": \"Expert summary of the current market state\"}"
                )}
            ]

            result = await self.nim_client.chat_completion(
                messages=messages,
                model=ai_signal_eval_model_id(self.nim_client.provider if hasattr(self.nim_client, "provider") else None),
                json_mode=True,
            )


            if not result:
                return "Neutral", 0.5, "AI returned no result."

            low = {str(k).lower(): v for k, v in result.items()}
            raw_score = low.get("score", 0.5)
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                score = 0.5
            score = max(0.0, min(1.0, score))
            commentary = low.get("commentary") or low.get("comment") or ""
            if not isinstance(commentary, str):
                commentary = str(commentary)
            return (
                low.get("sentiment", "Neutral"),
                score,
                commentary,
            )

        except Exception as e:
            logger.error("AI Sentiment Error: %s", e)
            return "Neutral", 0.5, f"Error: {e}"

    async def evaluate_signal(self, data: dict) -> Dict[str, Any]:
        """AI-powered expert signal evaluation."""
        if not getattr(settings, "AI_ENABLED", True):
            strat_sig = data.get("signal", "HOLD")
            strat_conf = float(data.get("confidence", 50))
            return {
                "decision": "APPROVE" if strat_sig in ("BUY", "SELL") else "HOLD",
                "confidence": int(strat_conf),
                "reason": "AI_ENABLED is false; bypassing cloud AI and using pure algorithmic signals.",
                "risk_level": "LOW",
                "quality": "HIGH",
                "confidence_adjustment": 0,
                "rag_context": "",
                "agent_chat": [],
            }

        if not self.is_active:
            return {
                "decision": "WAIT",
                "confidence": 0,
                "reason": f"{self.provider_label} inactive — set the matching API key for cloud inference.",
                "risk_level": "HIGH",
            }

        try:
            rag_context = self._get_rag_context(data)

            result = await self.agent_cluster.evaluate_signal_cluster(data, rag_context)

            if not result:
                return {"decision": "WAIT", "confidence": 0, "reason": "AI evaluation failed.", "risk_level": "HIGH"}

            norm = _normalize_signal_eval(result)
            norm["rag_context"] = rag_context
            for k in ("agent_chat", "consensus"):
                if isinstance(result, dict) and k in result and result[k] is not None:
                    norm[k] = result[k]
            return norm

        except Exception as e:
            logger.exception("AI Signal Evaluation Error: %s", e)
            return {"decision": "WAIT", "confidence": 0,
                    "reason": f"AI error — holding: {e}", "risk_level": "HIGH"}
