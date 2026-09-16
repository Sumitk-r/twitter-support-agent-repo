from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from support_agent.config import load_yaml
from support_agent.escalation import decide_escalation
from support_agent.intents import classify_intent
from support_agent.reply import draft_reply
from support_agent.retrieval import TfidfRetriever


class SupportAgent:
    def __init__(
        self,
        pairs: pd.DataFrame,
        brand_config: dict[str, Any],
        intent_config: dict[str, Any],
    ):
        self.pairs = pairs
        self.brand_config = brand_config
        self.intent_config = intent_config
        self.brand = str(brand_config.get("brand") or intent_config.get("brand") or "brand")
        self.retriever = TfidfRetriever(pairs)

    @classmethod
    def from_files(
        cls,
        pairs_path: str | Path,
        brand_config_path: str | Path,
        intent_config_path: str | Path,
    ) -> "SupportAgent":
        pairs = pd.read_csv(pairs_path, dtype=str).fillna("")
        return cls(
            pairs=pairs,
            brand_config=load_yaml(brand_config_path),
            intent_config=load_yaml(intent_config_path),
        )

    def run_one(
        self,
        customer_text: str,
        example_id: str | None = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        top_k = int(self.brand_config.get("retrieval", {}).get("top_k", 4))
        retrieved = self.retriever.query(customer_text, top_k=top_k)
        intent_pred = classify_intent(customer_text, self.intent_config)
        escalate, reason = decide_escalation(
            text=customer_text,
            intent=intent_pred.intent,
            confidence=intent_pred.confidence,
            retrieved=retrieved,
            brand_config=self.brand_config,
            intent_config=self.intent_config,
        )
        reply, reply_source = draft_reply(
            brand=self.brand,
            customer_text=customer_text,
            intent=intent_pred.intent,
            escalate=escalate,
            reason=reason,
            retrieved=retrieved,
            brand_config=self.brand_config,
            intent_config=self.intent_config,
            use_llm=use_llm,
        )
        return {
            "example_id": example_id,
            "customer_text": customer_text,
            "pred_intent": intent_pred.intent,
            "intent_confidence": intent_pred.confidence,
            "matched_keywords": intent_pred.matched_keywords,
            "pred_escalate": escalate,
            "escalation_reason": reason,
            "draft_reply": reply,
            "reply_source": reply_source,
            "evidence": [
                {
                    "pair_id": case.pair_id,
                    "rank": case.rank,
                    "score": case.score,
                    "customer_text": case.customer_text,
                    "reply_text": case.reply_text,
                }
                for case in retrieved
            ],
        }
