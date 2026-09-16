from __future__ import annotations

import json
import os
from typing import Any

from support_agent.intents import get_intent_config
from support_agent.retrieval import RetrievedCase


def _clip(text: str, max_chars: int = 260) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "."


def deterministic_reply(
    intent: str,
    escalate: bool,
    intent_config: dict[str, Any],
) -> str:
    cfg = get_intent_config(intent, intent_config)
    key = "reply_template_escalate" if escalate else "reply_template_auto"
    return _clip(str(cfg.get(key) or cfg.get("reply_template_escalate") or "Thanks for reaching out. Please send us more details in DM so we can help."))


def build_llm_prompt(
    brand: str,
    customer_text: str,
    intent: str,
    escalate: bool,
    reason: str,
    retrieved: list[RetrievedCase],
    brand_config: dict[str, Any],
) -> str:
    cases = []
    for case in retrieved:
        cases.append(
            {
                "rank": case.rank,
                "similarity": round(case.score, 3),
                "customer": case.customer_text,
                "brand_reply": case.reply_text,
            }
        )
    payload = {
        "brand": brand,
        "customer_text": customer_text,
        "predicted_intent": intent,
        "escalate": escalate,
        "escalation_reason": reason,
        "style_notes": brand_config.get("style_notes", []),
        "similar_historical_cases": cases,
        "rules": [
            "Draft a first public Twitter support reply.",
            "Use historical cases as grounding, but do not copy private or irrelevant details.",
            "Do not claim access to account systems.",
            "Do not promise refunds, credits, or a guaranteed fix.",
            "If escalation is true, ask the user to continue in DM or wait for a human review.",
            "Return only the reply text.",
        ],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2)


def llm_reply(
    prompt: str,
    fallback: str,
) -> tuple[str, str | None]:
    model = os.getenv("OPENAI_MODEL")
    if not os.getenv("OPENAI_API_KEY") or not model:
        return fallback, "OPENAI_API_KEY and OPENAI_MODEL are required for LLM drafting"

    try:
        from openai import OpenAI

        client = OpenAI()
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": "You draft concise, safe customer-support replies.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        text = getattr(response, "output_text", "").strip()
        return _clip(text or fallback), None
    except Exception as exc:  # pragma: no cover - optional network path
        return fallback, f"LLM drafting failed: {exc}"


def draft_reply(
    brand: str,
    customer_text: str,
    intent: str,
    escalate: bool,
    reason: str,
    retrieved: list[RetrievedCase],
    brand_config: dict[str, Any],
    intent_config: dict[str, Any],
    use_llm: bool = False,
) -> tuple[str, str]:
    fallback = deterministic_reply(intent, escalate, intent_config)
    if not use_llm:
        return fallback, "deterministic_template"

    prompt = build_llm_prompt(
        brand=brand,
        customer_text=customer_text,
        intent=intent,
        escalate=escalate,
        reason=reason,
        retrieved=retrieved,
        brand_config=brand_config,
    )
    reply, error = llm_reply(prompt, fallback)
    return reply, f"llm_with_template_fallback{': ' + error if error else ''}"
