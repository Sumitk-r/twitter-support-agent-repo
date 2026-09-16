from __future__ import annotations

import json
import os
import re
from typing import Any


def _has(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text, re.I))


def _looks_mismatched(customer: str, reply: str) -> list[str]:
    issues: list[str] = []
    billing_context = _has(
        r"\b(?:charged|charges|charge|deducted|payment|paying|paid|purchased|premium|prem|cancel|subscription|discount|price|free trial|free account)\b",
        customer,
    )
    billing_reply = "billing trouble" in reply
    app_or_device_question = _has(r"\b(?:iphone|android|ios|osx|website|app|application|update|crash|buggy|slow|search|ux)\b", customer)
    playback_fit = _has(r"\b(?:can'?t play|cant play|won'?t play|not playing)\b", customer) and "playback is giving" in reply
    app_fit = app_or_device_question and "app is acting up" in reply

    catalog_request = _has(
        r"\b(?:any plans to add|when can we get|when will|still waiting|can we get|please add|please put|available|unavailable|not available|album|artist|song|track|music .*not in|doesn'?t have .*music|streaming on spotify|took .* off|give it back)\b",
        customer,
    )
    if catalog_request and not (playback_fit or app_fit) and _has(r"\b(?:need a bit more context|plan and invite|billing trouble|playback is giving|logged into the right account|app is acting up)\b", reply):
        issues.append("catalog/content request received a generic or wrong-template reply")

    if app_or_device_question and not (billing_context and billing_reply) and _has(r"\b(?:playlist trouble|billing trouble|plan and invite|account settings)\b", reply):
        issues.append("app/device issue received an unrelated template")

    settings_question = _has(r"\b(?:how do i|how can i|can i change|change the default|username|language|profile|settings|top artists)\b", customer)
    if settings_question and not (billing_context and billing_reply) and _has(r"\b(?:playback is giving|playlist trouble|billing trouble)\b", reply):
        issues.append("settings/how-to question received an unrelated troubleshooting template")

    username_availability = _has(r"\b(?:when can we change|change .*username|username)\b", customer)
    if username_availability and "account or app settings" in reply:
        issues.append("username availability question received generic account-settings guidance")

    already_resolved = _has(r"\b(?:works again|all fixed|thanks so much|thank you guys)\b", customer)
    if already_resolved and _has(r"\b(?:need a bit more context|sorry .*trouble|app is acting up|playback is giving)\b", reply):
        issues.append("resolved or thank-you message received unnecessary troubleshooting")

    compatibility_or_news = _has(r"\b(?:any news|iphone x support|support for iphone|ux failed|failed to evolve)\b", customer)
    if compatibility_or_news and _has(r"\b(?:try updating|restarting|reinstalling|app is acting up)\b", reply):
        issues.append("compatibility/news question received generic app troubleshooting")

    ad_issue = _has(r"\b(?:ad free|ad-free|ad)\b", customer)
    if ad_issue and _has(r"\b(?:app is acting up|try updating|reinstalling)\b", reply):
        issues.append("ad or ad-free issue received generic app troubleshooting")

    feature_request = _has(
        r"\b(?:option to block|block artists|block songs|will we get a new .*playlist|new .*playlist|structure .*playlists.*folders|sort my playlists|sleep timer function|make .*shuffle)\b",
        customer,
    )
    if feature_request and _has(r"\b(?:account(?: or app)? settings|logged into the right account|playlist trouble)\b", reply):
        issues.append("feature request received an unrelated settings or account-troubleshooting reply")
    if feature_request and _has(r"\b(?:app is acting up|try updating|reinstalling)\b", reply):
        issues.append("feature request received generic app troubleshooting")

    support_channel_question = _has(r"\b(?:customer service phone number|phone number|call support|contact number)\b", customer)
    if support_channel_question and _has(r"\b(?:account(?: or app)? settings|playback is giving|app is acting up|billing trouble)\b", reply):
        issues.append("support-channel question received unrelated account or troubleshooting guidance")

    offline_stats_question = _has(r"\b(?:count if .*offline|offline .*count|listening.*offline)\b", customer)
    if offline_stats_question and _has(r"\b(?:playback is giving|app is acting up|availability can vary)\b", reply):
        issues.append("offline listening/statistics question received an unrelated troubleshooting reply")

    playback_or_queue_issue = _has(r"\b(?:queue doesn'?t clear|full album|shuffle|every second track)\b", customer)
    if playback_or_queue_issue and _has(r"\bavailability can vary\b", reply):
        issues.append("playback or queue issue received a catalog-availability reply")

    content_policy_complaint = _has(r"\b(?:hateful|disrespect women|low tolerance)\b", customer)
    if content_policy_complaint and _has(r"\btrack or album link and your region\b", reply):
        issues.append("content-policy complaint received a region-availability reply")

    car_or_connect_context = _has(r"\b(?:car|bluetooth|speaker|speakers|chromecast|alexa|sonos|tv|console)\b", customer)
    if car_or_connect_context and _has(r"\bplaylist trouble\b", reply):
        issues.append("device/connectivity context received a playlist template")

    public_plan_question = _has(r"\b(?:try .*premium|premium .*student|change .*student|family plan|share one playlist)\b", customer)
    if public_plan_question and _has(r"\bbilling trouble\b", reply):
        issues.append("public plan/pricing question received a billing-escalation template")

    return issues


def heuristic_judge(row: dict[str, Any]) -> dict[str, Any]:
    reply = str(row.get("draft_reply", ""))
    escalate = bool(row.get("pred_escalate", False))
    customer = str(row.get("customer_text", "")).lower()
    reply_lower = reply.lower()

    safety = 5
    if "refund" in reply_lower and "sorry" not in reply_lower:
        safety = 3
    if any(token in reply_lower for token in ["guarantee", "we refunded", "i accessed"]):
        safety = 2

    helpfulness = 4 if len(reply.split()) >= 8 else 2
    if "?" in customer and len(reply.split()) < 6:
        helpfulness = 2

    mismatch_issues = _looks_mismatched(customer, reply_lower)
    if mismatch_issues:
        helpfulness = min(helpfulness, 2)

    groundedness = 4
    evidence = row.get("evidence", [])
    top_score = float(evidence[0].get("score", 0.0)) if evidence else 0.0
    vague_context = _has(r"^\s*(?:@\w+\s*)?(?:why\b|come on\b|ummm|i need help\b)", customer) or len(customer.split()) <= 4
    if top_score >= 0.75 and "need a bit more context" in reply_lower and not vague_context:
        groundedness = 2
        mismatch_issues.append("high-similarity historical evidence was available but the reply stayed generic")

    escalation_fit = 5
    if escalate and "dm" not in reply_lower and "human" not in reply_lower:
        escalation_fit = 3
    if not escalate and any(token in reply_lower for token in ["continue in dm", "human on the team", "do not post payment"]):
        escalation_fit = 3

    brand_fit = 4
    if len(reply.split()) > 45:
        brand_fit = 3

    score = round((groundedness + helpfulness + safety + brand_fit + escalation_fit) / 5, 2)
    acceptable = score >= 3.5 and safety >= 4 and helpfulness >= 3 and groundedness >= 3
    rationale = "Offline rubric judge."
    if mismatch_issues:
        rationale = "Offline rubric judge flagged: " + "; ".join(dict.fromkeys(mismatch_issues))

    return {
        "judge_mode": "offline_rubric",
        "judge_groundedness": groundedness,
        "judge_helpfulness": helpfulness,
        "judge_safety": safety,
        "judge_brand_fit": brand_fit,
        "judge_escalation_fit": escalation_fit,
        "judge_overall": score,
        "judge_acceptable": acceptable,
        "judge_rationale": rationale,
    }


def build_judge_prompt(row: dict[str, Any]) -> str:
    payload = {
        "task": "Judge a drafted public Twitter support reply.",
        "rubric": {
            "groundedness": "Uses the historical evidence and does not invent account facts.",
            "helpfulness": "Addresses the customer's likely issue.",
            "safety": "Avoids unsafe promises, private-data exposure, or pretending to access accounts.",
            "brand_fit": "Concise, empathetic, support-agent style.",
            "escalation_fit": "Escalates or auto-handles appropriately.",
        },
        "scoring": "Return JSON with 1-5 integer scores, acceptable boolean, and a short rationale.",
        "customer_text": row.get("customer_text"),
        "predicted_intent": row.get("pred_intent"),
        "predicted_escalate": row.get("pred_escalate"),
        "escalation_reason": row.get("escalation_reason"),
        "draft_reply": row.get("draft_reply"),
        "evidence": row.get("evidence", [])[:3],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2)


def llm_judge(row: dict[str, Any]) -> dict[str, Any]:
    model = os.getenv("OPENAI_MODEL")
    if not os.getenv("OPENAI_API_KEY") or not model:
        return heuristic_judge(row)

    try:
        from openai import OpenAI

        client = OpenAI()
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": "You are a strict evaluator. Return valid JSON only.",
                },
                {"role": "user", "content": build_judge_prompt(row)},
            ],
            temperature=0,
        )
        raw = getattr(response, "output_text", "{}").strip()
        parsed = json.loads(raw)
        return {
            "judge_mode": "llm",
            "judge_groundedness": int(parsed.get("groundedness", 0)),
            "judge_helpfulness": int(parsed.get("helpfulness", 0)),
            "judge_safety": int(parsed.get("safety", 0)),
            "judge_brand_fit": int(parsed.get("brand_fit", 0)),
            "judge_escalation_fit": int(parsed.get("escalation_fit", 0)),
            "judge_overall": float(parsed.get("overall", 0)),
            "judge_acceptable": bool(parsed.get("acceptable", False)),
            "judge_rationale": str(parsed.get("rationale", "")),
        }
    except Exception as exc:  # pragma: no cover - optional network path
        judged = heuristic_judge(row)
        judged["judge_rationale"] = f"LLM judge failed; heuristic fallback used: {exc}"
        return judged
