from __future__ import annotations

import re
from typing import Any

from support_agent.intents import get_intent_config
from support_agent.retrieval import RetrievedCase


PRIVATE_DATA_PATTERNS = [
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.I),
    re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    re.compile(r"\b(?:password|passcode|pin)\s*[:=]", re.I),
]


ANGER_TERMS = {
    "angry",
    "furious",
    "lawsuit",
    "legal",
    "hate",
    "worst",
    "terrible",
    "awful",
    "useless",
    "scam",
    "fraud",
    "stolen",
    "hacked",
}


ACCOUNT_REVIEW_PATTERNS = [
    re.compile(r"\b(?:log ?in|login|logging in|logging into|password|facebook|creds?|credentials|hacked)\b", re.I),
    re.compile(r"\b(?:account|email|address)\b.{0,60}\b(?:wrong|changed|locked|verify|verification|access|cannot|can't|cant|help)\b", re.I),
    re.compile(r"\b(?:wrong|changed|locked|verify|verification|access|cannot|can't|cant|help)\b.{0,60}\b(?:account|email|address)\b", re.I),
    re.compile(r"\baddress\b.{0,60}\baccount\b|\baccount\b.{0,60}\baddress\b", re.I),
    re.compile(
        r"\b(?:profile|country|address)\b.{0,60}\b(?:change|changed|edit|wrong|remove|cannot|can't|cant|greyed|locked|linked|unlinked|verify|verification|access)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:change|changed|edit|wrong|remove|cannot|can't|cant|greyed|locked|linked|unlinked|verify|verification|access)\b.{0,60}\b(?:profile|country|address)\b",
        re.I,
    ),
    re.compile(r"\bremove\b.{0,60}\b(?:song|track|artist)\b.{0,60}\bprofile\b", re.I),
]


BILLING_REVIEW_PATTERNS = [
    re.compile(
        r"\b(?:charged|charge|deducted|payment|paying|paid|purchased|paypal|card|transaction|receipt|refund|cancel|subscription|student discount|free trial|free account)\b",
        re.I,
    ),
    re.compile(r"\bpremium\b.{0,100}\b(?:not|never|didn'?t|doesn'?t|update|activated|showing|missing|gone|lost|free account)\b", re.I),
    re.compile(r"\b(?:not|never|didn'?t|doesn'?t|update|activated|showing|missing|gone|lost|free account)\b.{0,100}\bpremium\b", re.I),
]


PLAN_REVIEW_PATTERNS = [
    re.compile(
        r"\b(?:invite|invitation|join(?:ing)? .*family|secondary account|parent plan)\b",
        re.I,
    ),
    re.compile(r"\bfamily account\b.{0,80}\b(?:address|removed|removing|wife|mom|mother|father|living)\b", re.I),
    re.compile(r"\b(?:address|removed|removing|wife|mom|mother|father|living)\b.{0,80}\bfamily account\b", re.I),
    re.compile(r"\b(?:family|duo|student)\b.{0,60}\b(?:cannot|can't|cant|issue|problem|trouble|verify|verification|gone|lost|missing|eligib|address|payment|charged|deducted)\b", re.I),
    re.compile(r"\b(?:cannot|can't|cant|issue|problem|trouble|verify|verification|gone|lost|missing|eligib|address|payment|charged|deducted)\b.{0,60}\b(?:family|duo|student)\b", re.I),
]


DM_REVIEW_PATTERNS = [
    re.compile(r"\b(?:sent|send|check|replied|reply).*?\bdm\b|\bdm\b.*?\b(?:sent|send|check|replied|reply)\b", re.I),
    re.compile(r"\bdms?\b.{0,50}\b(?:ignored|ignores|unanswered|no response|no reply)\b|\b(?:ignored|ignores|unanswered|no response|no reply)\b.{0,50}\bdms?\b", re.I),
]


VAGUE_HELP_PATTERNS = [
    re.compile(r"^\s*(?:@\w+\s*){0,3}(?:i\s+)?need help\s*(?:@\w+\s*)*$", re.I),
    re.compile(r"^\s*(?:@\w+\s*){0,3}help\s*(?:please|pls)?\s*(?:@\w+\s*)*$", re.I),
]


SAFETY_OR_ABUSE_PATTERNS = [
    re.compile(r"\b(?:heart attack|scared|scaring|terrified|shit|fuck(?:ed|ing)?|unacceptable|worst|hateful|taking forever)\b", re.I),
    re.compile(r"\bbruh\b.*[!?]{2,}|[!?]{2,}.*\bbruh\b", re.I),
]


LIBRARY_REVIEW_PATTERNS = [
    re.compile(r"\b(?:playlist|library|saved songs|liked songs)\b.{0,60}\b(?:missing|gone|lost|deleted|disappeared|removed)\b", re.I),
    re.compile(r"\b(?:missing|gone|lost|deleted|disappeared|removed)\b.{0,60}\b(?:playlist|library|saved songs|liked songs)\b", re.I),
]


def decide_escalation(
    text: str,
    intent: str,
    confidence: float,
    retrieved: list[RetrievedCase],
    brand_config: dict[str, Any],
    intent_config: dict[str, Any],
) -> tuple[bool, str]:
    reasons: list[str] = []
    lower = text.lower()

    if any(pattern.search(text) for pattern in PRIVATE_DATA_PATTERNS):
        reasons.append("message appears to contain private data")

    configured_high_risk = set(
        brand_config.get("escalation", {}).get("high_risk_terms", [])
    )
    risk_terms = ANGER_TERMS | configured_high_risk
    matched_risk = sorted(term for term in risk_terms if re.search(rf"\b{re.escape(term)}\b", lower))
    if matched_risk:
        reasons.append(f"high-risk or high-frustration terms: {', '.join(matched_risk)}")

    if any(pattern.search(text) for pattern in ACCOUNT_REVIEW_PATTERNS):
        reasons.append("account access, profile, or verification detail requires human review")

    if any(pattern.search(text) for pattern in BILLING_REVIEW_PATTERNS):
        reasons.append("billing, subscription, payment, cancellation, or premium status requires account-specific review")

    if any(pattern.search(text) for pattern in PLAN_REVIEW_PATTERNS):
        reasons.append("plan, family, student, invite, or eligibility issue requires account-specific review")

    if any(pattern.search(text) for pattern in LIBRARY_REVIEW_PATTERNS):
        reasons.append("missing or changed library content may require account-specific review")

    if any(pattern.search(text) for pattern in DM_REVIEW_PATTERNS):
        reasons.append("customer is already in or requesting DM follow-up")

    if any(pattern.search(text) for pattern in VAGUE_HELP_PATTERNS):
        reasons.append("message asks for help but lacks enough public context")

    if any(pattern.search(text) for pattern in SAFETY_OR_ABUSE_PATTERNS):
        reasons.append("high-frustration or safety-adjacent language should be reviewed")

    threshold = float(brand_config.get("escalation", {}).get("low_confidence_threshold", 0.25))
    if confidence < threshold:
        reasons.append(f"low intent confidence ({confidence:.2f})")

    min_similarity = float(brand_config.get("retrieval", {}).get("min_similarity", 0.08))
    best_similarity = retrieved[0].score if retrieved else 0.0
    if best_similarity < min_similarity:
        reasons.append(f"no close historical match (top similarity {best_similarity:.2f})")

    cfg = get_intent_config(intent, intent_config)
    if bool(cfg.get("escalation_default", False)):
        reasons.append(str(cfg.get("escalation_reason", "intent defaults to human review")))

    if reasons:
        return True, "; ".join(dict.fromkeys(reasons))

    return False, "common low-risk issue with adequate intent confidence and similar historical cases"
