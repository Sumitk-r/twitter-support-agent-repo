from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    matched_keywords: list[str]


def _intent_lookup(intent_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {intent["name"]: intent for intent in intent_config["intents"]}


def _keyword_matches(text: str, keyword: str) -> bool:
    needle = keyword.lower().strip()
    if not needle:
        return False
    escaped = re.escape(needle)
    prefix = r"(?<![a-z0-9_])" if needle[0].isalnum() else ""
    suffix = r"(?![a-z0-9_])" if needle[-1].isalnum() else ""
    return bool(re.search(f"{prefix}{escaped}{suffix}", text))


PRIORITY_RULES: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "billing_subscription",
        [
            re.compile(r"\b(?:charged|charges|charge|deducted|payment|paying|paid|purchased|paypal|card|transaction|receipt|refund|cancel|subscription|discount)\b", re.I),
            re.compile(r"\b(?:free trial|free account)\b", re.I),
            re.compile(r"\b(?:full|student|premium|prem)\b.{0,40}\bprice\b|\bprice\b.{0,40}\b(?:student|premium|prem)\b", re.I),
            re.compile(r"\bpremium\b.{0,100}\b(?:not|never|didn'?t|doesn'?t|update|activated|showing|missing|gone|lost|free account)\b", re.I),
        ],
    ),
    (
        "account_access",
        [
            re.compile(r"\b(?:log ?in|login|logging in|logging into|password|creds?|credentials|hacked|facebook)\b", re.I),
            re.compile(r"\b(?:changed|wrong|locked|verify|verification|access)\b.{0,60}\b(?:account|email)\b|\b(?:account|email)\b.{0,60}\b(?:changed|wrong|locked|verify|verification|access)\b", re.I),
        ],
    ),
    (
        "plan_management",
        [
            re.compile(r"\b(?:family plan|premium family|family account|student plan|student account|duo|invite|invitation|join(?:ing)? .*family)\b", re.I),
            re.compile(r"\bchange\b.{0,40}\b(?:student|family|duo|premium)\b|\b(?:student|family|duo|premium)\b.{0,40}\bplan\b", re.I),
        ],
    ),
    (
        "app_bug",
        [
            re.compile(r"\b(?:website|web site|site|app|application|osx|ios|iphone|android|update|updating|crashed|crash|reinstalled|buggy|unusable|slow|broken|not working|ux|ad free|ad-free)\b", re.I),
            re.compile(r"\b(?:plus|search|library)\b.{0,40}\b(?:doesn'?t|not working|not rendering|confusing|broken)\b", re.I),
        ],
    ),
    (
        "device_connectivity",
        [
            re.compile(r"\b(?:car|speaker|speakers|bluetooth|chromecast|alexa|sonos|smart tv|console|device)\b", re.I),
        ],
    ),
    (
        "how_to_account_settings",
        [
            re.compile(r"\b(?:how do i|how can i|can i change|change the default|customer service phone number|settings|notifications|privacy)\b", re.I),
            re.compile(r"\b(?:stop|block)\b.{0,50}\b(?:artist|artists|suggestions|recommendations)\b", re.I),
            re.compile(r"\btop artists\b", re.I),
        ],
    ),
    (
        "content_availability",
        [
            re.compile(r"\b(?:any plans to add|when can we get|when will|still waiting|can we get|please add|please put|put this|available|unavailable|not avail|not available|missing album|missing song)\b", re.I),
            re.compile(r"\b(?:song|songs|track|tracks|album|albums|artist|artists|remix|music|catalog|playlist)\b.{0,80}\b(?:on spotify|streaming|available|unavailable|add|added|removed|missing|get|have)\b", re.I),
            re.compile(r"\b(?:stream|streaming)\b.{0,80}\b(?:spotify|track|tracks|album|song|songs|artist|artists)\b", re.I),
        ],
    ),
    (
        "feedback_complaint",
        [
            re.compile(r"\b(?:angry|annoyed|terrible|awful|useless|hate|hateful|worst|disappointed|complaint|unhelpful|hard to reach|ignores|ignored|sucks|taking forever|heart attack|scaring|disrespect)\b", re.I),
            re.compile(r"\bliterally do the opposite\b", re.I),
        ],
    ),
]


def classify_intent(text: str, intent_config: dict[str, Any]) -> IntentPrediction:
    lower = f" {text.lower()} "
    best_name = intent_config.get("default_intent", "unclear_or_other")
    best_matches: list[str] = []
    best_score = 0

    for intent_name, patterns in PRIORITY_RULES:
        matched = [pattern.pattern for pattern in patterns if pattern.search(text)]
        if matched:
            confidence = min(0.95, 0.55 + (0.10 * len(matched)))
            return IntentPrediction(intent_name, confidence, matched[:3])

    for intent in intent_config["intents"]:
        matches = []
        for keyword in intent.get("keywords", []):
            if _keyword_matches(lower, keyword):
                matches.append(keyword)
        score = len(matches)
        if score > best_score:
            best_name = intent["name"]
            best_matches = matches
            best_score = score

    if best_score == 0:
        return IntentPrediction(best_name, 0.0, [])
    confidence = min(0.95, 0.35 + (0.15 * best_score))
    return IntentPrediction(best_name, confidence, best_matches)


def get_intent_config(intent_name: str, intent_config: dict[str, Any]) -> dict[str, Any]:
    lookup = _intent_lookup(intent_config)
    if intent_name in lookup:
        return lookup[intent_name]
    return lookup[intent_config.get("default_intent", "unclear_or_other")]


def weak_label_dataframe(df: pd.DataFrame, intent_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for text in df["customer_text"].fillna(""):
        pred = classify_intent(text, intent_config)
        rows.append(
            {
                "suggested_intent": pred.intent,
                "suggested_intent_confidence": pred.confidence,
                "suggested_intent_keywords": "|".join(pred.matched_keywords),
            }
        )
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
