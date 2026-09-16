from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.config import load_yaml
from support_agent.intents import classify_intent, get_intent_config


REASON_BY_INTENT = {
    "account_access": "Account access issue requires verification or private account details.",
    "billing_subscription": "Billing/refund issue requires account-specific review.",
    "plan_management": "General plan question is usually safe unless account-specific details are needed.",
    "app_bug": "Public app troubleshooting is safe to auto-handle.",
    "playback_issue": "Public playback troubleshooting is safe to auto-handle.",
    "playlist_library": "Missing playlist/library content may require account-specific review.",
    "device_connectivity": "Public device connection troubleshooting is safe to auto-handle.",
    "content_availability": "Catalog or content availability can usually be answered generally.",
    "feedback_complaint": "High-frustration complaint should be reviewed by a human.",
    "how_to_account_settings": "General account/settings how-to question is usually safe to auto-handle.",
    "unclear_or_other": "Issue is unclear or outside the supported intent set, so human review is safer.",
}

ESCALATE_BY_INTENT = {
    "account_access": True,
    "billing_subscription": True,
    "plan_management": False,
    "app_bug": False,
    "playback_issue": False,
    "playlist_library": True,
    "device_connectivity": False,
    "content_availability": False,
    "feedback_complaint": True,
    "how_to_account_settings": False,
    "unclear_or_other": True,
}

PRIVATE_OR_HIGH_RISK = [
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.I),
    re.compile(r"\b(?:password|passcode|pin)\b", re.I),
    re.compile(r"\b(?:hacked|fraud|scam|stolen|refund|charged|chargeback|lawsuit|legal)\b", re.I),
]

CONTENT_HINTS = re.compile(
    r"\b(song|songs|album|artist|playlist|release|available|unavailable|catalog|music|track|tracks|audiobook|audiobooks|add this|on spotify)\b",
    re.I,
)
HOWTO_HINTS = re.compile(r"\b(how do i|how can i|change|username|settings|profile)\b", re.I)
APP_HINTS = re.compile(r"\b(app|crash|bug|error|update|install|loading|freeze|cache|iphone|android|ios)\b", re.I)
PLAYBACK_HINTS = re.compile(r"\b(play|playing|offline|buffer|skip|stream|audio|sound)\b", re.I)
DEVICE_HINTS = re.compile(r"\b(connect|speaker|bluetooth|sonos|alexa|chromecast|tv|car|device)\b", re.I)
COMPLAINT_HINTS = re.compile(r"\b(terrible|awful|worst|angry|annoyed|hate|nobody|no one|useless)\b", re.I)


def refine_intent(text: str, suggested: str, intent_config: dict) -> str:
    predicted = classify_intent(text, intent_config).intent
    intent = suggested or predicted
    text_lower = text.lower()

    if COMPLAINT_HINTS.search(text):
        return "feedback_complaint"
    if any(pattern.search(text) for pattern in PRIVATE_OR_HIGH_RISK):
        if re.search(r"\b(refund|charged|chargeback|billing|payment|premium)\b", text_lower):
            return "billing_subscription"
        if re.search(r"\b(password|hacked|login|log in|account)\b", text_lower):
            return "account_access"
    if APP_HINTS.search(text):
        return "app_bug"
    if DEVICE_HINTS.search(text):
        return "device_connectivity"
    if HOWTO_HINTS.search(text):
        return "how_to_account_settings"
    if PLAYBACK_HINTS.search(text):
        return "playback_issue"
    if CONTENT_HINTS.search(text):
        if "playlist" in text_lower and re.search(r"\b(missing|deleted|disappeared|lost)\b", text_lower):
            return "playlist_library"
        return "content_availability"
    if re.search(r"\b(waiting for the day|when can we get|any plans to add|please add)\b", text_lower):
        return "content_availability"
    if intent == "plan_management" and not re.search(r"\b(plan|family|duo|student|premium|invite|subscription)\b", text_lower):
        return "content_availability" if CONTENT_HINTS.search(text) else "unclear_or_other"
    if intent not in {item["name"] for item in intent_config["intents"]}:
        return predicted
    return intent


def decide_label(text: str, intent: str, intent_config: dict) -> tuple[bool, str]:
    escalate = ESCALATE_BY_INTENT.get(intent, True)
    reason = REASON_BY_INTENT.get(intent) or get_intent_config(intent, intent_config).get(
        "escalation_reason", "Follow escalation policy."
    )
    if any(pattern.search(text) for pattern in PRIVATE_OR_HIGH_RISK):
        if intent in {"app_bug", "playback_issue", "device_connectivity", "content_availability", "how_to_account_settings"}:
            escalate = True
            reason = "Contains high-risk or private/account-specific terms, so human review is safer."
    return escalate, reason


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/golden/golden_candidates.csv")
    parser.add_argument("--intents", default="configs/intents_spotifycares.yaml")
    parser.add_argument("--out", default="data/golden/golden_set_draft_150.csv")
    parser.add_argument("--n", type=int, default=150)
    args = parser.parse_args()

    input_path = ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    intent_path = ROOT / args.intents if not Path(args.intents).is_absolute() else Path(args.intents)
    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)

    df = pd.read_csv(input_path, dtype=str).fillna("")
    intent_config = load_yaml(intent_path)
    draft = df.head(args.n).copy()

    gold_intents = []
    gold_escalates = []
    reasons = []
    notes = []
    for _, row in draft.iterrows():
        text = str(row["customer_text"])
        suggested = str(row.get("suggested_intent", ""))
        intent = refine_intent(text, suggested, intent_config)
        escalate, reason = decide_label(text, intent, intent_config)
        gold_intents.append(intent)
        gold_escalates.append("true" if escalate else "false")
        reasons.append(reason)
        notes.append("Draft label from helper script. Human reviewer should verify.")

    draft["gold_intent"] = gold_intents
    draft["gold_escalate"] = gold_escalates
    draft["escalation_reason"] = reasons
    draft["label_notes"] = notes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    draft.to_csv(out_path, index=False)
    print(f"Wrote {len(draft)} draft-labelled rows to {out_path}")


if __name__ == "__main__":
    main()
