from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def broad_lexical_intent(text: str) -> str:
    text = text.lower()
    if re.search(r"refund|charged|charge|billing|payment|card|student plan|premium price", text):
        return "billing_subscription"
    if re.search(r"login|log in|password|account|facebook", text):
        return "account_access"
    if re.search(r"family|duo|student|plan|premium|subscription|invite", text):
        return "plan_management"
    if re.search(r"crash|app|update|iphone|android|ios|website|ux|error|bug", text):
        return "app_bug"
    if re.search(r"offline|play|playing|audio|sound|stream|shuffle|queue|download", text):
        return "playback_issue"
    if re.search(r"connect|speaker|bluetooth|sonos|alexa|chromecast|tv|car|device", text):
        return "device_connectivity"
    if re.search(r"playlist|library|discover weekly|release radar", text):
        return "playlist_library"
    if re.search(r"terrible|awful|worst|angry|hate|unhelpful|disappointed|unacceptable", text):
        return "feedback_complaint"
    if re.search(r"how do i|how can i|can i change|settings|username|profile|language", text):
        return "how_to_account_settings"
    if re.search(r"song|songs|album|artist|music|available|spotify|add|release|streaming", text):
        return "content_availability"
    return "unclear_or_other"


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, float]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a and b)
    fp = sum(1 for a, b in zip(y_true, y_pred) if (not a) and b)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a and not b)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/golden/golden_set.csv")
    parser.add_argument("--out", default="results/extra_baselines.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    gold_path = Path(args.gold)
    if not gold_path.is_absolute():
        gold_path = root / gold_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path

    gold = pd.read_csv(gold_path, dtype=str).fillna("")
    y_true = gold["gold_intent"].astype(str).tolist()
    y_pred = [broad_lexical_intent(text) for text in gold["customer_text"].astype(str)]
    y_esc = gold["gold_escalate"].str.lower().map({"true": True, "false": False}).tolist()

    metrics = {
        "broad_lexical_intent": {
            "accuracy": sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true),
            "macro_f1": macro_f1(y_true, y_pred),
        },
        "always_escalate": binary_metrics(y_esc, [True] * len(y_esc)),
        "never_escalate": binary_metrics(y_esc, [False] * len(y_esc)),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
