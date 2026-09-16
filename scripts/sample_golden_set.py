from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.config import load_yaml
from support_agent.data import write_csv
from support_agent.intents import weak_label_dataframe


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    groups = list(df.groupby("suggested_intent", dropna=False))
    per_group = max(1, n // max(1, len(groups)))
    chunks = []
    for _, group in groups:
        chunks.append(group.sample(n=min(per_group, len(group)), random_state=seed))
    sampled = pd.concat(chunks).drop_duplicates("pair_id")
    if len(sampled) < n:
        remaining = df[~df["pair_id"].isin(sampled["pair_id"])]
        fill = remaining.sample(n=n - len(sampled), random_state=seed)
        sampled = pd.concat([sampled, fill])
    return sampled.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/processed/spotifycares_pairs.csv")
    parser.add_argument("--intents", default="configs/intents_spotifycares.yaml")
    parser.add_argument("--out", default="data/golden/golden_candidates.csv")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    pairs_path = ROOT / args.pairs if not Path(args.pairs).is_absolute() else Path(args.pairs)
    pairs = pd.read_csv(pairs_path, dtype=str).fillna("")
    intent_config = load_yaml(ROOT / args.intents if not Path(args.intents).is_absolute() else args.intents)
    labelled = weak_label_dataframe(pairs, intent_config)
    sampled = stratified_sample(labelled, args.n, args.seed)
    sampled.insert(0, "example_id", [f"gold_{i:04d}" for i in range(1, len(sampled) + 1)])
    sampled = sampled.rename(columns={"reply_text": "historical_reply"})
    sampled["gold_intent"] = ""
    sampled["gold_escalate"] = ""
    sampled["escalation_reason"] = ""
    sampled["human_reply_acceptable"] = ""
    sampled["label_notes"] = ""
    keep = [
        "example_id",
        "pair_id",
        "customer_tweet_id",
        "customer_text",
        "historical_reply",
        "suggested_intent",
        "suggested_intent_confidence",
        "suggested_intent_keywords",
        "gold_intent",
        "gold_escalate",
        "escalation_reason",
        "human_reply_acceptable",
        "label_notes",
    ]
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    write_csv(sampled[keep], out)
    print(f"Wrote {len(sampled):,} candidate labels to {out}")


if __name__ == "__main__":
    main()
