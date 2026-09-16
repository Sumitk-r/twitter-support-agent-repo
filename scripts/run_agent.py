from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.agent import SupportAgent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/processed/spotifycares_pairs.csv")
    parser.add_argument("--input", default="data/golden/golden_set.csv")
    parser.add_argument("--brand-config", default="configs/brand.yaml")
    parser.add_argument("--intents", default="configs/intents_spotifycares.yaml")
    parser.add_argument("--out", default="results/predictions.jsonl")
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    def resolve(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else ROOT / p

    agent = SupportAgent.from_files(
        pairs_path=resolve(args.pairs),
        brand_config_path=resolve(args.brand_config),
        intent_config_path=resolve(args.intents),
    )
    inputs = pd.read_csv(resolve(args.input), dtype=str).fillna("")
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for _, row in inputs.iterrows():
            example_id = str(row.get("example_id") or row.get("customer_tweet_id") or "")
            result = agent.run_one(
                customer_text=str(row["customer_text"]),
                example_id=example_id,
                use_llm=args.use_llm,
            )
            f.write(json.dumps(result, ensure_ascii=True) + "\n")

    print(f"Wrote predictions for {len(inputs):,} examples to {out_path}")


if __name__ == "__main__":
    main()
