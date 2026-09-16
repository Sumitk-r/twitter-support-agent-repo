from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.evaluate import evaluate_predictions, load_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/golden/golden_set.csv")
    parser.add_argument("--pred", default="results/predictions.jsonl")
    parser.add_argument("--out", default="results/metrics.json")
    args = parser.parse_args()

    def resolve(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else ROOT / p

    gold = pd.read_csv(resolve(args.gold), dtype=str).fillna("")
    pred = load_predictions(resolve(args.pred)).fillna("")
    metrics = evaluate_predictions(gold, pred)

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
