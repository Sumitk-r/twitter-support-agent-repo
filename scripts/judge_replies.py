from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.evaluate import load_predictions
from support_agent.judge import heuristic_judge, llm_judge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="results/predictions.jsonl")
    parser.add_argument("--out", default="results/predictions_judged.jsonl")
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    def resolve(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else ROOT / p

    pred = load_predictions(resolve(args.pred)).fillna("")
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for row in pred.to_dict(orient="records"):
            judged = llm_judge(row) if args.use_llm else heuristic_judge(row)
            row.update(judged)
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"Wrote judged predictions to {out}")


if __name__ == "__main__":
    main()
