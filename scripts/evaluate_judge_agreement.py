from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.evaluate import accuracy_score, cohen_kappa_score, parse_bool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="data/golden/reply_judge_agreement_sample_60.csv")
    parser.add_argument("--out", default="results/judge_agreement.json")
    args = parser.parse_args()

    def resolve(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else ROOT / p

    sample = pd.read_csv(resolve(args.sample), dtype=str).fillna("")
    valid = (
        sample["human_reply_acceptable"].astype(str).str.len() > 0
    ) & (sample["judge_acceptable"].astype(str).str.len() > 0)
    judged = sample.loc[valid].copy()
    human = judged["human_reply_acceptable"].map(parse_bool)
    judge = judged["judge_acceptable"].map(parse_bool)

    tp = int(((human == True) & (judge == True)).sum())
    tn = int(((human == False) & (judge == False)).sum())
    fp = int(((human == False) & (judge == True)).sum())
    fn = int(((human == True) & (judge == False)).sum())

    metrics = {
        "n": int(len(judged)),
        "agreement": float(accuracy_score(human, judge)),
        "cohen_kappa": float(cohen_kappa_score(human, judge)),
        "confusion_matrix": {
            "labels": ["human_false", "human_true"],
            "judge_false_human_false": tn,
            "judge_true_human_false": fp,
            "judge_false_human_true": fn,
            "judge_true_human_true": tp,
        },
    }

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
