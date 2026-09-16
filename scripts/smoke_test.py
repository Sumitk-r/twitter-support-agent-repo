from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> None:
    print("$", " ".join(args))
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    py = sys.executable
    run(
        [
            py,
            "scripts/build_brand_dataset.py",
            "--raw",
            "examples/toy_twcs.csv",
            "--brand",
            "SpotifyCares",
            "--out",
            "data/processed/toy_spotifycares_pairs.csv",
        ]
    )
    run(
        [
            py,
            "scripts/run_agent.py",
            "--pairs",
            "data/processed/toy_spotifycares_pairs.csv",
            "--input",
            "examples/toy_golden.csv",
            "--out",
            "results/toy_predictions.jsonl",
        ]
    )
    run(
        [
            py,
            "scripts/judge_replies.py",
            "--pred",
            "results/toy_predictions.jsonl",
            "--out",
            "results/toy_predictions_judged.jsonl",
        ]
    )
    run(
        [
            py,
            "scripts/evaluate.py",
            "--gold",
            "examples/toy_golden.csv",
            "--pred",
            "results/toy_predictions_judged.jsonl",
            "--out",
            "results/toy_metrics.json",
        ]
    )


if __name__ == "__main__":
    main()
