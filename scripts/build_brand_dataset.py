from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.data import extract_brand_pairs, load_twcs, write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/twcs.csv")
    parser.add_argument("--brand", default="SpotifyCares")
    parser.add_argument("--out", default="data/processed/spotifycares_pairs.csv")
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()

    df = load_twcs(ROOT / args.raw if not Path(args.raw).is_absolute() else args.raw)
    pairs = extract_brand_pairs(df, args.brand)
    if args.max_pairs:
        pairs = pairs.head(args.max_pairs)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    write_csv(pairs, out)
    print(f"Wrote {len(pairs):,} {args.brand} customer->brand pairs to {out}")


if __name__ == "__main__":
    main()
