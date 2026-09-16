from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "tweet_id",
    "author_id",
    "inbound",
    "created_at",
    "text",
    "response_tweet_id",
    "in_response_to_tweet_id",
}


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "t", "yes", "y"}


def load_twcs(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["inbound_bool"] = df["inbound"].map(_as_bool)
    df["tweet_id"] = df["tweet_id"].astype(str)
    df["in_response_to_tweet_id"] = df["in_response_to_tweet_id"].astype(str)
    return df


def extract_brand_pairs(df: pd.DataFrame, brand: str) -> pd.DataFrame:
    """Return first-response customer -> brand pairs for one brand."""
    replies = df[
        (~df["inbound_bool"])
        & (df["author_id"].str.lower() == brand.lower())
        & (df["in_response_to_tweet_id"].str.len() > 0)
    ].copy()

    customers = df[df["inbound_bool"]].copy()
    customers = customers[
        ["tweet_id", "author_id", "created_at", "text", "response_tweet_id"]
    ].rename(
        columns={
            "tweet_id": "customer_tweet_id",
            "author_id": "customer_author_id",
            "created_at": "customer_created_at",
            "text": "customer_text",
            "response_tweet_id": "customer_response_tweet_id",
        }
    )

    replies = replies[
        ["tweet_id", "author_id", "created_at", "text", "in_response_to_tweet_id"]
    ].rename(
        columns={
            "tweet_id": "reply_tweet_id",
            "author_id": "brand",
            "created_at": "reply_created_at",
            "text": "reply_text",
            "in_response_to_tweet_id": "customer_tweet_id",
        }
    )

    pairs = replies.merge(customers, on="customer_tweet_id", how="inner")
    if pairs.empty:
        return pairs

    pairs = pairs.sort_values(["customer_tweet_id", "reply_created_at", "reply_tweet_id"])
    pairs = pairs.drop_duplicates("customer_tweet_id", keep="first")
    pairs.insert(0, "pair_id", pairs["reply_tweet_id"].map(lambda x: f"pair_{x}"))
    return pairs[
        [
            "pair_id",
            "brand",
            "customer_tweet_id",
            "reply_tweet_id",
            "customer_author_id",
            "customer_created_at",
            "reply_created_at",
            "customer_text",
            "reply_text",
        ]
    ].reset_index(drop=True)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
