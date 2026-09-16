# Data

Place the Kaggle `Customer Support on Twitter` CSV here:

```text
data/raw/twcs.csv
```

Expected columns:

```text
tweet_id, author_id, inbound, created_at, text, response_tweet_id, in_response_to_tweet_id
```

The repo also includes `examples/toy_twcs.csv` so the pipeline can be smoke-tested without the full Kaggle file.
