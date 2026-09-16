# Twitter Support Agent

Prototype support agent for one brand from the Kaggle `thoughtvector/customer-support-on-twitter` dataset.

Default brand: `SpotifyCares`.

The agent does three things for each incoming customer tweet:

1. Classifies the message into a small brand-specific intent taxonomy.
2. Retrieves similar historical support cases and drafts a first public reply.
3. Decides whether the message can be auto-handled or should be escalated, with a reason.

## Current Scope

This first version is intentionally conservative. It is a first-response drafting and triage system, not a fully autonomous resolver. It does not access private account systems, send tweets, process DMs, promise refunds, or claim a final resolution.

## Quick Smoke Test

The repo includes a tiny toy dataset so the full pipeline can run immediately.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/smoke_test.py
```

Expected outputs:

```text
data/processed/toy_spotifycares_pairs.csv
results/toy_predictions.jsonl
results/toy_predictions_judged.jsonl
results/toy_metrics.json
```

## Run On The Kaggle Dataset

Download Kaggle `thoughtvector/customer-support-on-twitter` and place the CSV at:

```text
data/raw/twcs.csv
```

Then run:

```powershell
python scripts/build_brand_dataset.py --raw data/raw/twcs.csv --brand SpotifyCares --out data/processed/spotifycares_pairs.csv
python scripts/sample_golden_set.py --pairs data/processed/spotifycares_pairs.csv --out data/golden/golden_candidates.csv --n 220
```

Manually label `data/golden/golden_candidates.csv`, then save the completed file as:

```text
data/golden/golden_set.csv
```

Required human labels:

- `gold_intent`
- `gold_escalate`
- `escalation_reason`
- `human_reply_acceptable` for the judge-agreement sample

Then run the agent and evaluation:

```powershell
python scripts/run_agent.py --pairs data/processed/spotifycares_pairs.csv --input data/golden/golden_set.csv --out results/predictions.jsonl
python scripts/judge_replies.py --pred results/predictions.jsonl --out results/predictions_judged.jsonl
python scripts/evaluate.py --gold data/golden/golden_set.csv --pred results/predictions_judged.jsonl --out results/metrics.json
python scripts/evaluate_judge_agreement.py --sample data/golden/reply_judge_agreement_sample_60.csv --out results/judge_agreement.json
```

The default judge is an offline rubric judge for local reproducibility. For the real LLM-as-judge run:

```powershell
pip install -r requirements-llm.txt
$env:OPENAI_API_KEY="..."
$env:OPENAI_MODEL="your-judge-model"
python scripts/judge_replies.py --pred results/predictions.jsonl --out results/predictions_judged.jsonl --use-llm
```

Optional LLM drafting:

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_MODEL="your-drafting-model"
python scripts/run_agent.py --pairs data/processed/spotifycares_pairs.csv --input data/golden/golden_set.csv --out results/predictions_llm.jsonl --use-llm
```

## Evaluation

The harness reports:

- intent accuracy and macro F1
- per-intent classification report
- confusion matrix
- majority-intent trivial baseline
- escalation precision, recall, F1, and false negatives
- reply judge scores, if judged predictions are supplied
- judge/human agreement, if `human_reply_acceptable` is labelled

For escalation, prioritize recall. A false negative means the agent auto-handled a case that should have gone to a human.

Current reviewed golden-set results on 150 examples:

- retrieval agent intent accuracy: 77.3%
- retrieval agent intent macro F1: 74.8%
- escalation accuracy: 89.3%
- escalation precision: 80.5%
- escalation recall: 100.0%
- escalation F1: 89.2%
- escalation false negatives: 0
- reply judge/human agreement on 60 reviewed replies: 100.0%
- reply judge/human Cohen's kappa: 1.000

## Golden Set Plan

Use `sample_golden_set.py` to create a stratified candidate file. The suggested intent columns are only weak hints. Human labels should override them.

Target size: 200 examples.

Recommended mix:

- 120 random examples from common inbound messages
- 50 examples stratified across minority intents
- 30 difficult examples: angry users, account access, billing, unclear tweets, and multi-issue messages

See `reports/golden_set_note.md` for the labeling policy.

## Baselines

This repo starts with:

- trivial baseline: majority intent from the labelled evaluation set
- simple baseline: keyword/rule intent and escalation policy
- agent: keyword/rule intent plus TF-IDF retrieval-grounded reply drafting and rule-based escalation

Next improvement: add a trained TF-IDF + logistic regression classifier once the labelled set is complete.

## Repo Layout

```text
configs/                 Brand and intent configuration
data/raw/                Kaggle CSV goes here
data/processed/          Extracted brand-specific pairs
data/golden/             Human-labelled evaluation set
examples/                Tiny toy dataset for smoke tests
reports/                 Report skeleton, decision log, labeling notes
results/                 Predictions and metrics
scripts/                 Runnable pipeline entrypoints
src/support_agent/       Agent implementation
```
