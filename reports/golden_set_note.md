# Golden Evaluation Set Note

Brand: `SpotifyCares`

Current reviewed set: 150 labelled incoming customer tweets.

Target next size: 200-250 labelled incoming customer tweets.

## Sampling Plan

1. Extract first-response customer-to-brand pairs from `twcs.csv`.
2. Apply the weak intent labeler to get approximate strata.
3. Sample roughly 200 examples:
   - about 120 random common examples
   - about 50 minority-intent examples
   - about 30 difficult examples likely to stress escalation

## Label Fields

- `gold_intent`: one label from `configs/intents_spotifycares.yaml`
- `gold_escalate`: `true` or `false`
- `escalation_reason`: short explanation
- `human_reply_acceptable`: reply-quality label populated for the 60-row judge-agreement sample
- `label_notes`: optional ambiguity notes

## Reply-Quality Audit

The file `data/golden/reply_judge_agreement_sample_60.csv` contains the reply-quality audit sample. It includes all judge-rejected replies plus a deterministic spread of judge-accepted replies. These labels are used to compute judge/human agreement and Cohen's kappa in `results/judge_agreement.json`.

## Escalation Policy

Escalate when the tweet involves:

- billing disputes, refunds, double charges, or payment details
- account access, suspected compromise, hacked accounts, or identity verification
- private information in the public tweet
- angry or high-frustration complaints that would benefit from a human
- unclear or multi-issue messages
- anything requiring internal account tools

Auto-handle only when the issue is low-risk, common, publicly answerable, and similar historical cases exist.

## Known Ambiguity

Some historical brand replies ask for DM even on low-risk questions. For this project, `gold_escalate` should mean "human review required before auto-handling," not merely "the brand's historical reply mentioned DM."
