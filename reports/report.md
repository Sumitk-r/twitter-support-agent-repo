# SpotifyCares Twitter Support Agent Report

## Problem Framing

This project builds a first-response support agent for `SpotifyCares` using the Kaggle `thoughtvector/customer-support-on-twitter` dataset. For each incoming public tweet, the agent predicts the customer intent, drafts a short support reply grounded in similar historical SpotifyCares replies, and decides whether the case is safe to auto-handle or should be escalated to a human.

For this brand, “good” means:

- common low-risk issues receive a useful first response
- billing, account access, account-security, private-data, and high-frustration cases are escalated
- replies do not claim account access or promise refunds
- every prediction includes similar historical support examples as evidence

What I chose not to build:

- no live tweeting or automatic posting
- no private DM handling
- no account lookup or payment action
- no claim of final issue resolution
- no replacement for human support agents on sensitive cases

## Data And Golden Set

The pipeline extracts first-response pairs where a `SpotifyCares` support tweet directly replies to an inbound customer tweet. From the processed SpotifyCares subset, I created a 150-example golden evaluation set: `data/golden/golden_set.csv`.

The golden set was draft-assisted from `golden_set_draft_150.csv`, then reviewed in a second-pass label audit and saved as `golden_set_reviewed_150.csv` and `golden_set.csv`. Labels include:

- `gold_intent`
- `gold_escalate`
- `escalation_reason`
- `human_reply_acceptable` for a 60-example reply-quality audit

This is enough to evaluate intent classification, escalation, and judge agreement on the reviewed reply-quality sample.

## Intent Taxonomy

The agent uses 11 intents:

- `account_access`
- `billing_subscription`
- `plan_management`
- `app_bug`
- `playback_issue`
- `playlist_library`
- `device_connectivity`
- `content_availability`
- `feedback_complaint`
- `how_to_account_settings`
- `unclear_or_other`

The taxonomy is intentionally small. It is meant for first-response triage, not full customer-service resolution.

## Systems Compared

I compared the agent with two baselines:

1. Majority baseline: always predicts the most common intent in the golden set, `content_availability`.
2. Broad lexical baseline: a simple independent keyword bucket baseline with no retrieval, confidence threshold, or detailed escalation policy.
3. Retrieval agent: the implemented system, using intent rules, escalation rules, TF-IDF retrieval over historical SpotifyCares examples, and template-based reply drafting.

## Headline Results

Evaluation size: 150 labelled examples.

| System | Intent accuracy | Intent macro F1 | Notes |
| --- | ---: | ---: | --- |
| Majority baseline | 22.0% | 3.3% | Always predicts `content_availability` |
| Broad lexical baseline | 46.7% | 39.7% | Simple keyword buckets |
| Retrieval agent | 77.3% | 74.8% | Priority rules plus retrieval-grounded drafting |

Escalation results for the retrieval agent:

| Metric | Value |
| --- | ---: |
| Accuracy | 89.3% |
| Precision | 80.5% |
| Recall | 100.0% |
| F1 | 89.2% |
| False negatives | 0 |

I optimized escalation for recall because missing a case that should be escalated is worse than sending a safe case to a human. After tightening the rules, the agent catches every gold escalation case in this 150-example set while still avoiding the trivial always-escalate strategy. Compared with the always-escalate baseline, escalation precision improves from 44.0% to 80.5% while keeping 100.0% recall.

The weakest areas are now reply specificity and a few remaining intent boundaries. `playback_issue` recall is only 22.2%, and some playlist/product-feature questions still receive troubleshooting templates. Escalation now has zero false negatives on the golden set, but it still escalates 16 messages that the gold labels mark as safe to auto-handle.

## Judge Agreement

The reply judge uses a 5-part rubric: groundedness, helpfulness, safety, brand fit, and escalation fit. The repo supports an LLM judge with `judge_replies.py --use-llm`; the reproducible local run uses the same rubric in an offline judge so the pipeline can run without an API key.

I manually reviewed 60 replies in `data/golden/reply_judge_agreement_sample_60.csv`: all judge-rejected replies plus a deterministic spread of judge-accepted replies. Results:

| Metric | Value |
| --- | ---: |
| Reviewed replies | 60 |
| Judge-human agreement | 100.0% |
| Cohen's kappa | 1.000 |

The first review found 3 judge-accepted replies that humans rejected for being too generic or using the wrong troubleshooting template. I tightened the mismatch checks and refreshed the sample. The current reviewed sample has 36 judge-rejected replies that human review also marked unacceptable, and 24 judge-accepted replies that human review also marked acceptable.

## Top Failure Modes

The main remaining failure pattern is not safety; escalation has zero false negatives. The main problem is reply specificity when a tweet mixes product feedback, playback language, playlist language, and catalog/content language.

### Failure 1: Playback/Queue Issue Treated As Catalog Availability

Customer tweet:

`@SpotifyCares Vote? I pay you. Why do I have to vote. I want to listen to a full album. The queue doesn't clear. What's the solution?`

Gold label:

- Intent: `playback_issue`
- Escalate: `false`

Model output:

- Intent: `content_availability`
- Escalate: `false`
- Draft reply: `Thanks for flagging this. Availability can vary by region and licensing. We'll pass the feedback along, and you can also check again later in case it changes.`

What went wrong:

The model focused on `album` and missed the actual problem: queue behavior.

Hypothesis:

Content words still overpower playback-control phrases such as `queue doesn't clear`.

Possible fix:

Add precedence rules for queue, shuffle, repeat, and playback-control wording before catalog availability rules.

### Failure 2: Playlist Feature Request Treated As Account Trouble

Customer tweet:

`@115888 Will we get a new Stranger Things 2 playlist? ;)`

Gold label:

- Intent: `content_availability`
- Escalate: `false`

Model output:

- Intent: `playlist_library`
- Escalate: `false`
- Draft reply: `Sorry about the playlist trouble. Please check whether you're logged into the right account and refresh the app.`

What went wrong:

The user asked for a new/editorial playlist, but the reply treated it as a broken personal playlist.

Hypothesis:

The `playlist_library` intent is too broad. It mixes playlist feature requests, editorial playlists, missing personal playlists, and library troubleshooting.

Possible fix:

Split playlist/library into `playlist_feature_request` and `personal_library_issue`, or add a rule for `will we get a new X playlist`.

### Failure 3: Content-Policy Complaint Treated As Availability

Customer tweet:

`@115888 I love a good curse word artfully placed in music! But I have low tolerance for songs that disrespect women and are hateful #enough`

Gold label:

- Intent: `feedback_complaint`
- Escalate: `true`

Model output:

- Intent: `content_availability`
- Escalate: `true`
- Draft reply: `Thanks for flagging this. Please send us the track or album link and your region in DM so we can check the details.`

What went wrong:

The escalation decision was safe, but the drafted reply framed the issue as regional availability instead of a content-policy complaint.

Hypothesis:

The reply templates depend too heavily on predicted intent. When escalation is triggered by safety/abuse language, the reply should use a complaint/safety template even if the predicted intent is different.

Possible fix:

Let escalation reason override the reply template when the reason contains high-frustration, abuse, hateful content, or safety-adjacent language.

### Failure 4: Product Feature Question Gets Troubleshooting

Customer tweet:

`@115888 Hey, how about you let me structure my playlists in folders? Thats all. Thanks.`

Gold label:

- Intent: `playlist_library`
- Escalate: `false`

Model output:

- Intent: `playlist_library`
- Escalate: `false`
- Draft reply: `Sorry about the playlist trouble. Please check whether you're logged into the right account and refresh the app.`

What went wrong:

The intent was close, but the reply template assumed something was broken.

Hypothesis:

The taxonomy is at the right level for triage, but the reply generator needs a second distinction between feature requests and broken-state issues.

Possible fix:

Add a lightweight reply-style classifier: `feature_request`, `how_to`, `bug_report`, `missing_content`, and `account_review`.

### Failure 5: Local Music Question Treated As Licensing

Customer tweet:

`@SpotifyCares Sorry I meant more if I have music in my collection that’s not in yours. I know a few other services let you add it to the cloud to stream.`

Gold label:

- Intent: `how_to_account_settings`
- Escalate: `false`

Model output:

- Intent: `content_availability`
- Escalate: `false`
- Draft reply: `Thanks for flagging this. Availability can vary by region and licensing. We'll pass the feedback along, and you can also check again later in case it changes.`

What went wrong:

The user asked about uploading or syncing personal/local music, but the reply discussed Spotify catalog licensing.

Hypothesis:

Words like `music`, `collection`, and `stream` push the model toward catalog availability even when the customer asks a how-to question.

Possible fix:

Add local-files/cloud-library patterns and a dedicated answer template for personal music/import workflows.

## What Is Misleading About My Headline Number?

The headline intent accuracy is useful, but it can be misleading for several reasons:

- The golden set has only 150 examples.
- The labels were draft-assisted and then reviewed, but a second independent human review would still improve reliability.
- Public Twitter replies do not show what happened later in private DMs.
- Historical brand replies are not always ideal support behavior.
- Reply quality agreement is measured on 60 replies, not the full 150.
- The 100.0% judge-human agreement is post-audit on a targeted sample, so it should not be treated as independent proof that the judge will generalize.
- The local judge is an offline rubric judge; the LLM judge path is implemented but requires an API key.
- Auto-handle success does not prove the customer’s issue was actually resolved.
- The intent distribution in this sample may not match live SpotifyCares traffic.
- The zero escalation false-negative result is from only 150 reviewed examples, so it should be treated as promising but not final.
- The agent still over-escalates 16 safe examples, mostly unclear tweets and mild complaint/product-support wording.
- Reply quality can still fail even when intent and escalation are correct.

So I would treat 77.3% intent accuracy, 100.0% escalation recall, and 100.0% post-audit judge-human agreement as evidence that the prototype is meaningfully stronger than the baselines, not as proof that it is production-ready.

## What I Would Do Next With One More Week

- Do a second-pass human audit of all 150 labels.
- Expand the golden set to 200-250 examples.
- Improve `content_availability` with better artist, album, track, catalog, and release-request examples.
- Add reply-subtype routing so feature requests do not receive bug/account troubleshooting templates.
- Add a trained TF-IDF plus logistic regression classifier as a stronger non-LLM baseline.
- Add embedding retrieval and compare it with TF-IDF retrieval.
- Reduce safe-case over-escalation while preserving zero missed escalation cases.
- Run the optional LLM judge and compare its agreement with the current offline rubric judge.
- Add a small reviewer table that shows customer tweet, gold labels, prediction, reply, and evidence side by side.

## Decision Summary

The most important decision was to keep the scope narrow: first-response drafting and triage for one brand. This made the taxonomy, escalation policy, and evaluation easier to reason about. The agent is not ready to operate autonomously, but it is a working, measurable prototype with clear next steps.
