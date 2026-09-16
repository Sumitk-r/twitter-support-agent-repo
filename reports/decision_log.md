# Decision Log

- Chose one brand, `SpotifyCares`, to keep the taxonomy and response policy coherent.
- Framed the agent as first-response triage and drafting, not end-to-end issue resolution.
- Extracted customer-to-brand first replies instead of attempting full thread reconstruction in v1.
- Used a small, brand-specific intent taxonomy rather than generic customer-service labels.
- Added priority intent rules for high-signal phrases such as catalog requests, billing charges, login problems, and app/device issues.
- Made billing, account access, missing library content, high-frustration complaints, and unclear messages escalation-first.
- Used TF-IDF retrieval as the default grounding layer because it is fast, reproducible, and runs offline.
- Kept LLM drafting optional so headline results can be reproduced without an API key.
- Added an LLM-as-judge pathway, but kept an offline rubric judge for local reproducibility without an API key.
- Added a 60-example reply-quality audit sample to measure judge/human agreement with Cohen's kappa.
- Optimized escalation for recall because unsafe auto-handling is worse than unnecessary human review.
- Tightened escalation after the label audit by replacing broad historical-DM escalation with direct account, billing, plan, DM, and library-risk patterns.
- Stored evidence cases with every prediction so reply quality can be audited.
- Avoided promising refunds, account access, or final resolution in generated replies.
- Planned the golden set as stratified plus difficult examples, not pure random sampling.
