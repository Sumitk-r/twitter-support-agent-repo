# Failure Analysis Draft

These examples are based on the reviewed golden set, `data/golden/golden_set.csv`, and the current prediction file, `results/predictions_judged.jsonl`.

## Summary

- Evaluation rows compared: 150
- Rows with at least one mismatch: 40
- Intent mismatches: 34
- Escalation mismatches: 16
- Escalation false negatives: 0
- Escalation false positives: 16
- Main pattern: escalation is conservative and safe, but reply quality still suffers when a tweet mixes catalog, playlist, playback, and product-feedback language.

## Failure 1: Playback/Queue Issue Treated As Catalog Availability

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

The model focused on `album` and missed the queue/playback problem.

Hypothesis:

Content words still overpower playback-control phrases such as `queue doesn't clear`.

Possible fix:

Add precedence rules for queue, shuffle, repeat, and playback-control wording before catalog availability rules.

## Failure 2: Playlist Feature Request Treated As Account Trouble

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

The `playlist_library` intent is too broad.

Possible fix:

Split playlist/library into `playlist_feature_request` and `personal_library_issue`, or add a rule for `will we get a new X playlist`.

## Failure 3: Content-Policy Complaint Treated As Availability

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

The reply templates depend too heavily on predicted intent.

Possible fix:

Let escalation reason override the reply template when the reason contains high-frustration, abuse, hateful content, or safety-adjacent language.

## Failure 4: Product Feature Question Gets Troubleshooting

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

## Failure 5: Local Music Question Treated As Licensing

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
