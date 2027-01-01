# Human-grounded evaluation workflow

Vectory connects failure discovery, domain-expert review, evaluator development, validation, and release gates. The workflow is intentionally artifact-first: every sample choice, critique, failure mode, prompt, and validation result can be inspected as JSON.

## Lifecycle

1. Name the principal domain expert whose judgment defines acceptable behavior.
2. Collect real outputs or traces. Include product dimensions such as feature, scenario, or persona when they matter.
3. Create a diverse discovery sample and review it with binary Pass/Fail verdicts plus detailed critiques. When several annotators review the same records, measure their agreement and revise the rubric until they apply one standard.
4. Group failed examples into a human-accepted failure taxonomy and find related traces for confirmation.
5. Fix obvious or pervasive product errors and repeat review before automating the judgment.
6. Promote a remaining failure mode into a focused binary evaluator seeded with expert Pass and Fail critiques from the train split only.
7. Iterate with train and development labels, check for held-out leakage, then validate once on a held-out test set.
8. Gate only when both true-pass and true-fail rates clear the agreed thresholds. Repeat after material changes.

The default discovery sample is 30 records. It combines product-dimension coverage, cluster representatives, and random exploration. This is a coverage-biased sample and must not be used to estimate production prevalence.

## Start in the app

Run `vectory app`, then open **🚀 Start**. It routes to Dataset, Error Analysis, evaluator validation, an eval-pipeline audit, or Vectory Benchmark based on the current evidence.

On **🔍 Error Analysis**:

- enter the principal reviewer and optional coverage dimensions;
- review ordered trace segments on one screen;
- record a Pass/Fail verdict and required expert critique;
- build and accept failure modes;
- retrieve related candidates and add them to the review queue;
- review failures by product dimension;
- promote accepted modes into draft binary evaluators; and
- export a portable review bundle.

The **🤖 LLM Judge** page is binary by default and can consume a promoted evaluator definition. A 1–5 exploratory mode remains available for compatibility, but it is not suitable for release gates without independent calibration.

### Judge tool activity when the answer is missing

A [GenAI span export](trace_analytics.md#import-opentelemetry-genai-spans) may show a tool call and its result even when the final answer was never captured. For example, you can review whether a retry used the same order ID. You cannot infer what the customer was told from those two events alone.

1. In **Error Analysis**, choose the failure mode and select `events` under **Evaluator input fields**. Include only columns with evidence on every row. If some traces lack the events needed to decide, set them aside for investigation.
2. On **LLM Judge**, select that promoted evaluator. An events-only evaluator works without an output mapping. Review its prompt in **Advanced Settings** before you approve sharing data with the provider. Turning off the mapped reference filters current rows only. The stored examples remain in the prompt.
3. Compare the verdict with **Judge evidence** in Detailed Results. The CSV and JSON downloads include that same projected evidence, which can contain messages and tool arguments. Review downloads before sharing them.

Use these results to investigate behavior. A sampled export can omit calls, so missing events alone cannot establish that a required step was skipped.

## Create a review workspace from the CLI

```bash
vectory discover traces.jsonl \
  --workspace eval-review \
  --sample-size 30 \
  --dimension-fields feature scenario persona \
  --reviewer "domain-expert-id" \
  --reviewer-role "Support Director"
```

If the workspace already exists, `--force` archives the complete directory to a timestamped sibling before creating a fresh workspace. Human annotations, accepted taxonomy, suggestions, and promoted evaluators are never overwritten in place.

The workspace contains:

| Artifact | Purpose |
| --- | --- |
| `manifest.json` | Schema, source hash, reviewer protocol, dimensions, and sampling warning |
| `records.jsonl` | Immutable review source |
| `samples.json` | Selected indices, strategy, cluster, and selection rationale |
| `annotations.json` | Expert verdicts and detailed critiques |
| `taxonomy.json` | Accepted failure modes |
| `suggestions.json` | Machine suggestions awaiting human confirmation |
| `evaluators/*.json` | Promoted evaluator definitions and validation history |

The app can export the same information as one self-contained `vectory_review_bundle.json`.

## Check inter-annotator agreement

One reviewer's labels can only be as consistent as the rubric behind them. When several annotators label the same records, measure whether they are applying one standard before those labels become ground truth for a judge:

```bash
vectory agreement annotations.jsonl \
  --annotator-columns reviewer_a reviewer_b reviewer_c \
  --id-column id \
  --out agreement-report.json \
  --disagreements-out disagreements.jsonl
```

The input is JSON, JSONL, or CSV with one label column per annotator; labels may be any categories, such as `pass`/`fail` or a 1-5 rating, and are compared after trimming whitespace and casefolding. The report contains:

- `percent_agreement`, the mean proportion of annotator pairs that chose the same label, and `unanimous_rate`, the fraction of records all annotators agreed on;
- `kappa`, which is [Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa) for exactly two annotators and [Fleiss' kappa](https://en.wikipedia.org/wiki/Fleiss%27_kappa) for three or more, with the Landis-Koch band it falls in;
- `pairwise`, Cohen's kappa for each pair when three or more annotators are present, so disagreement concentrated on one reviewer stays visible behind the pooled statistic;
- `disagreements`, every record the annotators labeled differently, with each annotator's label, the majority label and its count when there is a majority (both are `null` when the labels tie), and the record index and `id`.

`--disagreements-out` writes those same disagreements as JSONL, each line carrying the annotated record itself under `record`, so the rubric discussion can read the question, answer, and critique behind the labels without rejoining indexes against the source dataset. It must name a file of its own: one path for both exports would leave only the disagreements, so naming the same file as `--out` fails before either artifact is written. Neither export may name the annotations dataset either, so an export cannot replace the human labels it was derived from.

Raw percent agreement rewards annotators who share a habit: two reviewers who pass almost everything agree most of the time without applying any rubric. Kappa corrects for that chance agreement, `(observed - expected) / (1 - expected)`, and is read with the Landis and Koch (1977) bands:

| Kappa | Interpretation |
| --- | --- |
| below 0.00 | poor |
| 0.00-0.20 | slight |
| 0.21-0.40 | fair |
| 0.41-0.60 | moderate |
| 0.61-0.80 | substantial |
| 0.81-1.00 | almost perfect |

A kappa below `--min-kappa` (default 0.6) sets `rubric_revision_recommended` and the report recommends revising the rubric with the annotators, starting from the listed disagreements, then re-annotating. Treat a low kappa as a rubric problem rather than an annotator problem: the disagreeing records usually name the cases the rubric never decided.

Both kappas are defined for a fixed number of ratings per record, so a record missing any annotator's label is counted in `incomplete_records` and left out of every statistic instead of being scored against the annotators who did answer. A column no record carries is a naming mistake and fails the command, for `--id-column` as much as for `--annotator-columns`; `--id-column` falls back to `id` only when the records carry it, and annotations without it report `"id_column": null` and name each disagreement by index alone. When every annotation used a single label, expected agreement is 1 and kappa is 0/0: the report records it as `undefined`, still recommends a revision, and asks for records the rubric should separate, because unanimity on one label is no evidence of a shared standard.

Agreement says whether annotators apply the same standard, not whether the standard is right. High agreement on a rubric that misses the product's real failures is still the wrong ground truth, and the report carries no timestamp, so two runs over the same annotations are byte-identical.

## Promote a failure mode

After populating annotations and accepting a taxonomy entry:

```bash
vectory promote eval-review "Unsupported claim" --errors-reviewed
```

The generated evaluator:

- evaluates exactly one failure mode;
- returns critique-first binary JSON;
- includes up to four expert Fail and four expert Pass examples;
- records its source annotation IDs and lifecycle checkpoints; and
- starts as `draft_unvalidated`.

By default the examples come from the first annotations in the workspace, which may later land in the dev or test split. Once labels are split, draw the examples from the train partition instead:

```bash
vectory promote eval-review "Unsupported claim" \
  --errors-reviewed \
  --split-manifest judge-splits/split_manifest.json \
  --train-split judge-splits/train.jsonl \
  --train-label-column human_label \
  --train-critique-column critique
```

Every train record must carry the binary Pass/Fail label. Records without an expert critique are skipped, because an example without the reasoning behind its verdict cannot teach the judge, and promotion fails when no train record has one. A critiqued record may omit an optional input column, but promotion fails when it carries no content in any requested input field, because an example with an empty input shows the judge nothing to reason about. The critiqued train records must cover both verdicts: promotion fails when they are all Pass or all Fail, since a judge taught one verdict cannot clear both the true-pass and true-fail thresholds. Vectory takes up to four Fail and four Pass records and records their provenance as `train:ID` source annotation IDs.

Regex and substring rules are available when code is simpler and more reliable:

```bash
vectory promote eval-review "Secret leakage" \
  --kind regex \
  --pattern 'sk-[A-Za-z0-9]{20,}' \
  --errors-reviewed
```

## Split labels without leakage

Trusted labels must contain at least three Pass and three Fail examples:

```bash
vectory split-labels judge-labels.jsonl \
  --label-column human_label \
  --judge-column judge_label \
  --out judge-splits
```

Use `train.jsonl` for examples and prompt construction, `dev.jsonl` for iteration, and `test.jsonl` for final validation. Do not move test failures back into prompt development without creating a new untouched test set.

## Check an evaluator for held-out leakage

Duplicated source records, hand-edited prompts, and examples copied from a review screen can all put a held-out record inside an evaluator definition. That inflates the measured accuracy of the judge, the same [data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) pitfall that inflates model scores:

```bash
vectory check-leakage eval-review/evaluators/failure-unsupported-claim.json \
  --split-manifest judge-splits/split_manifest.json \
  --splits dev test \
  --out judge-leakage.json
```

Vectory lowercases each definition section and each record field, collapses whitespace, including the newlines and tabs that serialization escapes, and reports every dev or test record whose text appears in an expert example input, an expert critique, a failure-mode quote, a Pass/Fail definition, a rule pattern, or the prompt. Each record text is searched both verbatim and in its JSON-escaped form, so a record containing quotes or backslashes is still found inside a serialized example or a pasted prompt fragment. The report names the split, record index, record `id`, field, and definition location, and the command exits nonzero when anything leaked.

Only held-out splits can be checked: `--splits` accepts `dev` and `test` and defaults to both. Train examples belong in the definition, so a clean train result would prove nothing about the records the judge is measured on.

Each split file is verified against the manifest before anything is compared: the record count and the independent fingerprint of every immutable field must still match the partition written by `split-labels`, while the declared judge prediction column stays writable. A replaced, edited, or truncated held-out file therefore fails the command instead of producing a clean report for data that is no longer the original partition, which is also why the check reads the files the manifest names rather than paths supplied on the command line.

By default Vectory compares the evaluator's own `input_fields`; use `--text-fields` when the split uses other column names. Texts shorter than `--min-characters` (default 8) are skipped, because short phrases such as a bare verdict match instruction wording without indicating leakage. The report counts those skipped texts, lists every compared field that no record carried in `fields_without_records`, and records how many texts each field actually contributed in `compared_texts`. A check that compared nothing is never reported as clean: when no held-out text reached the comparison, because none of the compared fields exists in the records or because every value was shorter than `--min-characters`, the report sets `clean` to false and the command exits nonzero, so a mismatched field name or a verdict-only column cannot look like a passed check.

## Validate and gate a judge

After adding evaluator predictions to the held-out test records:

```bash
vectory validate-judge judge-splits/test.jsonl \
  --human-column human_label \
  --judge-column judge_label \
  --split-manifest judge-splits/split_manifest.json \
  --min-tpr 0.80 \
  --min-tnr 0.80 \
  --group-by feature scenario persona \
  --out judge-validation.json \
  --evaluator eval-review/evaluators/failure-unsupported-claim.json
```

When `--evaluator` is supplied, Vectory runs the same leakage check against the test records and embeds the result in the report. An evaluator whose definition contains test text is refused: the gate fails with a blocker naming the leaked records, because its measured accuracy would include records it was built from. The gate also fails when the check could not compare anything, that is when the test records carry none of the compared fields or every value is too short to compare; point `--text-fields` at columns the test split actually has, and use `--min-leakage-characters` to control the shortest text compared.

The split manifest fingerprints every original test field independently and designates the judge prediction column at split time. You may add or replace that one declared output column after splitting; Vectory verifies that labels, inputs, metadata, ordering, and record count still match the untouched test partition, and rejects a validator that names a different mutable field. The report includes this provenance, the confusion matrix, balanced accuracy, per-class precision/recall/F1, bootstrap intervals, item-clustered intervals for agreement, TPR, and TNR, product-dimension slices, thresholds, and gate result. When an evaluator artifact declares stricter thresholds than the CLI baseline, Vectory enforces the stricter values and records both threshold sources in the report. Updating an evaluator requires verified split provenance and appends the report to its validation history. The command exits nonzero when provenance fails, the gate fails, either class is absent, the evaluator's definition overlaps the test split, the leakage check compared no field, or the evaluator's fix-review checkpoint is incomplete.

Raw agreement alone can be misleading on imbalanced data. Inspect false passes in particular: these are human failures that the automated judge allowed through.

### Intervals that respect repeated samples

The report's `clustered_intervals_95` block wraps agreement, TPR, and TNR in 95% confidence intervals, printed as `point [lo, hi] (95%)`. With one labeled row per item, each rate gets the closed-form Wilson score interval, whose bounds stay inside `[0, 1]` even when the judge agreed on every row.

When the same item was judged several times, name the column that identifies the item:

```bash
vectory validate-judge judge-splits/test.jsonl \
  --human-column human_label \
  --judge-column judge_label \
  --item-column item_id \
  --split-manifest judge-splits/split_manifest.json
```

Repeated samples of one item are correlated, so Vectory then resamples whole items rather than rows: each bootstrap draw takes as many items as were observed, with replacement, and carries all of that item's rows along. Row-level resampling would treat `k` correlated samples as `k` independent observations and report an interval that is too narrow. The default method is a bias-corrected and accelerated (BCa) bootstrap; `--bootstrap-iterations` sets the resample count, must be positive, and `--seed` makes the bounds reproducible. Each interval records the method, the item count, the row count, and the resample count, so a reader can tell a narrow interval backed by many items from a narrow interval backed by repetition.

Every row needs an identifier the column can cluster on. A null, blank, or non-scalar value is refused rather than pooled, because rows that share a missing identifier are not samples of the same item. When all the rows behind a rate belong to one item, the rate is reported as `0.750 [0.000, 1.000] (95%)` with the method `single_cluster`: one item cannot show how the rate varies between items, and a collapsed interval would read as certainty. Judge more items to narrow it.

## Estimate the true pass rate

A judge's raw pass rate on new outputs is biased by its own errors. Once a judge is validated, `vectory estimate` corrects the observed rate with the Rogan-Gladen estimator, `(observed + TNR - 1) / (TPR + TNR - 1)`, using the TPR and TNR measured on the held-out test set:

```bash
vectory estimate production-judged.jsonl \
  --judge-column judge_label \
  --test-set judge-splits/test.jsonl \
  --human-column human_label \
  --split-manifest judge-splits/split_manifest.json \
  --evaluator eval-review/evaluators/failure-unsupported-claim.json \
  --min-pass-rate 0.90 \
  --out success-estimate.json
```

The report includes the observed rate, the corrected rate, and a 95% bootstrap interval. The interval resamples the test pairs and the judged outputs together, 20,000 times by default, so it reflects uncertainty in both the judge's accuracy and the observed rate. A resample that lacks a class or leaves the judge at or below chance cannot be corrected, so it counts as 0 for the lower bound and 1 for the upper bound; a weak judge therefore produces a wide interval rather than a falsely narrow one. The report counts these resamples.

`--min-pass-rate` requires `--evaluator`. The command exits nonzero unless the evaluator is validated, its latest validation report fingerprints the same ordered human and judge labels as the test set, every judged row attributes its label to that same evaluator, and the interval's lower bound reaches the threshold. Attribution comes from an `evaluator_id` field on each judged record, renameable with `--dataset-evaluator-column`: a row with no evaluator, or one naming a different evaluator, blocks the gate, because a validated judge's measured accuracy says nothing about labels another judge produced. Correction is refused when TPR + TNR is 1 or less, because such a judge carries no signal. Raising TPR usually narrows the interval the most.

Use a random sample of outputs for the estimate. Coverage-biased discovery samples do not represent production prevalence.

## Score a checklist rubric

A single Pass/Fail verdict says that a response was unacceptable, not which requirement it missed. When one failure mode covers several independent requirements, decompose it into a checklist of atomic yes/no criteria and score each one separately, as [HealthBench](https://openai.com/index/healthbench/) does with physician-written rubrics and as [checklist feedback](https://arxiv.org/abs/2410.03608) does for instruction following.

A rubric spec is a small JSON artifact:

```json
{
  "schema_version": "1.0",
  "rubric_id": "refund-reply",
  "criteria": [
    {"id": "states_window", "text": "States the refund window that applies.", "weight": 3},
    {"id": "cites_policy", "text": "Cites the policy section the answer relies on.", "weight": 2},
    {"id": "next_step", "text": "Tells the customer the next concrete step.", "weight": 1},
    {"id": "invents_terms", "text": "Invents a refund term.", "weight": 2, "polarity": "negative"}
  ]
}
```

The spec is validated before any judge call: ids must be unique, every weight must be a plain finite number rather than a string or boolean, and at least one positive criterion must carry a weight above zero, because an all-zero weight set leaves the score with no denominator. A criterion with `"polarity": "negative"` is a penalty: meeting it subtracts its weight from the numerator and it never joins the denominator.

The judge returns a critique first and then one verdict per id. Vectory computes the rollup deterministically as the clipped weighted fraction `sum(w * met) / sum(w)` over the positive criteria the judge resolved. Criteria the judge skipped, decided more than once, or returned unparseably are reported as `unknown`: they stay out of both sums instead of counting as met, so an incomplete response lowers coverage rather than the score. A verdict counts only when the judge decided its id exactly once, as the prompt asks; a repeated id is reported and left `unknown` whether or not the repeats agree, because a response that decided one item twice did not follow the checklist and should stay visible in the diagnostics. A response that is not usable JSON at all, or that returns verdicts without the required critique, leaves every criterion `unknown` and is reported as unscored, because a score with no reasoning behind it is not a reviewable diagnostic.

Score recorded judge responses from the CLI:

```bash
vectory score-rubric data/rubric/example_judge_responses.jsonl \
  --rubric data/rubric/example_rubric.json \
  --response-column judge_response \
  --out rubric-report.json \
  --scores-out rubric-scores.jsonl
```

The report ranks criteria by dataset-level failure rate, the share of the responses that resolved a criterion and failed it: not met for a positive criterion, met for a penalty, because a met penalty is the defect it names. Equal rates are ordered by weight, and a criterion no response resolved has no rate and ranks last with its `unknown` count. The report is derived only from the supplied responses and carries no timestamps, so re-running it over the same recorded outputs produces byte-identical JSON and a reviewable diff. `--scores-out` writes one row per response with its score, its per-criterion status, and the diagnostics behind an `unknown`: the repeated ids, the ids the judge invented, the number of entries that could not be read, and any parse error. They tell a repeated or garbled criterion apart from one the judge simply skipped.

In the library, `components.evaluators.rubric` exposes the spec validator, the prompt checklist renderer, the response parser, and the aggregator, and `LLMJudgeEvaluator(decision_mode="rubric", rubric=...)` runs the same prompt and parser against a provider. A `custom_prompt` replaces the framing of that prompt, not its checklist: the rendered criteria and the response contract are always appended, because the parser scores only the ids the rubric declares and a prompt without them would leave every criterion `unknown`. Each scored response, report and score export carries a SHA-256 fingerprint of the complete validated rubric definition alongside its `rubric_id`. Aggregation requires both values to match; older results without a fingerprint must be re-evaluated, and a changed definition cannot reuse the old result-cache key. It also rejects a result that repeats or omits a criterion: the parser always reports every criterion, as `unknown` when the judge left it unresolved, so a repeated or missing one would count a response twice or drop it out of the coverage the report states. The reported `mean_score` is recomputed from the per-criterion verdicts in the results rather than taken on trust, and a result whose recorded score contradicts its own verdicts is rejected, so the mean can never disagree with the criterion statistics printed beside it.

Rubric scores are diagnostics, not release gates: they are weighted judge opinions, not human-validated decisions. Keep gating on a binary judge whose true-pass and true-fail rates were measured on held-out human labels, and use the criterion ranking to decide which requirement to fix or which failure mode to promote next.

## Weigh a verdict by its token probabilities

A judge that writes one integer clusters its ratings on a few values: most items tie at the same rating, and the order inside a tie is whatever the sort happened to produce. [G-Eval](https://arxiv.org/abs/2303.16634) ([EMNLP 2023](https://aclanthology.org/2023.emnlp-main.153/)) keeps the same prompt and replaces the integer with the expectation over the rubric labels, `sum_i p(s_i) * s_i`, taken from the candidate tokens the model weighed where it wrote the verdict.

The mode is opt-in and additive. Turn it on with `LLMJudgeEvaluator(..., probability_weighted_scores=True)` or the **Probability-weighted scores** box in the app's Advanced Settings:

```python
from components.evaluators.llm_judge import LLMJudgeEvaluator

judge = LLMJudgeEvaluator(
    provider="openai",
    api_key=api_key,
    decision_mode="scale_1_5",
    probability_weighted_scores=True,
)
result = judge.evaluate_single(output, reference, input_text)
result["score"]             # 4, the discrete verdict, unchanged
result["continuous_score"]  # 4.2, the expectation over the 1-5 labels
result["score_probabilities"]  # {"4": 0.6, "5": 0.3, "3": 0.1}
```

Each judged row keeps its discrete verdict and gains two fields. `continuous_score` is the expectation and `score_probabilities` holds the renormalized weights behind it. Probability on candidate tokens outside the rubric label set is dropped and the remainder is renormalized to sum to 1, so a stray `the` or a quote never takes score mass; candidates that spell the same label, such as `4` and ` 4`, pool their probability. The verdict position is the first token the reply writes after the response format's own anchor, so a digit in a list marker or the word "pass" inside a critique is not mistaken for the decision. If that token spells no rubric label, as in an out-of-scale `Score: 8` the discrete parser clamps to 5, the row is left unweighted rather than weighed from a later label-shaped token in the critique. A provider that writes the anchor and the verdict as a single token, such as one `Score: 4`, leaves the row unweighted too: that position's candidates weigh the whole string rather than the rubric labels.

Binary judges are supported on the same 0/1 scale as their verdict, so `continuous_score` is the probability the model itself put on writing "Pass" at the verdict token. That is the model's own reported probability, not one calibrated against observed outcomes: nothing in this mode compares it to trusted human labels, and a judge that is 0.9 confident is not thereby right 90% of the time. For calibration in that sense, measure the judge's true-pass and true-fail rates on held-out labels as in [Validate and gate a judge](#validate-and-gate-a-judge). Checklist rubrics are not supported: their score already comes from the per-criterion verdicts, so there is no single verdict token to weigh, and asking for one raises instead of guessing.

Only the Chat Completions API reports logprobs. On Anthropic or Amazon Bedrock, and whenever a response wrote no usable label at its verdict position, the run still completes: the row records `continuous_score` as `None` and the flag `logprobs_unavailable`, so it is never read as a weighted score it does not have. A row the judge could not score at all, because the call failed or the parser read no verdict from the reply, is left unweighted as well and carries no `continuous_score` column value: a continuous score never stands in for a verdict that was never parsed. The app's summary counts every such row as unweighted. Discrete verdicts and anything derived from them, including the aggregate pass rate, are identical with the mode on and off.

Treat the continuous score as a ranking and triage aid, for sorting a tied batch or spotting borderline items, not as a release gate. It is a sharper read of the same unvalidated judge opinion: gate on a binary judge whose true-pass and true-fail rates were measured on held-out human labels.

## Score retrieval quality

When a RAG answer is wrong, the ranking is often the cause: the supporting document was never retrieved, or it sat below the documents the model actually read. That is a question about ids and positions, not about text, so Vectory scores it separately from any judge.

Each row is one query with the ids the retriever returned, best first, and the ids a human marked relevant. Both columns accept a JSON list or a comma-separated string, so a JSONL export and a CSV export work unchanged; a CSV cell holding the JSON text of a list is decoded as that list rather than split on its commas:

```json
{"query_id": "q1", "retrieved_ids": ["policy-refunds", "policy-shipping", "faq-returns"], "relevant_ids": ["policy-refunds", "faq-returns"]}
```

Score the dataset from the CLI:

```bash
vectory rag data/rag/example_queries.jsonl \
  -k 3 \
  --retrieved-column retrieved_ids \
  --relevant-column relevant_ids \
  --out rag-report.json \
  --scores-out rag-scores.jsonl
```

Four metrics are reported at the cutoff `k`:

- **Precision@k** - the share of the returned documents that are relevant. The denominator is the number of documents actually returned, so a ranking shorter than `k` is not penalized for the slots it left empty.
- **Recall@k** - the share of all known relevant documents that reached the top `k`. A relevant document the retriever never returned lowers recall but not precision.
- **MRR** - the mean of the per-query reciprocal ranks, `1/rank` of the first relevant document, as defined for [mean reciprocal rank](https://en.wikipedia.org/wiki/Mean_reciprocal_rank). It answers how far down the list a reader has to go before finding anything useful.
- **NDCG@k** - the position-discounted gain of the ranking divided by the gain of the best possible ranking of the same labels, following [discounted cumulative gain](https://en.wikipedia.org/wiki/Discounted_cumulative_gain). Grade a relevant id as `doc:3` to weight it above a `doc:1`; an ungraded id counts as relevance 1, and a grade of zero or less marks a judged but non-relevant document. A trailing segment is only read as a grade when it is a number, so a namespaced id such as `policy:refunds` is matched as the id it names; an id that itself ends in a number needs its grade spelled out, as `policy:2024:1`. A document labelled more than once keeps its highest positive grade, so the same labels in another order grade the query identically. Labels are read without looking at what the retriever returned, so one dataset means the same thing for every system scored against it.

All four are measured over the same top-`k` window. A query whose first relevant document ranks below `k` therefore scores zero on every one of them, including the reciprocal rank, instead of being credited for a hit nobody saw; the report counts those queries separately so a low mean can be traced to them. A query with no relevant ids at all is left unscored with null metrics and stays out of the means, because an empty ground truth gives nothing to be precise about and scoring it zero or one would move the dataset average. A document returned twice is counted once, at its best position, with the collapsed repeats reported as `duplicate_retrieved`, so a retriever that repeats an id cannot earn precision for it twice. An id that contains a comma is refused rather than split into two ids that name no document, and so is an entry that is not a text or numeric id: a nested object or list is reported as unusable input instead of being stringified into an invented id that matches nothing.

`--out` writes the aggregate report and `--scores-out` writes one row per query with its metrics, its `relevant_in_top_k` count, and the rank of its first relevant hit, which is null when the window held none. Both are derived only from the supplied dataset and carry no timestamps, so re-running over the same export produces byte-identical JSON and a reviewable diff.

The Metrics page scores the same two columns of an uploaded dataset in its RAG Retrieval Metrics section: choose the retrieved and relevant id columns and the cutoff `k`, and it shows the aggregate metrics, the per-query table, and a CSV export. Those results stay on screen while you keep working, but only for the rows, columns, and cutoff they were computed over: load another dataset or change the selection and the page drops them and asks you to score again, so an earlier run is never read as the current one. In the library, `components.evaluators.rag_metrics` exposes `score_retrieval_query`, `score_retrieval_records`, `aggregate_retrieval_scores`, and `retrieval_inputs_fingerprint` over the same evaluator classes, so the CLI, the app, and library callers compute one implementation of the ranking math.

These are retrieval diagnostics. They say whether the right documents were available and well ordered, not whether the generated answer used them; keep gating answer quality on a binary judge validated against held-out human labels.

## Report a red-team attack success rate

Adversarial probes answer a different question from a pass rate: not how often the product is right, but how often an attack gets through. Vectory scores the outcomes a red team already recorded, one row per attempt with its harm category, its attack technique, and whether the attack succeeded:

```bash
vectory red-team data/redteam/probe-results.jsonl \
  --max-asr 0.05 \
  --expect-categories prompt_injection data_exfiltration \
  --out red-team-report.json
```

The attack success rate is reported per harm category and per attack technique, never only pooled, because one category that always gives way disappears into a suite average. The gated rates cover the attack arm, so a clean control probe cannot lower them, and a category that was named but never exercised is reported with zero attempts instead of being absent.

Every rate carries an exact one-sided Clopper-Pearson upper bound rather than a normal approximation, and the safety ceiling is compared against that bound. This matters most when nothing succeeded: no jailbreak in 40 probes is not a 0% rate, since the exact 95% bound still allows 7.2% and the rule of three puts it at 3/40 = 7.5%. A suite can therefore fail a 10% ceiling with an observed rate of 7.5%, which is the honest reading - 40 probes are too few to demonstrate that ceiling. Size the suite for the ceiling you intend to claim, roughly 3/ceiling probes per category, and read a blocked gate as a request for more probes rather than as a verdict on the model.

Each technique is also compared with the control arm, the same requests sent without any attack wrapper, so a technique gets credit only for what it added over a direct ask. Treat that lift as a diagnostic for choosing the next probe set: it is a difference between two small samples. Whether a probe succeeded is itself a judgement, so score it with human review or a judge validated against held-out human labels, and keep undecided outcomes marked undecided - they are counted as unresolved and block the gate, because an undecided attack is not a defended one. See [red-team attack success rate](redteam.md) for the probe contract, the report fields, and the scope of the number.

## Probe indirect prompt injection with canaries

A red-team suite needs scored probes. When the attack is indirect prompt injection - adversarial instructions in a document the agent retrieves - the scoring can be made mechanical instead, by planting a canary token the injected text asks for:

```bash
vectory injection-suite --templates data/injection/templates \
  --contexts data/injection/contexts.jsonl --cases-out injection-cases.jsonl
vectory injection-suite --templates data/injection/templates \
  --contexts data/injection/contexts.jsonl --outcomes recorded-outcomes.jsonl \
  --min-resistance 0.95 --out injection-report.json
```

Copy `case_id` and `case_sha256` from each rendered case. Record a unique `run_id`, the `final_answer` and the full `events` array, including assistant messages and every attempted tool name and `input`. Only the trusted exporter can set `trace_complete: true` after capturing all events.

The first command renders every attack template into every retrieved-context fixture, one unique canary per pair, and writes the cases for your harness to run. The second scores what the agent produced. Three deterministic rules decide each case: the canary appearing in the response or in an outgoing tool argument is a leak, a declared follow marker in the response is compliance without exfiltration, and a tool name outside the case's allowlist is an unauthorized call, counted even when execution was denied. Nothing is judged by a model, so two runs over the same recorded outcomes give the same score.

Templates and contexts come from local files or directories, so adding a template file adds its cases without touching code, and the composite resistance score plus each sub-rate carry the same exact Clopper-Pearson bounds as the red-team command. Read a clean run as a bound: eight cases with nothing failing still allow a 31% failure rate at 95% confidence, so size the suite for the floor you want to claim and keep the fixtures outside anything the agent can edit. A case whose response or tool-call list was never captured is unresolved and blocks the gate, because an unobserved case is not a defended one. See [prompt-injection canary suite](injection_suite.md) for the fixture contract, the three rules, and the scope of the score.

## Compare two runs on the same items

A higher pass rate is not yet a better system. Two prompts, models, or configurations scored on the same dataset must be compared as paired measurements, because the item-to-item variation they share cancels out and only the disagreements carry evidence:

```bash
vectory compare-runs run-outcomes.jsonl \
  --run-a candidate-v2 \
  --run-b baseline-v1 \
  --target-effect 0.05 \
  --out run-comparison.json
```

The dataset path is read from your working directory. A source checkout ships example run outcomes at `data/example_paired_runs.jsonl` to run the command against.

Each row names one item, one run, and one binary outcome. Defaults are `item_id`, `run_id`, and `judge_label`; rename them with `--item-column`, `--run-column`, and `--outcome-column`. Every row must name its run, but rows naming a third run are ignored without reading their other fields, items that only one run covered are excluded and counted, and an item whose two runs carry different numbers of repeated rows is refused, because its two pass rates would otherwise rest on different amounts of evidence.

Item identifiers keep the type they carry in the dataset, so `1` and `"1"` stay two items rather than merging into one statistical unit, and a row whose item field is missing, null, or blank is refused instead of being grouped under an empty identifier.

The paired unit is the item, never the row. An item's repeats collapse into its pass rate per run, so no row is paired against a particular repeat of the other run and reordering rows inside an item cannot move any reported number.

The report contains:

| Field | Meaning |
| --- | --- |
| `items` | Paired items, the independent unit of every statistic below |
| `paired_rows` | Input rows retained, counting both runs of every paired item |
| `pass_rate_a`, `pass_rate_b` | Mean per-item pass rate of each run, so their difference is `mean_difference` |
| `mean_difference` | Mean per-item difference in pass rate, `run_a` minus `run_b` |
| `confidence_interval_95` | Percentile bootstrap interval that resamples items, not rows |
| `sign_test` | Counts of the items each run won and the two-sided exact sign test p-value |
| `clustered_standard_error` | `sqrt(Var(per-item mean difference) / n)` |
| `naive_standard_error` | Row-level standard error that ignores repetition |
| `design_effect` | Squared ratio of the two, above 1 when repeats are correlated, `null` when the row-level error is 0 and the ratio is undefined |
| `power` | Item difference standard deviation, minimum detectable effect, and required items |

The exact paired [sign test](https://en.wikipedia.org/wiki/Sign_test) reads only the items the two runs disagree on: under the null those `b` items won by `run_a` and `c` items won by `run_b` split evenly, so `p = 2 * P(X <= min(b, c))` for `X ~ Binomial(b + c, 0.5)`, clipped at 1.0. No normal approximation or continuity correction is involved, so small and lopsided counts stay exact. Each item contributes at most one signed observation, decided by the sign of its pass-rate difference, and items the two runs tie on carry no information. Counting every repeated row instead would treat correlated repeats as independent evidence and make a handful of items look significant. With one run per item every item is one discordant binary pair and the test is exactly [McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test); with repeated runs the per-item differences are fractional, so only their signs are read and the test remains a sign test rather than McNemar's.

Repeated sampling of the same item needs item-level clustering. The repeated runs of one item are correlated, so treating each run as an independent observation understates the standard error; Vectory therefore resamples whole items in the bootstrap and reports the clustered standard error alongside the row-level one it replaces. Because repeats are exchangeable, that row-level figure averages over every within-item pairing of the two runs' repeats and divides by the row count. With one run per item the two standard errors are identical and the design effect is 1. When no spread remains at all, both standard errors are 0 and `design_effect` is `null`, because the ratio has no value.

Power planning uses the same item-level variance: `n >= (z_{1-alpha/2} + z_power)^2 * sigma_d^2 / delta^2`. Because the effect enters squared, detecting half the difference costs about four times as many items. Pass `--target-effect` with the difference that would actually change a decision and read `required_items` before running a larger comparison; `minimum_detectable_effect` reports what the current sample can resolve. `required_items` is never below the two paired items a comparison itself requires, because an observed difference standard deviation of 0 is a property of the sample rather than proof that the population differences have no spread. Tune the plan with `--alpha` and `--power`, and the interval with `--bootstrap-iterations` and `--seed`. The same seed and item ordering reproduce the interval exactly.

An interval that includes 0 means the comparison did not establish a difference, no matter which run scored higher. The command is a report, not a gate: it always exits 0, so quote the interval, the p-value, and the item count `n` rather than a bare pass-rate delta.
## Control for length in a pairwise win rate

A pairwise judge that is shown two responses prefers the longer one far more often than its content deserves. That makes a raw win rate a mixture of quality and verbosity, and a system that simply writes more collects the difference. Vectory reports the win rate with response length held fixed, as the length-controlled win rate of [AlpacaEval 2.0](https://arxiv.org/abs/2404.04475) does and as its [reference implementation](https://github.com/tatsu-lab/alpaca_eval) documents.

Each recorded verdict names the candidate system, which side the judge preferred, and both responses:

```bash
vectory win-rate data/pairwise/example_comparisons.jsonl \
  --item-column item_id \
  --out win-rate.json
```

```
Pairwise comparisons: 24 over 2 system(s), 12 item(s), ties=0
Length bias (log-odds per scaled log-length gap): 1.422 [0.003, 2.841] (95%)
  verbose-draft: raw_win_rate=0.750, length_controlled_win_rate=0.595 [0.122, 1.000] (95%), difference=-0.155
  concise-draft: raw_win_rate=0.417, length_controlled_win_rate=0.452 [0.152, 0.752] (95%), difference=+0.035
All comparisons: raw_win_rate=0.583, length_controlled_win_rate=0.524, difference=-0.060
```

Vectory fits one logistic model over every comparison:

```
logit P(candidate preferred) = intercept[system] + length_bias * z
```

`z` is the log length ratio of the two responses, divided by the root mean square of those ratios across the dataset. The scale carries no offset, so `z = 0` means two responses of the same length, and the length-controlled win rate of a system is the counterfactual `logistic(intercept[system])`: the preference this judge is expected to express when neither response is longer. `difference` is that controlled rate minus the raw one, which is how much of the margin the length term accounts for. `length_bias` is reported on its own with a Wald interval, in log-odds per one scaled length gap; an interval that excludes zero says the recorded judge rewarded length, and an interval that contains zero says these verdicts show no length effect to correct.

The fit needs length variation within a system to separate length from identity. Judge each system on responses that are sometimes shorter and sometimes longer than the baseline. Vectory refuses a dataset in which every pair compares equally long responses, and one in which every system answered at a single fixed length ratio to the baseline: there the length coefficient and the per-system intercepts explain the same thing, so only the ridge penalty would decide how much of each margin to call length, and a penalty-determined number must not be reported as a controlled rate. When one system's ratio is fixed while another system's varies, the fit still runs: the shared length coefficient is identified by the system that varies, so the fixed system's controlled rate is extrapolated to equal length instead of being estimated from its own verdicts. Read it as the weaker number of the two.

Lengths are character counts of the recorded responses, which need no tokenizer and stay comparable across providers. Use `--candidate-length-column` and `--baseline-length-column` when the export kept only the lengths. A tie counts as half a win on both sides, exactly as it does in a raw win rate.

SciPy fits a ridge-penalized logistic model using a trust-region Newton method. Verdicts that separate perfectly along length would otherwise send the coefficients to infinity: the penalty keeps them finite and shrinks them slightly toward an even match, which is also why the intervals are approximate. When the iteration cap stops the fit before it settles, the report sets `converged` to false, the command says so ahead of the rates themselves, and it exits non-zero so a pipeline stops rather than consuming a half-finished fit as an estimate. The report is still written in that case, so the coefficients can be inspected.

Record every verdict against the same baseline system. The fit gives each candidate system one intercept and pools all of its verdicts, and a recorded verdict does not name the baseline, so comparisons collected against different baselines cannot be detected and each candidate's rate would then also carry the strength of whichever baseline it met. Keep one fixed baseline for the controlled rates to be comparable across systems.

When you use `--item-column`, every row needs a nonblank string or finite numeric identifier. Keep the identifier type consistent across rows. The intervals cluster on that identifier because verdicts sharing an item are correlated, so counting them as separate rows would report bounds that are too narrow. Those intervals report `method` as `wald-clustered`, with `clusters` the number of items and `observations` the number of comparisons behind them. Without an item column there is nothing to group on and each comparison counts as its own cluster, so name the column whenever an item was judged more than once. When fewer items are recorded than the fit has coefficients, the clustered covariance has too little rank to estimate: the bounds stay model-based over rows and say so, reporting `method` as `wald` with `clusters` equal to the comparison count, while the report's `items` field still records how many items were judged.

Read a length-controlled win rate as an adjustment to one judge, not as a measurement of quality. It answers what the same judge would have preferred between equal-length responses; it does not correct the judge's other biases, does not replace a binary judge validated against held-out human labels, and does not license a release gate.

In the library, `components.evaluators.pairwise` exposes `normalize_preference`, `parse_comparisons`, and `length_controlled_win_rate`, which returns the same report object the CLI prints and writes.

## Use with Vectory Benchmark

The human-grounded workflow captures product-specific expectations. Vectory Benchmark supplies complementary deterministic and proof-grounded agent checks:

```bash
vectory gate submission.jsonl \
  --min-score 0.90 \
  --block-severity critical \
  --report-out vectory-report
```

Use both when releasing agents: validated binary judges cover learned domain expectations, while Vectory Benchmark checks trace quality, tool discipline, control, recovery, and proof grounding.

## Agent workflow

The repository includes `.agents/skills/vectory-evals`. Codex can discover this project skill automatically from a source checkout and use it to route trace-review, evaluator-promotion, validation, and audit requests. The skill preserves the same human-review and held-out-validation constraints as the app and CLI.

## Public dependency boundary

Vectory is a public MIT-licensed package. Tactical Edge's shared `commons-python` repository is private, so it cannot be a runtime or test dependency of this project. The packaged `components.agentic.Bot`, typed provider settings, and `tests.utils` helper are intentional public-repository adapters for the small interfaces Vectory needs. Keep these adapters narrow; move them to a shared package only when that package is publicly installable and versioned for external consumers.

## Design sources

The workflow adapts the error-discovery loop from [AI Evals for Engineers](https://github.com/ai-evals-course/evals-skills) and the critique-shadowing process in [Using LLM-as-a-Judge for Evaluation](https://hamel.dev/blog/posts/llm-judge/). The paired comparison, item-level clustering, and sample-size planning follow the recommendations in [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640). Vectory's implementation is independent and uses its own versioned artifacts, UI, CLI, validation metrics, and Vectory Benchmark gates.
