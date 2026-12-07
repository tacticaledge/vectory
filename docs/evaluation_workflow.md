# Human-grounded evaluation workflow

Vectory connects failure discovery, domain-expert review, evaluator development, validation, and release gates. The workflow is intentionally artifact-first: every sample choice, critique, failure mode, prompt, and validation result can be inspected as JSON.

## Lifecycle

1. Name the principal domain expert whose judgment defines acceptable behavior.
2. Collect real outputs or traces. Include product dimensions such as feature, scenario, or persona when they matter.
3. Create a diverse discovery sample and review it with binary Pass/Fail verdicts plus detailed critiques.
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

Fitting is Newton/IRLS with a ridge penalty on every coefficient, using only the standard library, so two runs over the same verdicts produce byte-identical JSON. Verdicts that separate perfectly along length would otherwise send the coefficients to infinity: the penalty keeps them finite and shrinks them slightly toward an even match, which is also why the intervals are approximate. When the iteration cap stops the fit before it settles, the report sets `converged` to false, the command says so ahead of the rates themselves, and it exits non-zero so a pipeline stops rather than consuming a half-finished fit as an estimate. The report is still written in that case, so the coefficients can be inspected.

Record every verdict against the same baseline system. The fit gives each candidate system one intercept and pools all of its verdicts, and a recorded verdict does not name the baseline, so comparisons collected against different baselines cannot be detected and each candidate's rate would then also carry the strength of whichever baseline it met. Keep one fixed baseline for the controlled rates to be comparable across systems.

`--item-column` names the item each comparison judged, and the intervals then cluster on it: verdicts sharing an item are correlated, so counting them as separate rows would report bounds that are too narrow. Those intervals report `method` as `wald-clustered`, with `clusters` the number of items and `observations` the number of comparisons behind them. Without an item column there is nothing to group on and each comparison counts as its own cluster, so name the column whenever an item was judged more than once. When fewer items are recorded than the fit has coefficients, the clustered covariance has too little rank to estimate: the bounds stay model-based over rows and say so, reporting `method` as `wald` with `clusters` equal to the comparison count, while the report's `items` field still records how many items were judged.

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

The workflow adapts the error-discovery loop from [AI Evals for Engineers](https://github.com/ai-evals-course/evals-skills) and the critique-shadowing process in [Using LLM-as-a-Judge for Evaluation](https://hamel.dev/blog/posts/llm-judge/). Vectory's implementation is independent and uses its own versioned artifacts, UI, CLI, validation metrics, and Vectory Benchmark gates.
