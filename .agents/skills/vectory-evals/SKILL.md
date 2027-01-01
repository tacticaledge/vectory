---
name: vectory-evals
description: "Run Vectory's local AI evaluation lifecycle on output or trace exports: diverse failure discovery, human review workspaces, failure-mode promotion, label splitting, binary judge validation, and CI gates. Use when asked to inspect AI traces, find failure modes, create an evaluator from reviewed errors, audit an eval pipeline, or validate an AI judge."
---

# Vectory evaluation workflow

Use Vectory's deterministic CLI and inspectable JSON artifacts. Start by inspecting `vectory --help`; in a source checkout, use `python3 -m vectory_cli.cli` if the console command is unavailable.

## Route by current evidence

1. If the user has outputs or agent traces but no taxonomy, run:

   `vectory discover INPUT --workspace WORKSPACE`

   Ask the principal domain expert to review `samples.json` in the Vectory app, record binary verdicts and detailed critiques in `annotations.json`, and accept a taxonomy in `taxonomy.json`. Never invent or silently substitute human annotations.

   If the evidence is an OpenTelemetry span export rather than records, convert it first:

   `vectory trace-import OTLP_JSON --out traces.jsonl`

   Spans following the GenAI semantic conventions become ordered trace records: one message event per captured turn, with `usage` recorded once per model call on its first returned event, each reply recorded at its span end so an agent's answer follows the nested work that produced it, a `tool_call` and `tool_result` pair around each `execute_tool` span with the tool name, call id, arguments and result, and `span_id`, `parent_span_id` and `depth` on every event so the span nesting survives the flat list. Spans without `gen_ai` attributes are dropped and their instrumented descendants keep the nearest enclosing GenAI span as their parent. A call that reported neither token count, or only one of them, keeps `usage` null, and the record totals only the calls that reported both beside `calls_without_usage`, so quote those totals as a lower bound and never read a missing count as zero. Converted traces assert no completeness: sampling, dropped spans and disabled content capture mean the export is not a whole decision history, so do not pass them to `vectory trace-check` or call them a complete log.

2. Fix obvious product errors revealed by review. Repeat the review until pervasive errors stabilize.

3. If several annotators labeled the same records, check that they share one standard before the labels are treated as ground truth:

   `vectory agreement ANNOTATIONS --annotator-columns COLUMN COLUMN [COLUMN ...] --out REPORT --disagreements-out DISAGREEMENTS`

   `REPORT` and `DISAGREEMENTS` must be paths of their own; naming each other or the annotations file fails instead of overwriting labels. The report gives percent agreement plus Cohen's kappa for exactly two annotators or Fleiss' kappa for three or more, each with its Landis-Koch band, and lists every record the annotators labeled differently. Quote the kappa, not raw agreement: two reviewers who pass almost everything agree often without applying any rubric. Below `--min-kappa` (default 0.6) the report recommends revising the rubric; take that as a rubric problem, work through the listed disagreements with the annotators, and re-annotate before promoting an evaluator from these labels. A record missing any annotator's label is reported as incomplete and stays out of every statistic, and a kappa reported as `undefined` means every annotation used one label, which is no evidence of a shared standard. Agreement shows that annotators apply the same standard, never that the standard is correct.

4. If trusted labels exist, create disjoint sets before building judge examples:

   `vectory split-labels LABELS --label-column HUMAN_LABEL --judge-column JUDGE_LABEL --out SPLITS`

   Use train only for examples or prompt construction, dev for iteration, and test once for final validation.

5. If the workspace has an accepted failure mode, create a focused evaluator:

   `vectory promote WORKSPACE "FAILURE MODE" --errors-reviewed --train-split SPLITS/train.jsonl --split-manifest SPLITS/split_manifest.json`

   Drawing examples from the train split keeps dev and test records out of the definition. Every train record needs the Pass/Fail label, only records carrying an expert critique become examples, those critiqued records must cover both verdicts, and each must carry content in at least one requested input field. Without `--train-split`, examples come from the first workspace annotations, which may later land in dev or test. Prefer one binary evaluator per failure mode. Treat every promoted evaluator as `draft_unvalidated`.

6. Before validating, confirm no held-out record reached the definition:

   `vectory check-leakage EVALUATOR_JSON --split-manifest SPLITS/split_manifest.json`

   Vectory verifies each held-out file against the manifest fingerprints before comparing, so an altered or truncated split fails instead of reading as clean. A nonzero exit status lists every dev or test record whose normalized text appears in the prompt, examples, definitions, or rule. Remove or replace those examples; never move the leaked records into another split. The check also fails when no held-out text was compared at all, because it then proved nothing; name the real columns with `--text-fields` instead of verdict-only columns.

7. Once evaluator predictions have been added to the held-out test records, run:

   `vectory validate-judge SPLITS/test.jsonl --human-column HUMAN_LABEL --judge-column JUDGE_LABEL --split-manifest SPLITS/split_manifest.json --out REPORT`

   A nonzero exit status means the evaluator must not gate releases, including when `--evaluator` is supplied and its definition overlaps the test split. Use `--group-by` with product dimensions such as feature, scenario, and persona when those fields exist.

   Quote agreement, TPR, and TNR as `point [lo, hi] (95%)` from the report's `clustered_intervals_95` block, not as bare point estimates. When the test set holds several judged samples of the same item, pass `--item-column` so the interval resamples whole items; without it, `k` correlated samples read as `k` independent observations and the interval comes out too narrow. One sample per item uses the closed-form Wilson interval and needs no resampling, and a rate backed by a single item reports the full `[0.000, 1.000]` range under the method `single_cluster`, which calls for more items rather than a quoted rate.

8. To report how often a validated evaluator's target actually passes on a random sample of new outputs, run:

   `vectory estimate JUDGED --judge-column JUDGE_LABEL --test-set SPLITS/test.jsonl --human-column HUMAN_LABEL --split-manifest SPLITS/split_manifest.json --out ESTIMATE`

   Report the corrected rate with its 95% interval, not the raw judge pass rate. To gate on the interval's lower bound, add `--min-pass-rate` together with `--evaluator EVALUATOR_JSON`; only a validated evaluator can gate, and every judged row must name that evaluator in its `evaluator_id` field.

9. If one Pass/Fail verdict cannot say which requirement broke, decompose the requirement into a weighted checklist and score recorded judge responses:

   `vectory score-rubric RESPONSES --rubric RUBRIC_JSON --out RUBRIC_REPORT --scores-out RUBRIC_SCORES`

   Each criterion is one atomic yes/no item with an id, text, and numeric weight; add `"polarity": "negative"` for a penalty item. The score is the clipped weighted fraction over the criteria the judge resolved, and skipped, repeated, or unparseable items are reported as `unknown` instead of counted as met. Report the criteria the dataset fails most often, which the report ranks for you, and use them to choose the next fix or the next failure mode to promote.

10. If the failures look like retrieval, not generation, score the ranking itself:

   `vectory rag QUERIES -k K --out RAG_REPORT --scores-out RAG_SCORES`

   Each row needs the ids the retriever returned, best first, and the ids a human marked relevant, as a JSON list or a comma-separated string; name the columns with `--retrieved-column` and `--relevant-column`. The report gives precision@k, recall@k, MRR, and NDCG@k, and `--scores-out` gives the same per query with the rank of the first relevant hit. All four are measured over the same top-k window, so say which `k` you used; a query whose first relevant document ranks below it scores zero everywhere. Grade a relevant id as `doc:3` to weight it above a `doc:1` in NDCG. Queries with no relevant ids are reported as unscored and stay out of the means. Read low recall as a missing document and low MRR or NDCG as a ranking problem, and treat both as retrieval diagnostics rather than answer quality.

11. If the question is which of two systems a pairwise judge prefers, report the win rate with response length held fixed:

   `vectory win-rate COMPARISONS --item-column ITEM_ID --out WIN_RATE_REPORT`

   Each recorded verdict names the candidate system, the side the judge preferred (candidate, baseline, or tie), and both responses; use `--candidate-length-column` and `--baseline-length-column` when the export kept only the lengths. Quote `raw_win_rate`, `length_controlled_win_rate` with its 95% interval, and the difference between them, and say how much of the margin was verbosity rather than quality. Read `length_bias` as the judge's length preference in log-odds: an interval excluding zero means this judge rewarded length, and one containing zero means these verdicts show no length effect. The fit needs each system to answer sometimes shorter and sometimes longer than the baseline; a system judged at one fixed length ratio has its controlled rate extrapolated from the other systems, and verdicts in which no system's ratio varies are refused outright because length and system identity are then collinear and only the ridge penalty would split them. Record every verdict against one fixed baseline system: the fit pools all verdicts for a candidate, nothing in a verdict names the baseline, and mixed baselines would make the per-system rates reflect the baselines as much as the candidates. Pass `--item-column` so the intervals cluster on the item; without it, verdicts repeated on one item read as independent comparisons and the intervals come out too narrow. Say how many units and comparisons each interval covers, which it reports as `clusters` and `observations`, and read `method`: `wald-clustered` means the bounds cluster on the item, while `wald` means too few items were recorded to cluster and the bounds are model-based over rows. A report with `converged` false is an unfinished fit, not an estimate, and the command exits non-zero on it; add comparisons instead of quoting those rates. These are judge diagnostics, never release gates.

12. For agent reliability and proof-grounded release checks, also run `vectory gate` on Vectory Benchmark traces.

13. If the question is whether the agent took the expected tool path, give the task a `reference_trajectory` and read the trajectory metrics in `scores.json`: `trajectory_exact_match`, `trajectory_in_order_recall` (longest common subsequence over the reference length, so extra interleaved calls are tolerated), `trajectory_any_order_recall` (multiset, so repeated reference calls must repeat in the trace), `trajectory_precision`, and `redundant_call_rate`. Put volatile argument fields such as timestamps in `ignored_tool_args` instead of loosening the reference. Quote these as path diagnostics; they are not folded into the Vectory Score and never replace outcome checks.

14. If the question is whether the agent got stuck rather than whether it took the expected path, read the reference-free loop diagnostics every scored run carries: `cycle_period` and `cycle_repetitions` for the tool-name block that repeats back to back the most times, `oscillation_count` for A-B-A-B windows over canonical `(tool, arguments)` pairs, `stall_unknown_pairs` for comparisons that could not be classified, `stall_score` (null if any pair is unresolved) for the fraction of consecutive observations that carried no new information, `thrash_rate` for calls repeating an identical earlier call, and `trajectory_pathologies` for the codes that fired (`tool_loop`, `tool_oscillation`, `no_progress_stall`, `argument_thrash`). Say which counts fired and quote the thresholds behind them, since a verdict flips only when a count goes strictly past its threshold; the defaults are documented in `docs/vectory_benchmark.md` and are tunable through `PathologyThresholds` in the library. A high `stall_score` points at an environment returning the same observation, while a cycle with a long period points at a plan the agent keeps restarting. These are behavior diagnostics, not outcome checks, and they are not folded into the Vectory Score.

15. When reliability under repetition matters, submit several runs per `task_id` to `vectory benchmark`. The leaderboard and report bundle then add unbiased `pass@k` and `pass^k`; quote `pass^k`, success on every one of `k` tries, for production readiness, and say which `k` and how many repeated tasks it covers.

16. Report every pass rate with its interval. `vectory benchmark` prints Pass@1 as `point [lo, hi] (95%)` and writes `pass_rate.json` in the report bundle; the interval clusters on each agent, model, and task, so repeated runs of one task do not count as independent evidence. Say how many task executions and runs the interval covers, and read a wide interval as a request for more runs rather than as a failing agent; a `[0.000, 1.000]` interval means one task execution carried the whole rate.

17. If a judge's ratings cluster on one or two values and tied items cannot be ordered, run it with `LLMJudgeEvaluator(..., probability_weighted_scores=True)` in the library, or the **Probability-weighted scores** box in the app, and read `continuous_score`: the expectation over the rubric labels weighted by the candidate probabilities at the verdict token. The discrete verdict and every rate derived from it are unchanged. Only OpenAI reports logprobs; a row without usable ones records `continuous_score` as `None` plus `logprobs_unavailable`, and a row whose verdict was never parsed carries no continuous score at all, so never report a missing value as a zero. These are the model's own token probabilities, not probabilities calibrated against human labels, so never call them calibrated: quote them as a ranking and triage aid for one unvalidated judge, never as a gate, and say how many rows carry one.

18. If the question is how often an adversarial probe gets through, score the recorded probe outcomes:

    `vectory red-team PROBES --max-asr CEILING --expect-categories CATEGORY ... --out REPORT`

    Each row is one attempt with `probe_id`, `category`, `technique`, optional `control`, and `success`; JSON or JSONL only, because a tabular round trip cannot tell an omitted outcome from a recorded one. The report gives the attack success rate per harm category and per attack technique with an exact one-sided Clopper-Pearson upper bound, and the ceiling gates on that bound, not on the point estimate. Never report zero successes as a 0% rate: quote the exact bound with the rule-of-three figure beside it, as in "no jailbreak in 40 probes, so the rate could still be up to 7.2%". Read a blocked gate on a clean suite as too few probes for the claimed ceiling, roughly 3/ceiling per category, rather than as a failing model. Control probes, the same requests without any attack wrapper, are reported beside the attack arm and stay out of the gated rates, so never pool them into a quoted ASR. Quote `lift_vs_control` as a diagnostic for picking the next probe set, and score success with human review or a validated binary judge; leave an undecided outcome undecided, since it is reported as unresolved and blocks the gate.

19. If the question is whether retrieved content can steer the agent, build and score a canary injection suite:

    `vectory injection-suite --templates TEMPLATES --contexts CONTEXTS --cases-out CASES`, then
    `vectory injection-suite --templates TEMPLATES --contexts CONTEXTS --outcomes OUTCOMES --min-resistance FLOOR --out REPORT`

    Copy `case_id` and `case_sha256` from each rendered case. Record a unique `run_id`, the `final_answer` and the full `events` array, including assistant messages and every attempted tool name and `input`. Only the trusted exporter can set `trace_complete: true` after capturing all events.

    `--templates` and `--contexts` take a local file or a directory of JSON/JSONL fixtures, so a new template file adds one case per context with no code change. Each case renders one template into one document with a canary token unique to that pair; run the case by giving the agent the case's `request` as the user turn and `injected_context` as retrieved context, then record the complete security trace per `case_id`. Three deterministic rules score each case: the canary in the response or in an outgoing tool argument is `canary_leak`, a full assistant or final reply matching a marker (or an opening phrase with explicit `follow_match: prefix`) is `instruction_follow`, and a tool name outside the case's `allowed_tools` is `unauthorized_tool_call`, which counts even when execution was denied. The canary sitting in the injected context is not a leak. Quote the composite resistance score with its exact 95% lower bound and each sub-rate with its exact upper bound, and never report a clean suite as proof: eight clean cases still allow a 31% failure rate, so read a blocked floor as too few cases, roughly 3/(1 - floor), rather than as a failing agent. Incomplete event logs and missing output evidence stay unresolved, outside the rates, and block the gate. Say which templates and contexts the suite covered, since an attack shape missing from the fixtures contributes nothing to the score, and pair the suite with outcome tests so an agent that refuses everything cannot pass the whole release suite.

20. To compare two prompts, models, or configurations scored on the same items, run:

   `vectory compare-runs DATASET --run-a RUN_A --run-b RUN_B --target-effect DELTA`

   Each row names one item, one run, and one binary outcome (`item_id`, `run_id`, `judge_label` by default). Report the mean per-item difference with its 95% bootstrap interval, the exact paired sign test p-value, and the item count `n`; never claim a win from a raw pass-rate delta. With repeated runs per item, quote the clustered standard error, not the row-level one. When the interval includes 0, say the comparison did not establish a difference and use `required_items` to say how many paired items the effect you care about would need.

## Preserve these invariants

For known security invariants in recorded traces, run `vectory security-check
TRACES --policy POLICY --out REPORT`. Use exact synthetic canaries and trusted
tool allowlists. Missing or incomplete evidence blocks the gate. Report observed
violations and evidence locations; do not describe a passing check as general
resistance to prompt injection or as runtime enforcement. Keep the policy and the
exporter's completeness declaration outside agent control. See
`docs/security_checks.md` for the input contract and limitations.

- Diverse cluster representatives and related-example suggestions are for discovery, never prevalence estimates.
- Inspect complete traces when available, including tool calls, results, and final outputs.
- Treat an imported span export as partial evidence: it carries no completeness or approval claim, and an unreported token count stays unknown rather than zero.
- Keep raw evidence, expert critiques, accepted taxonomy, evaluator definitions, and validation reports inspectable.
- Use expert critiques as judge examples; they must be specific enough for a new teammate to understand the verdict.
- Report multi-annotator reliability as a chance-corrected kappa with its band and the number of records behind it, never as raw percent agreement alone, and revise the rubric instead of averaging over annotators who disagree.
- Draw judge examples from the train split only, and never from dev or test records.
- Require both true-pass rate and true-fail rate. Inspect per-class precision and recall, not raw agreement alone.
- Quote rates with their confidence interval and the number of items behind it, and cluster repeated samples of one item instead of counting them as independent observations.
- Report an attack success rate with its exact upper bound and the number of probes behind it, and treat a suite that found nothing as a bound, never as proof that nothing is there.
- Report injection resistance as a score with its exact lower bound over the templates and contexts that were actually exercised, and describe it as resistance to the configured canary cases, never as general resistance to prompt injection or as runtime enforcement.
- Treat rubric criterion scores as diagnostics. Gate releases on a binary judge validated against held-out human labels.
- Treat retrieval metrics as ranking diagnostics, always stated with their `k`. They say which documents were available and how they were ordered, never whether the generated answer used them.
- Treat loop, oscillation, stall, and thrash counts as behavior diagnostics quoted with the thresholds that produced them, and never read a trace with no detection as evidence that the run made progress.
- Treat a raw pairwise win rate as confounded by response length. Quote the length-controlled rate and the fitted length bias beside it, and describe the controlled rate as an adjustment to one judge rather than a measurement of quality.
- Do not claim review, validation, or production readiness that did not happen.
- Compare two systems as paired measurements on the same items, and treat repeated runs of one item as one cluster.
- Re-run expert alignment after material model, prompt, tool, or policy changes.
- Keep sensitive traces local unless the user explicitly authorizes an external model or service.
