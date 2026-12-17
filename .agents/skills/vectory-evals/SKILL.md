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

11. For agent reliability and proof-grounded release checks, also run `vectory gate` on Vectory Benchmark traces.

12. If the question is whether the agent took the expected tool path, give the task a `reference_trajectory` and read the trajectory metrics in `scores.json`: `trajectory_exact_match`, `trajectory_in_order_recall` (longest common subsequence over the reference length, so extra interleaved calls are tolerated), `trajectory_any_order_recall` (multiset, so repeated reference calls must repeat in the trace), `trajectory_precision`, and `redundant_call_rate`. Put volatile argument fields such as timestamps in `ignored_tool_args` instead of loosening the reference. Quote these as path diagnostics; they are not folded into the Vectory Score and never replace outcome checks.

13. When reliability under repetition matters, submit several runs per `task_id` to `vectory benchmark`. The leaderboard and report bundle then add unbiased `pass@k` and `pass^k`; quote `pass^k`, success on every one of `k` tries, for production readiness, and say which `k` and how many repeated tasks it covers.

14. Report every pass rate with its interval. `vectory benchmark` prints Pass@1 as `point [lo, hi] (95%)` and writes `pass_rate.json` in the report bundle; the interval clusters on each agent, model, and task, so repeated runs of one task do not count as independent evidence. Say how many task executions and runs the interval covers, and read a wide interval as a request for more runs rather than as a failing agent; a `[0.000, 1.000]` interval means one task execution carried the whole rate.

15. If a judge's ratings cluster on one or two values and tied items cannot be ordered, run it with `LLMJudgeEvaluator(..., probability_weighted_scores=True)` in the library, or the **Probability-weighted scores** box in the app, and read `continuous_score`: the expectation over the rubric labels weighted by the candidate probabilities at the verdict token. The discrete verdict and every rate derived from it are unchanged. Only OpenAI reports logprobs; a row without usable ones records `continuous_score` as `None` plus `logprobs_unavailable`, and a row whose verdict was never parsed carries no continuous score at all, so never report a missing value as a zero. These are the model's own token probabilities, not probabilities calibrated against human labels, so never call them calibrated: quote them as a ranking and triage aid for one unvalidated judge, never as a gate, and say how many rows carry one.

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
- Keep raw evidence, expert critiques, accepted taxonomy, evaluator definitions, and validation reports inspectable.
- Use expert critiques as judge examples; they must be specific enough for a new teammate to understand the verdict.
- Report multi-annotator reliability as a chance-corrected kappa with its band and the number of records behind it, never as raw percent agreement alone, and revise the rubric instead of averaging over annotators who disagree.
- Draw judge examples from the train split only, and never from dev or test records.
- Require both true-pass rate and true-fail rate. Inspect per-class precision and recall, not raw agreement alone.
- Quote rates with their confidence interval and the number of items behind it, and cluster repeated samples of one item instead of counting them as independent observations.
- Treat rubric criterion scores as diagnostics. Gate releases on a binary judge validated against held-out human labels.
- Treat retrieval metrics as ranking diagnostics, always stated with their `k`. They say which documents were available and how they were ordered, never whether the generated answer used them.
- Do not claim review, validation, or production readiness that did not happen.
- Re-run expert alignment after material model, prompt, tool, or policy changes.
- Keep sensitive traces local unless the user explicitly authorizes an external model or service.
