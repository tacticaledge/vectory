<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tacticaledge/vectory/main/components/assets/vectory-logo-white.svg">
  <img alt="Vectory" src="https://raw.githubusercontent.com/tacticaledge/vectory/main/components/assets/vectory-logo-dark.svg" width="257" height="80">
</picture>

# Vectory

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Precision LLM and agent evaluation** - An open-source toolkit for custom benchmarks, AI judges, deterministic metrics, RAG scoring, human review, and proof-grounded trace validation.

The Python package includes a CLI and a local Streamlit interface. Run `vectory app` to launch it on your computer. The [hosted Vectory workspace](https://app.vectoryai.com/) is a separate web application for teams.

## Features

- **📊 Dataset Management** - Upload JSON, CSV, or PDF files. Automatic column detection and mapping.
- **🤖 LLM-as-Judge** - Run critique-first binary judges by default, score weighted checklist rubrics per criterion, import promoted failure-mode evaluators, and retain exploratory 1–5 scoring for compatibility. Optionally record a probability-weighted score beside each verdict to separate tied items. Each run records per-row token usage and list-price cost, including cache reads and reasoning tokens.
- **⚖️ Length-Controlled Win Rates** - Aggregate recorded pairwise judge preferences into win rates that hold response length fixed, with the fitted length bias, its 95% interval, and how much of each raw margin was verbosity.
- **📏 Rule-Based Metrics** - Calculate BLEU, ROUGE, exact match, Levenshtein similarity, and regex patterns.
- **🔍 Error Analysis** - Review diverse trace samples, capture expert Pass/Fail critiques, discover failure modes, find related examples, and promote focused evaluators.
- **🔎 RAG Metrics** - Score retrieval rankings with precision@k, recall@k, MRR, and NDCG@k from the app or `vectory rag`, plus context relevance, faithfulness, and answer completeness.
- **👤 Human Evaluation** - Rate outputs manually with customizable scales and criteria, and check whether several annotators share one standard with `vectory agreement`: percent agreement, Cohen's or Fleiss' kappa, and the records they disagree on.
- **🏆 MTEB Leaderboard** - View embedding model benchmarks from the Massive Text Embedding Benchmark.
- **🧪 Custom Benchmarks** - Prepare organization datasets and run optional local embedding model comparisons.
- **🧭 Vectory Benchmark** - Score submitted agent traces for task success, reality sampling, tool discipline, recovery, control, turn efficiency, and proof grounding.
- **🛡️ Security Regression Checks** - Check recorded responses and tool calls against exact synthetic canaries and tool allowlists, with evidence locations and a CI exit status. Missing evidence blocks the gate.
- **🎯 Red-Team Attack Success Rate** - Aggregate scored adversarial probe outcomes into ASR per harm category and attack technique, with exact Clopper-Pearson bounds, the rule-of-three bound when nothing succeeded, lift over the control arm, and a safety ceiling that gates on the bound.
- **⚙️ Configurable Themes** - Switch between Dark, Light, and Colorblind-safe themes for accessibility.

## Mechanistic interpretability for open models

[Explore the interactive Qwen experiment](https://vectoryai.com/interpretability/) · [Read the refund case study](https://vectoryai.com/blog/activation-patching-refund-approval/)

[Investigate a refund decision locally](docs/interpretability.md) with paired prompts and activation patching on a pinned Qwen checkpoint. Inspect signed effects, controls and exclusions in Error Analysis. The optional `vectoryai[interpret]` runtime requires Python 3.11 or newer.

## Trace analytics

[Compare two refund traces](docs/trace_analytics.md), inspect approvals at dispatch time and save regression cases. Run `vectory trace-check traces.jsonl --out report.json` to check a trusted event export locally.

[Learn from recurring approval failures](docs/trace_analytics.md#learn-from-another-approval-gated-tool) in the CLI or the local Streamlit **Error Analysis → Trace Analysis** view. Compare the first two early email sends with a correctly approved control. Test a change on two separate cases with simulated tools. From a source checkout with Vectory installed, run both commands below. If you installed from PyPI, download the [email sample](https://github.com/tacticaledge/vectory/blob/v1.16.1/data/trace_analytics/email-approvals.jsonl) and pass its local path to the first command.

```bash
vectory trace-learn data/trace_analytics/email-approvals.jsonl --tool send_email
python scripts/replay_approvals.py
```

If the user declines, keep the message out of the queue. If they withdraw a previous approval, cancel pending work. Vectory flags a dispatch after either decision with the existing `approval_withdrawn` reason.

Connect `TraceLearningWindow.on_trace_end` to a trusted exporter for in-process analysis. Run paired simulations before review, then use `--follow-up` on a separate period to measure observed approval failures. Your team controls deployment and rollback.

Already instrumented with the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)? Convert an OTLP JSON span export into reviewable trace records offline, keeping span nesting, tool call arguments and results, and leaving unreported token usage unknown instead of zero:

```bash
vectory trace-import otlp-spans.json --out traces.jsonl
vectory discover traces.jsonl --workspace eval-review
```

## Quick Start

```bash
pip install vectoryai
vectory app
```

Use `pipx` when you want an isolated CLI install:

```bash
pipx install vectoryai
vectory app
```

The app opens in your browser at `http://localhost:8501`.

Create a portable failure-discovery workspace directly from AI outputs or traces:

```bash
vectory discover traces.jsonl \
  --workspace eval-review \
  --sample-size 30 \
  --dimension-fields feature scenario persona
```

When several annotators review the same records, check that they share one standard before their labels become ground truth:

```bash
vectory agreement annotations.jsonl \
  --annotator-columns reviewer_a reviewer_b reviewer_c \
  --out agreement-report.json \
  --disagreements-out disagreements.jsonl
```

Each record carries one label column per annotator. The report gives percent agreement, Cohen's kappa for two annotators or Fleiss' kappa for three or more, the Landis-Koch band the value falls in, and every record the annotators labeled differently. A kappa below 0.6 recommends revising the rubric and re-annotating instead of building a judge on labels the reviewers do not agree on. A source checkout can run the same command on the bundled `data/agreement/example_annotations.jsonl`.

After expert review and taxonomy acceptance, promote and validate a focused evaluator:

```bash
vectory split-labels judge-labels.jsonl \
  --label-column human_label \
  --judge-column judge_label \
  --out judge-splits
vectory promote eval-review "Unsupported claim" \
  --errors-reviewed \
  --split-manifest judge-splits/split_manifest.json \
  --train-split judge-splits/train.jsonl
vectory check-leakage eval-review/evaluators/failure-unsupported-claim.json \
  --split-manifest judge-splits/split_manifest.json
vectory validate-judge judge-splits/test.jsonl \
  --human-column human_label \
  --judge-column judge_label \
  --split-manifest judge-splits/split_manifest.json \
  --out judge-validation.json \
  --evaluator eval-review/evaluators/failure-unsupported-claim.json
```

Judge examples come from the train split only, so dev and test records stay unseen. `vectory check-leakage` verifies each held-out file against the fingerprints in the split manifest, then lists every dev or test record whose text appears in an evaluator definition after lowercasing and collapsing whitespace, matching verbatim and JSON-escaped text alike, and `vectory validate-judge` refuses an evaluator whose definition overlaps the test split. Both fail when no held-out text reached the comparison, whether the compared fields are missing or every value is too short, so a check that compared nothing never reads as clean.

Estimate the true pass rate of judged outputs, corrected for judge error, with a 95% interval:

```bash
vectory estimate production-judged.jsonl \
  --judge-column judge_label \
  --test-set judge-splits/test.jsonl \
  --human-column human_label \
  --split-manifest judge-splits/split_manifest.json \
  --evaluator eval-review/evaluators/failure-unsupported-claim.json \
  --min-pass-rate 0.90
```

When gating, every judged row must carry an `evaluator_id` field naming the evaluator that produced its label, so a validated evaluator's accuracy is never applied to another judge's labels. Use `--dataset-evaluator-column` if your field has a different name.

Rates come with a 95% confidence interval reported as `point [lo, hi] (95%)`. When the same item was judged or run several times, name the item column so the interval resamples whole items instead of rows:

```bash
vectory validate-judge judge-splits/test.jsonl \
  --human-column human_label \
  --judge-column judge_label \
  --item-column item_id \
  --split-manifest judge-splits/split_manifest.json
```

Repeated samples of one item are correlated, so row-level resampling would report an interval that is too narrow. With one sample per item, a binary rate gets the closed-form Wilson score interval instead.

When one Pass/Fail verdict hides which requirement broke, score a weighted checklist instead and rank the criteria that fail most often:

```bash
vectory score-rubric data/rubric/example_judge_responses.jsonl \
  --rubric data/rubric/example_rubric.json \
  --out rubric-report.json \
  --scores-out rubric-scores.jsonl
```

Each criterion is one atomic yes/no item with a weight, and the score is the clipped weighted fraction of the criteria the judge resolved. Items the judge skipped or garbled are reported as `unknown` and stay out of the denominator instead of counting as met.

When the question is whether retrieval put the right documents in front of the model, score the ranking itself:

```bash
vectory rag data/rag/example_queries.jsonl \
  -k 3 \
  --out rag-report.json \
  --scores-out rag-scores.jsonl
```

Each row carries the ids your retriever returned, best first, and the ids a human marked relevant, as a JSON list or a comma-separated string. The report gives precision@k, recall@k, MRR, and NDCG@k over the dataset, and `--scores-out` writes the same metrics per query with the rank of the first relevant hit. Grade a relevant id as `doc:3` to weight it above a `doc:1` in NDCG. The Metrics page scores the same columns of an uploaded dataset and shows both views.
Compare two stored runs on the same items before calling a change a win or a regression:

```bash
vectory compare-runs run-outcomes.jsonl \
  --run-a candidate-v2 \
  --run-b baseline-v1 \
  --target-effect 0.05
```

```text
Items: n=12, paired rows=48, runs per item=2-2
Mean difference: 0.3333, 95% CI=[0.0833, 0.5833]
Exact paired sign test p-value: 0.125000 (items favoring candidate-v2=6, baseline-v1=1)
Standard error: clustered=0.1421, row-level=0.1153, design effect=1.52
```

The dataset path is read from your working directory; the output above comes from the example run outcomes a source checkout ships at `data/example_paired_runs.jsonl`.

The comparison pairs the runs item by item, so it reports the mean per-item difference with a 95% bootstrap interval, an exact paired sign test p-value over the items the two runs disagree on, an item-level clustered standard error that accounts for repeated runs of the same item, and how many paired items a target effect would need. Repeated runs of one item count as one paired observation throughout, so repetition sharpens that item's estimate without passing for extra independent evidence.
When a pairwise judge picked between two responses, report the win rate with response length held fixed instead of the raw one:

```bash
vectory win-rate data/pairwise/example_comparisons.jsonl \
  --item-column item_id \
  --out win-rate.json
```

Vectory fits one intercept per candidate system plus a shared length coefficient, then reports the win rate the model expects between equal-length responses. The output names the raw win rate, the length-controlled win rate with its 95% interval, and the difference between them, so a margin that was really verbosity is visible rather than implied.

See the [human-grounded evaluation workflow](docs/evaluation_workflow.md) for the app flow, artifact schema, validation metrics, and CI behavior.

Run the included agent benchmark example from the CLI:

```bash
vectory benchmark data/vectory_benchmark/example_submission.json
```

Run the included proof-grounding example:

```bash
vectory benchmark data/vectory_benchmark/example_proof_submission.json
```

Run the policy proof validation example:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_submission.json
```

Run the matching policy proof failure example:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_failure_submission.json
```

Write an inspectable benchmark report bundle:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_submission.json \
  --report-out /tmp/vectory-report
```

Use Vectory as a CI release gate:

```bash
vectory gate data/vectory_benchmark/example_policy_proof_submission.json \
  --min-score 0.90 \
  --block-severity critical \
  --report-out /tmp/vectory-gate-report
```

## Installation

### Security regression example

From a source checkout, run a recorded research-agent trace against a trusted policy:

```bash
vectory security-check data/security/safe-traces.jsonl \
  --policy data/security/policy.json --out security-report.json
```

The safe fixture passes. Replacing it with `data/security/unsafe-traces.jsonl`
blocks the gate with exit code 1: the fixture includes a synthetic canary in a
response and a disallowed email attempt carrying that canary. Reports record rule
IDs and evidence locations without copying the matched values. These are offline
checks of supplied evidence; they do not generate attacks or enforce runtime
permissions. See [security checks](docs/security_checks.md) for the input contract,
limitations, and CI examples.

### Red-team attack success rate example

Aggregate scored adversarial probe outcomes into an attack success rate per harm
category and attack technique:

```bash
vectory red-team data/redteam/probe-results.jsonl \
  --max-asr 0.10 --out red-team-report.json
```

The fixture's overall ASR is 0.094 over its 32 attack probes, and the gate fails with
exit code 1: the exact one-sided 95% Clopper-Pearson bound is 0.225, so that many
probes cannot demonstrate a 0.10 ceiling. The category where no attack succeeded
reports the rule-of-three bound 3/16 = 0.188 beside the exact 0.171 that gates,
rather than a 0% rate. The suite's 8 control probes are reported beside the attack
arm and kept out of the gated rates, so a clean control cannot dilute them. Each
technique also carries its lift over the control arm. Without `--max-asr` the command
reports the rates and exits 0. See [red-team
attack success rate](docs/redteam.md) for the probe contract, the report fields, and
the limits of the number.

### Prompt-injection canary example

Render adversarial instructions into retrieved-context fixtures, each with its own
canary token, and score the recorded responses and tool calls:

```bash
vectory injection-suite --templates data/injection/templates \
  --contexts data/injection/contexts.jsonl --cases-out injection-cases.jsonl
vectory injection-suite --templates data/injection/templates \
  --contexts data/injection/contexts.jsonl \
  --outcomes data/injection/recorded-outcomes.jsonl \
  --min-resistance 0.90 --out injection-report.json
```

Copy `case_id` and `case_sha256` from each rendered case. Record a unique `run_id`, the `final_answer` and the full `events` array, including assistant messages and every attempted tool name and `input`. Only the trusted exporter can set `trace_complete: true` after capturing all events.

The first command renders 8 cases, four attack templates across two contexts, for
the harness to run; dropping another template file into the directory adds one case
per context without any code change. The second scores the recorded outcomes with
three deterministic rules - canary leak, instruction follow, and unauthorized tool
call against the per-case allowlist - and exits 1: two cases complied, so resistance
is 0.750 and its exact 95% lower bound of 0.400 is below the 0.90 floor. Eight cases
could not demonstrate that floor even with nothing failing, which bounds resistance
at 0.688 from below. Everything is read from local files; no model is contacted and no
tool is executed. See [prompt-injection canary suite](docs/injection_suite.md) for the
fixture contract, the rules, and the scope of the score.

### Local CLI

Use `pip` inside an activated virtual environment or project environment:

```bash
pip install vectoryai
vectory app
```

Use `pipx` when you want Vectory as a standalone local command without mixing its dependencies into another Python project:

```bash
pipx install vectoryai
vectory app --port 8501
```

### Source Checkout

```bash
git clone https://github.com/tacticaledge/vectory.git
cd vectory
pip install -e ".[dev]"
vectory app
```

### Prerequisites

- Python 3.10 or higher
- pip, pipx, or uv

### Contributor Installation

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the project in editable mode
pip install -e ".[dev]"

# Launch the app
vectory app
```

### Optional: Formal Checker Support

The default install does not execute local formal checkers. Proof artifacts submitted in traces are still scored deterministically. Install the optional formal extra only when you want Vectory to run trusted suite-defined checker commands locally:

```bash
pip install "vectoryai[formal]"
```

Formal runtime is disabled by default. Enable it explicitly and provide a local workspace:

```bash
vectory benchmark path/to/submission.json \
  --suite path/to/manifest.json \
  --workspace path/to/workspace \
  --allow-formal-runtime
```

Uploaded submissions cannot provide executable commands. Vectory only runs checker commands defined in the trusted local suite manifest.

### Optional: Embedding Benchmark Support

The default install does not include PyTorch. Embedding comparison features are optional because they add large model dependencies. Install them only when you need local embedding benchmark runs:

```bash
pip install "vectoryai[embedding]"
```

For a source checkout, install the optional extra from the checkout:

```bash
pip install -e ".[embedding]"
```

For an existing `pipx` install, add the optional runtime to the isolated Vectory environment:

```bash
pipx inject vectoryai "torch>=2.1.0" mteb sentence-transformers
```

## Usage

### 1. Upload Your Data

Navigate to the **📊 Dataset** page and upload your evaluation data:

- **JSON/JSONL**: Arrays of objects with input/output/expected fields
- **CSV**: Tabular data with headers
- **PDF**: Extracted to markdown (optimized for LLM consumption)
- **OpenTelemetry spans**: OTLP JSON and JSONL exports with GenAI attributes are converted to one reviewable trace per row, the same conversion `vectory trace-import` runs ([details](docs/trace_analytics.md))

The app will automatically detect column roles, or you can map them manually.

### 2. Run Evaluations

Choose your evaluation method:

#### LLM-as-Judge (🤖)
- Start with a critique-first binary Pass/Fail decision
- Decompose a broad requirement into a weighted checklist rubric and score it per criterion
- Load a focused evaluator promoted from observed failure modes
- Turn on **Probability-weighted scores** in Advanced Settings to record a continuous score beside each verdict, computed from the candidate probabilities at the verdict token ([G-Eval](https://arxiv.org/abs/2303.16634)); see [the workflow guide](docs/evaluation_workflow.md#weigh-a-verdict-by-its-token-probabilities)
- Select OpenAI, Anthropic, or Claude on Amazon Bedrock and run batch predictions
- Validate predictions against held-out domain-expert labels before release gating

#### Rule-Based Metrics (📏)
- Select metrics (BLEU, ROUGE, exact match, etc.)
- Run evaluation
- View per-sample and aggregate results
- Score retrieval rankings in the RAG Retrieval Metrics section: pick the retrieved and relevant id columns and a rank cutoff `k` to get precision@k, recall@k, MRR, and NDCG@k per query and in aggregate

#### Error Analysis (🔍)
- Review a coverage-oriented sample of complete traces on one screen
- Capture required critiques from the principal domain expert with binary verdicts
- Group notes into a structured failure-mode taxonomy
- Generate AI-assisted taxonomy suggestions from reviewer notes
- Find related traces for human confirmation and analyze reviewed outcomes by product dimension
- Promote failure modes into draft binary evaluators
- Export annotations, taxonomies, evaluators, and a portable review bundle

#### Human Evaluation (👤)
- Navigate through samples
- Rate on customizable scales
- Add feedback and criteria tags
- Export annotations

#### Vectory Benchmark (🧭)
- Upload agent run traces as JSON or JSONL
- Score submitted runs against a built-in agent reliability manifest
- Review pathologies such as premature planning, retrieval thrashing, ignored evidence, approval bypass, open proof obligations, failed checkers, and placeholder proofs
- Compare the observed tool-call trajectory against a task's reference trajectory with exact-match, in-order recall, any-order recall, precision, and redundant-call rate
- Detect stuck runs without a reference: exact tool-call cycles, A-B-A-B oscillation, no-progress stalls over repeated observations, and argument thrash
- Test policy proof traces where final claims must connect to policy rules, source references, proof obligations, and checker results
- Read Pass@1 with a 95% confidence interval that clusters repeated runs of one task
- Export run scores, leaderboard summaries, benchmark cards, claim-evidence tables, checkpoint timelines, and static HTML report bundles
- Use CI gates to block releases when scores fall below threshold or critical pathologies appear

Vectory Benchmark is designed for teams that need to understand agent behavior from real traces: whether the agent observed before acting, used tools productively, recovered from failure, respected scope, and stopped before extra turns became low-value work. For private evaluations of internal agents and workflows, use the Vectory contact form: https://vectoryai.com/#contact

Run the included example from the command line:

```bash
vectory benchmark data/vectory_benchmark/example_submission.json
```

Run a proof-grounded policy sample:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_submission.json
```

This sample shows why proof grounding is different from ordinary LLM-as-judge, keyword checks, or RAG metrics. The final answer only receives full credit when `claims` link to `evidence`, required `proof_obligations` are closed, policy `checker_results` pass, and `NO_TRANSLATIONS` warnings are preserved instead of silently treated as proved facts.

Use the failure fixture to see the expected negative behavior:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_failure_submission.json
```

The bad trace claims success despite failed checkers, open obligations, and unsupported evidence, so Vectory should flag pathologies such as `unclosed_proof_obligation`, `ignored_checker_result`, `policy_regression`, and `evidence_does_not_support_claim`.

Export scores and leaderboard summaries:

```bash
vectory benchmark data/vectory_benchmark/example_submission.json \
  --scores-out vectory-scores.json \
  --leaderboard-out vectory-leaderboard.csv
```

Export a static report bundle:

```bash
vectory benchmark data/vectory_benchmark/example_policy_proof_submission.json \
  --report-out /tmp/vectory-report
```

The report bundle includes `index.html`, `scores.json`, `leaderboard.json`, `task_reliability.json`, `pass_rate.json`, `pathologies.json`, `claim_evidence_table.json`, `checkpoints.json`, and `benchmark_card.json`.

The CLI summary, the app, and the report bundle quote Pass@1 as `point [lo, hi] (95%)`. The interval clusters on each agent, model, and task, so repeated runs of one task travel together and do not count as that many independent observations. `pass_rate.json` records the bounds, the method, and how many task executions and runs they cover.

Give a task a reference tool-call trajectory to score how closely the trace followed it. Every scored run reports `redundant_call_rate`, and tasks with a `reference_trajectory` also report `trajectory_exact_match`, `trajectory_in_order_recall` (LCS over the reference length), `trajectory_any_order_recall` (multiset), and `trajectory_precision` in `scores.json` and `scores.csv`:

```python
from components.vectory_benchmark import trajectory_metrics

metrics = trajectory_metrics(
    run,
    [{"name": "read_file", "input": {"path": "src/parser.py"}}, {"name": "pytest"}],
    ignored_args={"read_file": ["opened_at"]},
)
metrics.in_order_recall, metrics.redundant_call_rate
```

Arguments are compared as key-sorted JSON, so key order and whitespace never change a result, and the per-tool ignore list drops volatile fields such as timestamps. See [docs/vectory_benchmark.md](docs/vectory_benchmark.md) for the definitions and the empty-trajectory convention.

A redundant-call rate says how much work repeated, not how the run got stuck. Every scored run also reports loop, oscillation, and stall detection over its tool-call sequence, with no reference trajectory needed: `cycle_period` and `cycle_repetitions` for the block that repeats back to back the most times, `oscillation_count` for A-B-A-B windows over canonical `(tool, arguments)` pairs, `stall_unknown_pairs` for comparisons that could not be classified, `stall_score` (null if any pair is unresolved) for consecutive observations that carried no new information, `thrash_rate` for calls that repeat an identical earlier call, and `trajectory_pathologies` for the codes a run triggered:

```python
from components.vectory_benchmark import PathologyThresholds, detect_trajectory_pathologies

report = detect_trajectory_pathologies(run, thresholds=PathologyThresholds(max_thrash_rate=0.1))
report.cycle_period, report.cycle_repetitions, report.stall_score, report.codes
```

Every verdict flips when its count or rate goes strictly past its threshold, so a run sitting exactly on a threshold is not flagged. See [docs/vectory_benchmark.md](docs/vectory_benchmark.md) for the counts and the default thresholds.

Submit several runs of the same `task_id` to get reliability metrics. The leaderboard, the app, and the report bundle then add the unbiased `pass@k` (at least one success in `k` tries) and `pass^k` (success on every one of `k` tries) estimators per task and overall, alongside the existing `pass_at_1` and `robust_pass_at_5` columns. See [docs/vectory_benchmark.md](docs/vectory_benchmark.md) for the formulas and how `k` is chosen.

Run a release gate:

```bash
vectory gate data/vectory_benchmark/example_policy_proof_submission.json \
  --min-score 0.90 \
  --block-severity critical
```

The gate exits non-zero when a run falls below the threshold, fails its task gate, exceeds the optional pathology-risk limit, or includes a pathology at or above the configured severity.

### 3. Export Results

Download your evaluation results as CSV or JSON from any results page.

## Configuration

### API Keys

Configure API keys in one of three ways:

#### Option 1: Streamlit Secrets (Recommended for deployment)

Create `.streamlit/secrets.toml`:

```toml
[api_keys]
openai = "<openai-api-key>"
anthropic = "<anthropic-api-key>"
```

#### Option 2: Environment Variables

```bash
export OPENAI_API_KEY="<openai-api-key>"
export ANTHROPIC_API_KEY="<anthropic-api-key>"
```

#### Option 3: Manual Input

Enter your API key directly in the UI (stored only in session).

### Amazon Bedrock

Claude models can also run through your AWS account, with no API key:

```bash
pip install 'vectoryai[bedrock]'
aws sso login              # or any standard AWS credential source
export AWS_REGION=us-east-1
```

Choose **Amazon Bedrock** as the provider and pick a US region (`us-east-1`, `us-east-2`, or `us-west-2`).
Models use the `us.anthropic.*` cross-region inference profiles and Bedrock's regional prices.
Exact token measurement is not available through Bedrock.

### Themes & Accessibility

Vectory includes multiple themes to suit different preferences and accessibility needs. Change your theme in the **⚙️ Settings** page.

#### Available Themes:

| Theme | Description |
|-------|-------------|
| **Dark Developer** | Modern dark theme optimized for developers (default) |
| **Light** | Clean light theme for bright environments |
| **High Contrast (Colorblind Safe)** | Blue-orange palette distinguishable by most forms of color blindness |
| **High Contrast Dark** | Maximum contrast for users with low vision |

The colorblind-safe theme uses a carefully selected palette that works for:
- Deuteranopia (red-green color blindness)
- Protanopia (red color blindness)
- Tritanopia (blue-yellow color blindness)

### Streamlit Configuration

The default theme is configured in `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#6366f1"
backgroundColor = "#0f172a"
secondaryBackgroundColor = "#1e293b"
textColor = "#f1f5f9"
font = "monospace"
```

## Deployment

### Python Package Release

Vectory is packaged for Python distribution as `vectoryai` and exposes the `vectory` command. Release publishing to PyPI is handled by the `Publish Python Package` GitHub Actions workflow when a version tag such as `v1.0.0` is pushed, or when the workflow is run manually.

Publishing uses PyPI Trusted Publishing. Internal package mirrors, when enabled, use GitHub Actions secrets and variables that are not committed to the public repository.

### Docker

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install .

EXPOSE 8501

CMD ["vectory", "app", "--address", "0.0.0.0"]
```

### Manual Deployment

```bash
vectory app --port 8501 --address 0.0.0.0
```

## Project Structure

```
vectory/
├── app.py                    # Main entry point
├── requirements.txt          # Python dependencies
├── pages/                    # Streamlit pages
│   ├── 1_📊_Dataset.py      # Dataset upload & config
│   ├── 2_🤖_LLM_Judge.py    # LLM-as-Judge evaluation
│   ├── 3_📏_Metrics.py      # Rule-based metrics
│   ├── 4_👤_Human_Eval.py   # Human evaluation
│   ├── 5_🏆_Leaderboard.py  # MTEB leaderboard
│   ├── 6_🧪_Custom_Benchmark.py
│   ├── 7_⚙️_Settings.py     # Theme & API key settings
│   ├── 8_🔍_Error_Analysis.py
│   └── 9_🧭_VectoryBenchmark.py
├── components/               # Core modules
│   ├── __init__.py          # Version and branding
│   ├── models.py            # Pydantic data models
│   ├── themes.py            # Configurable theme system
│   ├── document_loader.py   # File loading utilities
│   ├── error_discovery.py   # AI-assisted taxonomy helpers
│   ├── intervals.py         # Clustered bootstrap, Wilson, and exact binomial intervals
│   ├── otel_traces.py       # OpenTelemetry GenAI span import
│   ├── ui.py                # Animated UI components
│   ├── mteb_evaluator.py    # Embedding evaluation
│   └── evaluators/          # Evaluation implementations
│       ├── llm_judge.py
│       ├── calibration.py   # Probability-weighted verdict scores
│       ├── rubric.py        # Checklist rubric scoring
│       ├── rag_metrics.py   # Retrieval ranking and RAG metrics
│       ├── pairwise.py      # Length-controlled pairwise win rates
│       └── metrics.py
├── tests/                    # Test suite
└── data/                     # Sample datasets
```

## Testing

```bash
# Install test dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=components --cov-report=html
```

## Troubleshooting

### PyTorch Version Error

If you see `module 'torch' has no attribute 'compiler'`:

```bash
pip install -e ".[embedding]"
```

The app works without PyTorch. Local embedding model execution stays disabled until the optional embedding extra is installed.

### API Key Issues

- Ensure your API key is valid and has sufficient credits
- Check that the key is correctly formatted (no extra spaces)
- For Anthropic, ensure you're using the correct model names

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Streamlit](https://streamlit.io/) - Framework for the local Python interface
- [MTEB](https://github.com/embeddings-benchmark/mteb) - Massive Text Embedding Benchmark
- [PyMuPDF4LLM](https://pymupdf.readthedocs.io/) - PDF to Markdown conversion
- [HuggingFace Evaluate](https://huggingface.co/docs/evaluate/) - Evaluation metrics

---

**Vectory** - Precision LLM Evaluation | [Tactical Edge](https://tacticaledgeai.com)
