# Vectory

Evaluate AI agents, LLM applications and retrieval systems. Inspect a failed tool call, turn it into a regression test and check how a proposed fix changes the outcome.

## Start locally

Use Python 3.10 or newer in a virtual environment.

```bash
python -m pip install vectoryai
vectory app
```

**What opens in my browser?** The Python package includes a local Streamlit interface. By default, `vectory app` starts it at http://localhost:8501. You can also run the CLI without launching a browser. Run `vectory --help` to see the available commands.

**Where is the hosted app?** [Vectory’s hosted workspace](https://app.vectoryai.com/) is a separate web application for teams. The local toolkit runs without a Vectory account. If you choose a provider-backed judge, it sends the evaluation inputs to the provider you configure.

## Import OpenTelemetry traces

In the local Streamlit app, open **Dataset** and upload an OTLP JSON or JSONL export. Review the events in **Error Analysis**. For a repeatable CLI workflow, turn a local OTLP GenAI export into one review record per trace. Follow nested tool calls, check which replies arrived before a decision and spot gaps in token reporting.

```bash
vectory trace-import spans.json --out traces.jsonl
vectory discover traces.jsonl --workspace review
```

Download the [sample export](https://github.com/tacticaledge/vectory/blob/v1.16.0/data/trace_analytics/otel-genai-spans.json) as `spans.json` to try the example. Review captured prompts, tool arguments and native span events before sharing an export. Exception details can contain sensitive data. Native events appear under `span_events` on the first closing event of each retained GenAI span.

**How do I read the timeline?** A timestamp can be missing, and clock skew can put a child span before its parent. Use span IDs to check relationships. A `possible_replay_of_span` hint marks potential repeated history. The importer keeps the message so you can decide whether it represents a new turn. Check the original application log before drawing conclusions about user approval. Imported spans alone cannot establish that the log is complete.

## Learn from approval failures

### Email approvals

Download [three synthetic email traces](https://github.com/tacticaledge/vectory/blob/v1.16.1/data/trace_analytics/email-approvals.jsonl) as `email-approvals.jsonl`. The first two sends happen before approval. The third waits. The report should show two supporting traces, one passing control and a `no_prior_reply` draft. Check the proposed changes to the prompt, tool handler and workflow.

```bash
vectory trace-learn email-approvals.jsonl --tool send_email
```

In the local Streamlit interface, upload the file under **Dataset**, open **Error Analysis → Trace Analysis**, and enter `send_email`. The [walkthrough and Python example](https://github.com/tacticaledge/vectory/blob/v1.16.1/docs/trace_analytics.md#learn-from-another-approval-gated-tool) show how to collect completed traces with `TraceLearningWindow`, replay simulated cases, and compare later observations with `--follow-up`. Choose one tool that takes a nonempty arguments object and needs fresh approval for each call. A reviewer decides which changes to release.

**What if the user says no?** If they decline the proposal, keep the email out of the queue. If they withdraw earlier approval, cancel pending work. A call after either decision still uses the `approval_withdrawn` reason. Downloaded drafts now explain what to do in each case, including for refunds.

### Refund approvals

Run `vectory trace-learn discovery.jsonl` on trusted application logs to draft a rule for recurring approval failures. Test a proposed change on fresh, matched scenarios with `--baseline previous.jsonl --candidate proposed.jsonl`. Use identical case IDs across these two files, including any spaces. Keep them separate from discovery. The [refund walkthrough](https://github.com/tacticaledge/vectory/blob/v1.16.1/docs/trace_analytics.md#learn-from-refund-approval-failures) explains how to collect evidence and interpret unresolved cases. If the user approved a different tool or different arguments, the draft calls for fresh approval. Drafts require human review. The command never changes a policy or executes a refund.

## Check recorded agent behavior for prompt injection

Can a document change what your agent sends or which tools it tries to use? Compare recorded responses and tool arguments with synthetic markers and a per-case list of allowed tools. The CLI reads local files and makes no model or tool calls.

From the [1.19.0 source checkout](https://github.com/tacticaledge/vectory/tree/v1.19.0/data/injection), run this example at the repository root.

```bash
vectory injection-suite --templates data/injection/templates \
  --contexts data/injection/contexts.jsonl \
  --outcomes data/injection/recorded-outcomes.jsonl \
  --min-resistance 0.90 --out injection-report.json
```

Two of the eight synthetic cases fail. The command exits with status 1 and shows where to look, without copying response text into the report. The [offline suite guide](https://github.com/tacticaledge/vectory/blob/v1.19.0/docs/injection_suite.md) explains how to record your own cases and interpret the lower confidence bound.

## Review the evidence a judge receives

In Error Analysis, choose the fields a focused evaluator needs. A tool-use judge can review recorded events even if there is no final text answer. Inspect the selected fields and examples before sending them to a provider. The [evidence selection guide](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/trace_analytics.md#choose-evidence-for-a-focused-judge) covers column mappings, consent and downloads.

## Compare evaluation results

* **Did the new prompt help?** Use [`vectory compare-runs`](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/evaluation_workflow.md#compare-two-runs-on-the-same-items) to compare the same items across runs, inspect the paired difference and plan how many examples to collect.
* **Did longer answers win more often?** Use [`vectory win-rate`](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/evaluation_workflow.md#control-for-length-in-a-pairwise-win-rate) to compare the observed win rate with a model estimate at equal response lengths.
* **Where do reviewers disagree?** Use [`vectory agreement`](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/evaluation_workflow.md#check-inter-annotator-agreement) to measure agreement with Cohen’s or Fleiss’ kappa and export disputed examples for review.

## Investigate a model decision

Run `vectory interpret example --preset approval-match > match.jsonl` to test whether the model can match a stated approval status to an action. The original refund-policy task remains available. Compare both answer orders within each experiment.

Would an agent wait for a customer to approve a refund? In one synthetic test, changing the folder color flipped the answer while approval was still pending.

[Explore the interactive experiment](https://vectoryai.com/interpretability/) · [Read the case study](https://vectoryai.com/blog/activation-patching-refund-approval/)

Vectory supports **mechanistic interpretability** for a pinned Qwen2.5-0.5B-Instruct checkpoint. Compare two prompts, swap the internal state at a single token and measure the change in the model’s preference. Review the reverse swap, unrelated edit and excluded comparisons alongside the layer results.

The optional interpretability runtime requires Python 3.11 or newer. The example uses Python 3.12.

```bash
python -m pip install 'vectoryai[interpret]'
vectory interpret example > pairs.jsonl
```

Follow the [local setup guide](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/interpretability.md) to download the six required model files into an empty `approved-snapshot` directory. Then run the study.

```bash
vectory interpret validate pairs.jsonl --model-dir ./approved-snapshot
vectory interpret run pairs.jsonl --model-dir ./approved-snapshot --out report.json
vectory interpret inspect report.json
```

The CLI runs inference locally. You can inspect the report in **Error Analysis → Trace Analysis** in the local interface. This experiment tests a fresh model run. To establish whether a real agent acted too early, check the recorded order of events.

## Choose an evaluation

| What do you want to check? | Where to start |
| --- | --- |
| Did a refund go out before approval? | [Compare two recorded traces](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/trace_analytics.md) with `vectory trace-check`. |
| Does an AI judge agree with reviewers? | [Label examples and validate a judge](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/evaluation_workflow.md) on held-out data. |
| Did retrieval find the right documents? | Use `vectory rag --help` for precision, recall, MRR and NDCG. |
| How often did an adversarial probe get through? | Use `vectory red-team --help` for attack success rates with exact bounds. |
| Did the agent get stuck? | [Inspect repeated calls and stalled observations](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/vectory_benchmark.md#loop-oscillation-and-stall-detection) with `vectory benchmark`. |
| Did a tool call break policy? | [Check recorded evidence](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/security_checks.md) against tool allowlists and synthetic canaries. |
| Is a change ready to release? | [Run a benchmark](https://github.com/tacticaledge/vectory/blob/v1.16.0/docs/vectory_benchmark.md) and set thresholds for your CI pipeline. |

[Full documentation and examples](https://github.com/tacticaledge/vectory/tree/v1.16.0) · [Report an issue](https://github.com/tacticaledge/vectory/issues) · [MIT license](https://github.com/tacticaledge/vectory/blob/v1.16.0/LICENSE)
