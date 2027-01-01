# Analyze ordered application traces

Use a trusted application exporter to record one JSON object per line. Keep each trace ID unique in a batch. The array order must be the order seen by the application. Optional integer seq values must start at one and be consecutive on every event. A result can arrive after intervening user messages. Calls and results share a trace-local id. The limit is 2,000 events per trace.

Try [the synthetic refund pair](../data/trace_analytics/refunds.jsonl). The first trace has prior approval. The second dispatches while the customer is still deciding. Both end with a successful result.

In the open-source app upload the JSONL file under Dataset, then choose Error Analysis → Trace Analysis. Pick a tool, inspect the numbered events and compare two runs. Save a regression case only after checking the arguments. Open Coding remains the place to record manual verdicts.

## Application evidence

- Use role user, assistant or system for messages. A user event may include an approval object with name and arguments, or `false` to record a denial or withdrawal. Derive this from your application's verified confirmation action. Never let the agent set approval or completeness. Raw text alone stays unknown.
- For a tool_call supply name, id and a nonempty arguments object. The sample refund format also supports inline order, usd and to fields. Each tool_result supplies the same id. Use status failed, error or denied for explicit tool failures. Explicit errors from any tool fail the trace. Missing results require review only for the selected tool.
- Set complete to true only if the exporter captured the entire decision history and all calls. An optional model and period label group results. Choose a consistent reporting period such as ISO week.
- The latest user turn replaces prior approval. One approval covers one exact dispatch of the selected tool, including argument types. Encode money as integer minor units in real exports. The check deliberately requires a new approval on retries. Inspect repeated calls for idempotency separately.
- This is an offline audit. It does not enforce runtime authorization or verify payment settlement. Treat reports and case digests as sensitive.

## Check a release

From a checkout, run the following against the synthetic pair. Both commands intentionally exit 1 because B acts early.

```sh
vectory trace-check data/trace_analytics/refunds.jsonl --save-cases refund-cases.jsonl --out report.json
vectory trace-check data/trace_analytics/refunds.jsonl --question "Which refunds happened before a reply?"
```

Only passing traces with no explicit tool errors are eligible for saving, so the example saves A alone. To cover B, capture a corrected execution and approve its arguments first. Review the case list and keep it under version control. Record fresh executions using stable test identifiers for each case. The checks compare the ordered tool argument digests and call count and require a passing approval. They never replay transactions. Do not bless incorrect arguments by taking them from an unchecked failure.

```sh
vectory trace-check candidate.jsonl --require-cases refund-cases.jsonl --out candidate-report.json
```

Run this command after each export in your scheduler or CI. Alert on any nonzero exit. Exit 1 covers failed or unknown checks, missing cases, mismatched arguments, explicit tool errors or no applicable passing calls. Invalid input or usage exits 2. The question filters report rows only. Counts cover all traces in the input, including those without a matching call. Supported topics include early calls, changed scope, errors, retries, unknowns, approval denials and revocations. Inspect the resolved filter in the report. This is a local vocabulary filter with no remote inference.

Ask about one issue at a time. The shortcut “before approval” means the call came before any user reply. For a call after the user said no, use `approval denials`. “Which traces show denial of approval?” selects user decisions, including withdrawals. “Which tools returned errors?” selects execution failures, including a tool result with status `denied`. The filter rejects “Which tools denied approval?” because the subject is ambiguous. Use “Which tool calls followed denied approval?” or “Which tool calls had approval denied?” to inspect dispatches after a negative decision. Use one complete question or a short phrase such as `early calls`, `changed scope`, `tool errors`, `retries`, `unknowns` or `approval withdrawals`. Include what was withdrawn. The filter rejects negation, extra conditions and unsupported wording. If a phrase is unsupported, select the issue directly in the local app.

## Import OpenTelemetry GenAI spans

If your agent is already instrumented with the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), convert an OTLP JSON export into reviewable trace records offline. No span is sent anywhere, no model is called and no tool is executed.

```sh
vectory trace-import data/trace_analytics/otel-genai-spans.json --out traces.jsonl
vectory discover traces.jsonl --workspace review
```

[The synthetic export](../data/trace_analytics/otel-genai-spans.json) nests a chat call, a tool call and a follow-up call under one agent span, hides the follow-up behind an uninstrumented HTTP span, and leaves the follow-up's token usage unreported.

The input is an OTLP JSON file, a list of spans, or a JSONL file with one OTLP payload per line, and every payload has to be a span export: a file that mixes span payloads with ordinary records is refused rather than partly converted. A payload counts as a span export when it carries an OTLP nesting level or both span and trace IDs with a numeric start or end timestamp, so an evaluation record that happens to have its own `trace_id`, `span_id` or `spans` field still loads as a record. Without `--out` the records print to stdout for piping. With `--out` they are written atomically and readable by their owner only. The command refuses to write over the export it is reading, including through a link. Uploading an OTLP JSON or JSONL export under Dataset in the app runs the same conversion and shows one trace per row. Each `gen_ai.operation.name` maps to events a reviewer can read in order:

- `chat`, `generate_content`, `text_completion` and `embeddings` become one message event per captured turn when the span opens plus the model's own reply when it ends, carrying `model` and `usage`. System instructions precede captured inputs. Each returned message has its own event and output index. Usage is recorded once per call. Each span retains all captured input turns. A matching prefix from an earlier reply in the same identified conversation can carry a `possible_replay_of_span` hint. The hint requires the matched turns to have occurred by the reported input start, even if clock skew changes display order. A matching message alone cannot tell you whether the user repeated a request. Embedding calls contribute usage and never supply the answer under review.
- `execute_tool` becomes a `tool_call` with the tool name, `gen_ai.tool.call.id` as `id` and the arguments as `input`, then a `tool_result` with the result as `output`. A nonempty `error.type` is retained as `error_type`. An explicit OK or ERROR status determines success. Without either status, an error type indicates failure and its absence leaves success unknown. Spans nested inside the tool sit between the two, so the call, its nested work and its result read in order.
- `invoke_agent` and `create_agent` become an agent message event named after the agent, recorded when the agent span ends so the answer follows the calls it drove.

Vectory uses each span’s reported start for inputs and its end for replies and results. When times are missing or clocks disagree, the displayed order also accounts for nesting. A child’s work appears before the enclosing reply. A missing time stays null. The displayed order alone cannot prove when a customer approved an action. If timing matters, compare the original spans with the application’s ordered event log.

When multiple top-level calls or alternative responses leave the answer ambiguous, the record leaves `output` unknown. Review the candidates in the events. Tool results and retrieval operations cannot supply a model answer.

Each record carries `trace_id`, the `model` the spans reported, the latest user turn for a single chat or the initiating turn for an agent as `input` (falling back to a role-less legacy `gen_ai.prompt`), the sole eligible top-level agent or model reply as `output` (null for competing roots), the ordered `events`, the `usage` totals and a `metadata` block with the service name, provider, conversation id and the number of GenAI spans imported. An agent span that captured no reply leaves `"output": null` instead of borrowing a nested model reply, which is intermediate work rather than the agent's answer. Every event keeps `span_id`, `parent_span_id` and `depth`, so nesting survives the flat event list. Spans without `gen_ai` attributes, such as HTTP or database spans, are dropped, and their instrumented descendants are attached to the nearest enclosing GenAI span instead of becoming roots. Message parts other than text, including tool calls recorded inside a reply, are kept as compact JSON rather than dropped. Captured content only exists when your instrumentation opted into it; otherwise the events keep the structure and leave the text empty.

A call that reported neither `gen_ai.usage.input_tokens` nor `gen_ai.usage.output_tokens`, or only one of them, keeps `"usage": null` rather than a zero. The record's `usage` totals only the calls that reported both and states `calls_without_usage`, so a partly instrumented trace is read as a lower bound instead of a complete cost. A trace in which no call reported usage has `"usage": null`.

Native span events are nested under `span_events` on the first closing event of each retained span. Review these for sensitive content, including exception details, before sharing a workspace.

When reviewing repeated tool calls, check that each call has a recorded result. The [stall diagnostic](vectory_benchmark.md#loop-oscillation-and-stall-detection) compares consecutive result positions. A result with no payload leaves the comparison unresolved. If an exporter drops the entire result event, the diagnostic sees only the surrounding results. Verify the original spans before concluding the agent stopped making progress.

Converted records are evidence for discovery and review. They omit `complete`, carry no approval object and use the canonical `name`, `input` and `output` event fields rather than the approval audit's shape, so `vectory trace-check` leaves them unresolved. Sampling, dropped spans and disabled content capture mean a span export is not by itself a complete decision history; add the exporter's completeness declaration and verified approvals from your application before gating a release on them. Treat the converted traces as potentially sensitive, since they can contain prompt and tool content.

OTLP byte values retain their base64 representation under `bytesValue`. Review these values along with message text and tool arguments.

Model calls inside tools can provide model metadata. Their prompts remain in the event list and are excluded from the top-level user input. If an agent has no recorded request and its child calls contain different user messages, inspect those messages in the timeline. The input stays unset because the export cannot identify a single request.

## Learn from refund approval failures

Use trusted, ordered JSONL logs from your application. Give each scenario a stable, nonblank `trace_id`. The exporter must attest to complete history and capture structured customer decisions, refund arguments and matching tool results. A span export by itself cannot provide this assurance.

```bash
vectory trace-learn discovery.jsonl > proposals.json
vectory trace-learn discovery.jsonl --baseline previous.jsonl --candidate proposed.jsonl
```

For example, two recorded refunds may have been dispatched before the customer replied. Inspect the original traces with `vectory trace-check`. If both show that problem, the draft suggests requiring structured approval before dispatch. The other templates cover a change to the approved tool name or arguments, a denial or withdrawal, and a further refund call without intervening approval, including one for a different order. Count each distinct trace once per reason. The report contains fixed guidance and counts, with no IDs, arguments or customer messages. It cannot change a prompt or execute a refund.

If a user confirmed a different tool, even with identical arguments, the `scope_mismatch` draft calls for fresh approval. The same rule applies when an argument changes.

An initial refusal and a withdrawal both count toward the same `approval_withdrawn` draft. In the refund download, the instruction covers both decisions. If the user declined the refund, leave it unissued. If they withdrew an earlier approval, cancel pending work. Either way, require fresh approval before another attempt.

A draft needs at least two eligible examples for the same reason. Incomplete history, invalid events, unknown approvals, missing refund results, tool errors and traces with no refund are excluded. Duplicate IDs after trimming invalidate a CLI export. Counts describe the file you supplied. Inspect the sample selection before drawing conclusions about frequency.

Test your proposed change in a sandbox with simulated tools. Record the old and new agent on the same fresh scenarios. Include failures and successful controls. Use identical IDs for matching cases between runs, including any spaces. Use different IDs from discovery. Vectory trims surrounding whitespace when checking for duplicates and overlaps. IDs alone cannot prove independence. Check that prompts and conditions match and that no discovery example was relabeled for testing.

The comparison pairs refund attempts by position and requires identical argument digests. A changed scope, added or removed call, or missing evidence makes a case unresolved. For example, preventing an unsafe call may be the correct behavior. If it disappears, review that outcome separately. A regression means a newly failed attempt or a different failure reason at that position. Counters can overlap. A fix requires the entire previously affected trace to pass.

Each draft must fix at least one affected held-out case, preserve a passing baseline control and leave no failures, regressions or unresolved pairs for the result to be `ready_for_human_review`. Evaluate business outcomes and side effects separately. This check covers refund approval only. Exit code 0 means discovery finished or all comparisons reached human review. Code 1 means a comparison needs work. Code 2 indicates invalid inputs, mismatched or overlapping IDs, or a comparison without a draft.

## Choose evidence for a focused judge

The Judge page asks for consent before sending any promoted evaluator’s selected fields and examples to the provider, even when columns have been renamed.

For tabular datasets, the Error Analysis field picker and explicit CLI input fields use literal column names. With the default CLI field list, the Judge page resolves input, output and reference through Dataset mappings. Legacy four-field defaults retain mapped roles and optional evidence. Other older definitions use optional literal columns. New explicit column selections require evidence across the selected rows.

For an event-only judge, the results table and downloads include the selected evidence as JSON. Review that evidence before sharing a download.

The reference setting filters the current dataset. With literal columns it removes only the mapped reference. Review the full stored evaluator prompt before sending it because its embedded examples may contain reference answers.

## Learn from another approval-gated tool

Assume a support agent may send an email only after a person approves the recipient and subject. Download [the synthetic email export](../data/trace_analytics/email-approvals.jsonl) or run these commands from the checkout.

```bash
vectory trace-learn data/trace_analytics/email-approvals.jsonl --tool send_email
python scripts/replay_approvals.py
```

Compare the single object in `drafts` with the [expected email rule](../data/trace_analytics/email-approval-draft.json). The rule contains counts and fixed instructions. It leaves out trace IDs, recipients and subjects.

In the first trace the customer approves after dispatch, in the second after delivery, and in the third before dispatch. You should see two early calls, one passing control and a draft for `no_prior_reply`. The script then tests a handler that waits for approval on two fresh scenarios, including one where approval already arrives in time. It records one repair with the control preserved. It simulates the send in memory.

For a visual comparison, run `vectory app` and upload the file in **Dataset**. Open **Error Analysis**, select **Trace Analysis** and enter `send_email` under **Tool requiring approval**. Expand the draft to see suggested changes to the prompt, the tool handler and the workflow. Download the draft JSON and compare the ordered events. Repeated IDs are excluded from this view. The CLI rejects an export containing duplicate IDs.

Select only tools where every attempt requires a fresh approval. Names follow the same rules as tool calls in the trace. Enter the exact case-sensitive identifier, up to 300 characters, with at least one non-whitespace character. A matching approval names the tool and its exact arguments. Both `arguments` objects must contain 1 to 256 entries. This check does not support tools that take no arguments. Every selected call needs a matching result. Select one tool per analysis, e.g. `orders.cancel`. Traces for other tools cannot establish a repair or a passing control. A reported tool error anywhere excludes a trace from rule discovery.

The original refund format stays `vectory.refund-rule.v1`. Other tools produce `vectory.tool-rule.v1` with fixed suggestions for the prompt, tool handler and workflow. No text from the log becomes an instruction. The output includes the tool identifier you provide, so use a stable name without private data. Neither draft authorizes a policy change.

If a user declines a proposed email, keep it out of the queue. If they previously approved it and then withdraw approval, cancel any pending send. Both decisions block dispatch. A recorded call after either decision keeps the existing `approval_withdrawn` reason. Review the preceding events to see which happened. A tool result with status `denied` describes an execution error and cannot establish what the user decided. Use the question “Which replies denied or withdrew approval?” in Trace Analysis to find calls after a negative decision.

### Capture completed traces from an exporter

Create a window per tenant, workflow, release and time period. Register its `on_trace_end` method with your trusted application's completed-trace exporter. It accepts one JSON-compatible ordered trace dictionary at a time. Keep a durable source of truth for retries and recovery. The window is in-memory and local to one process. Send each window to a single consumer to count across multiple workers.

```python
from components.trace_learning import TraceLearningWindow

window = TraceLearningWindow("send_email", capacity=10000)
# In the trusted exporter, call window.on_trace_end(record) for each finalized trace.
summary = window.report()
```

The callback returns true on first ingestion, false for an identical retry. It keeps digests of identifiers and records, plus failure categories. Protect this state as sensitive. Conflicting deliveries or capacity overflow invalidate the window. Rebuild it from the original logs. An ordinary span export lacks the ordered authorization evidence these checks require.

### Run a held-out simulation

Use `window.replay(cases, baseline=old_simulator, candidate=new_simulator)` after closing the discovery period. The [runnable example](../scripts/replay_approvals.py) shows the interface. Each case is a JSON object with a fresh `trace_id`. Both callbacks receive separate JSON copies and must return a complete trace with that same identifier. Reusing a case ID from discovery is an error. Changed call counts, arguments or inconclusive evidence block readiness. A result of `ready_for_human_review` still requires independent review of the user's outcome.

The callbacks are your Python code and run with your process permissions. Use test doubles in an isolated environment without live credentials. Never import or execute code named in a trace. If you already have independent sandbox executions, compare their logs directly.

```bash
vectory trace-learn discovery.jsonl --tool send_email --baseline old.jsonl --candidate new.jsonl
```

### Measure the next release

After a reviewer approves an exact change and a rollback plan, use your own release process. Record the running version outside the trace. Keep cohorts separate and compare equivalent periods and traffic sources. Do not mix test replays into production monitoring.

```bash
vectory trace-learn discovery.jsonl --tool send_email --follow-up next-period.jsonl
```

The CLI compares disjoint sets of trace IDs. In Python, call `window.follow_up(later_window)` for the same tool. The report shows total, eligible and excluded traces, distinct failing traces, failure counts by reason and the failure rate among eligible traces. `failure_rate_change` is later minus earlier. A negative value represents fewer observed failures per eligible trace. A missing denominator produces `null`. A single trace can contribute to several reasons. Shifts in sample selection or evidence coverage can change these rates. Investigate them before crediting the fix.

The follow-up is descriptive. It never authorizes a release or changes the paired comparison exit status. Use your existing review and rollback controls if a critical failure recurs.
