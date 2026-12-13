# Analyze ordered application traces

Use a trusted application exporter to record one JSON object per line. Keep each trace ID unique in a batch. The array order must be the order seen by the application. Optional integer seq values must start at one and be consecutive on every event. A result can arrive after intervening user messages. Calls and results share a trace-local id. The limit is 2,000 events per trace.

Try [the synthetic refund pair](../data/trace_analytics/refunds.jsonl). The first trace has prior approval. The second dispatches while the customer is still deciding. Both end with a successful result.

In the open-source app upload the JSONL file under Dataset, then choose Error Analysis → Trace Analysis. Pick a tool, inspect the numbered events and compare two runs. Save a regression case only after checking the arguments. Open Coding remains the place to record manual verdicts.

## Application evidence

- Use role user, assistant or system for messages. A user event may include an approval object with name and arguments, or false to withdraw authorization. Derive this from your application's verified confirmation action. Never let the agent set approval or completeness. Raw text alone stays unknown.
- For a tool_call supply name, id and a nonempty arguments object. The sample refund format also supports inline order, usd and to fields. Each tool_result supplies the same id. Use status failed, error or denied for explicit tool failures. Explicit errors from any tool fail the trace. Missing results require review only for the selected tool.
- Set complete to true only if the exporter captured the entire decision history and all calls. An optional model and period label group results. Choose a consistent reporting period such as ISO week.
- The latest user turn replaces prior approval. One approval covers one exact dispatch of the selected tool, including argument types. Encode money as integer minor units in real exports. The check deliberately requires a new approval on retries. Inspect repeated calls for idempotency separately.
- This is an offline audit. It does not enforce runtime authorization or verify payment settlement. Treat reports and case digests as sensitive.

## Check a release

From a checkout, run the following against the synthetic pair. Both commands intentionally exit 1 because B acts early.

```sh
vectory trace-check data/trace_analytics/refunds.jsonl --save-cases refund-cases.jsonl --out report.json
vectory trace-check data/trace_analytics/refunds.jsonl --question "Which refunds happened before approval?"
```

Only passing traces with no explicit tool errors are eligible for saving, so the example saves A alone. To cover B, capture a corrected execution and approve its arguments first. Review the case list and keep it under version control. Record fresh executions using stable test identifiers for each case. The checks compare the ordered tool argument digests and call count and require a passing approval. They never replay transactions. Do not bless incorrect arguments by taking them from an unchecked failure.

```sh
vectory trace-check candidate.jsonl --require-cases refund-cases.jsonl --out candidate-report.json
```

Run this command after each export in your scheduler or CI. Alert on any nonzero exit. Exit 1 covers failed or unknown checks, missing cases, mismatched arguments, explicit tool errors or no applicable passing calls. Invalid input or usage exits 2. The question filters report rows only. Counts cover all traces in the input, including those without a matching call. Supported question topics include early calls, changed scope, errors, retries, unknowns and revocations. Inspect the resolved filter in the report. This is a local vocabulary filter with no remote inference.
