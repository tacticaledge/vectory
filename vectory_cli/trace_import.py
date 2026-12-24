"""Offline importer that turns OpenTelemetry GenAI spans into Vectory trace records."""

import json
from pathlib import Path

from components.eval_workflow.workspace import save_jsonl_records
from components.otel_traces import check_span_payloads, convert_otel_spans, summarize_import


def register(subparsers):
    parser = subparsers.add_parser(
        "trace-import", help="Convert OpenTelemetry GenAI spans into reviewable Vectory traces."
    )
    parser.add_argument("input", type=Path, help="OTLP JSON span export, or JSONL with one OTLP payload per line.")
    parser.add_argument("--out", type=Path, help="Write the converted trace records as JSONL instead of stdout.")
    parser.set_defaults(func=run)


def _payload(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.casefold() != ".jsonl":
        return json.loads(text)
    payloads = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            payloads.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_no}") from error
    return payloads


def _same_file(out: Path, source: Path) -> bool:
    """True when writing to ``out`` would overwrite ``source``, including through a link."""
    try:
        return out.samefile(source)
    except OSError:
        # The output does not exist yet, so only an identical path can collide.
        return out.resolve() == source.resolve()


def run(args):
    if args.out and _same_file(args.out, args.input):
        raise ValueError("The converted traces must be written to a different path")
    payload = _payload(args.input)
    # Reject a file that mixes span payloads with ordinary records before anything is
    # written, the same rule the Dataset upload applies, since converting it would
    # drop the ordinary records without saying so.
    if not check_span_payloads(payload if isinstance(payload, list) else [payload]):
        raise ValueError("Expected an OTLP span export with trace and span IDs and span fields")
    records = convert_otel_spans(payload)
    if not records:
        raise ValueError("No spans with gen_ai attributes were found in the export")
    if not args.out:
        print("".join(json.dumps(record) + "\n" for record in records), end="")
        return 0
    # Written like every other Vectory artifact: atomically, and readable only by the
    # owner, since the converted records carry whatever prompt and tool content the
    # export captured.
    save_jsonl_records(args.out, records)
    counts = summarize_import(records)
    print(f"Converted {counts['traces']} trace(s) into {counts['events']} event(s): {args.out}")
    print(f"{counts['model_calls']} model call(s) and {counts['tool_calls']} tool call(s).")
    if counts["calls_without_usage"]:
        print(f"{counts['calls_without_usage']} model call(s) reported no token usage, which stays unknown.")
    print("Converted traces carry no completeness claim; review them with vectory discover.")
    return 0
