"""Local-only model diagnostics."""
import json
from hmac import compare_digest
from pathlib import Path
import sys
import uuid

from vectory_interpret.contract import MODEL, REVISION, MAX_BYTES, LAYERS, Manifest, Report, digest, decode, table, coverage
from vectory_interpret.pairs import experiment_name, example, parse, recipe, approval_match, builtins_by_recipe


def register(subparsers):
    parser = subparsers.add_parser("interpret", help="Test a controlled open-model contrast locally.")
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("validate", "run", "inspect", "example", "schema"):
        command = commands.add_parser(name)
        command.set_defaults(func=run)
        if name in ("validate", "run"):
            inputs = command.add_mutually_exclusive_group(required=True)
            inputs.add_argument("pairs", type=Path, nargs="?")
            inputs.add_argument("--manifest", type=Path, help="Use the built-in experiment for a project.")
            command.add_argument("--expect-manifest", help="Fingerprint shown separately in Vectory App")
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--layers", type=int, nargs="+")
            command.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
            command.add_argument("--timeout", type=int, default=900)
            if name == "run":
                command.add_argument("--out", type=Path, required=True)
        if name == "example":
            command.add_argument("--preset", choices=("refund-policy", "approval-match"),
                                 default="refund-policy", help="Choose policy reasoning or explicit status matching.")
        if name == "inspect":
            command.add_argument("report", type=Path)


def read(path):
    with path.open("rb") as src:
        return src.read(MAX_BYTES + 1)


def run(args):
    if args.operation == "example":
        for pair in (approval_match() if args.preset == "approval-match" else example()):
            print(pair.model_dump_json())
        return 0
    if args.operation == "schema":
        print(json.dumps(Report.model_json_schema(), indent=2))
        return 0
    if args.operation == "inspect":
        report = Report.model_validate(decode(read(args.report)))
        print(coverage(report))
        print(experiment_name(report), report.manifest.model, report.source, report.passes, "passes")
        for item in report.results:
            print(item.pair, item.split, item.status, item.scores or "")
        for row in table(report):
            print(json.dumps(row, ensure_ascii=False))
        return 0
    if not 1 <= args.timeout <= 86400:
        raise ValueError("Set a timeout between 1 and 86400 seconds")
    if args.manifest:
        if args.layers:
            raise ValueError("Project experiments set their own layers")
        manifest = Manifest.model_validate(decode(read(args.manifest)))
        if (not args.expect_manifest or not args.expect_manifest.isascii() or manifest.binding == "0" * 64
                or not compare_digest(digest(manifest.model_dump()), args.expect_manifest)):
            raise ValueError("Verify --expect-manifest against the fingerprint shown in the project")
        pairs = builtins_by_recipe().get(manifest.recipe)
        if manifest.layers != LAYERS or pairs is None:
            raise ValueError("Unsupported project recipe")
    else:
        if args.expect_manifest:
            raise ValueError("Use --expect-manifest only with --manifest")
        pairs = parse(read(args.pairs))
        manifest = Manifest(version="study-v1", study=uuid.uuid4().hex, binding="0" * 64,
                            model=MODEL, revision=REVISION, recipe=recipe(pairs), layers=args.layers or LAYERS)
    validate = args.operation == "validate"
    if not validate and args.out.exists():
        raise ValueError("Choose a new output path to avoid stale reports")
    from vectory_interpret.engine import execute
    try:
        result = execute(args.model_dir.resolve(), pairs, manifest, args.device, args.timeout, validate)
    except (ImportError, RuntimeError, MemoryError, TimeoutError) as exc:
        print(f"Experiment unfinished ({type(exc).__name__}). Check the interpret extra, device and time budget.",
              file=sys.stderr)
        return 3
    if validate:
        print(json.dumps({"pairs": result, "maximum_passes": result.count("aligned") * (5 + 3 * len(manifest.layers))}))
        return 0 if all(v == "aligned" for v in result) else 4
    from components.eval_workflow.workspace import save_json_artifact
    save_json_artifact(args.out, result.model_dump(mode="json"))
    print(f"Recorded {len(result.results)} pairs and {result.passes} passes. Inspect all exclusions and controls.")
    return 0 if any(item.status == "measured" for item in result.results) else 4
