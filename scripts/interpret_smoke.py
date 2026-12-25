"""CI only. Fetch the public snapshot separately, then exercise the offline installed CLI."""
import json
from pathlib import Path
import subprocess
import tempfile

from vectory_interpret.contract import MODEL, REVISION, Report, decode
from vectory_interpret.engine import FILES

out = Path("interpret-artifacts")
out.mkdir()
with tempfile.TemporaryDirectory() as directory:
    for name in FILES:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "300",
                        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", "-o",
                        str(Path(directory) / name)], check=True)
    def cli(*args, expected=(0,)):
        result = subprocess.run(["vectory", "interpret", *args], stdout=subprocess.PIPE, text=True)
        if result.returncode not in expected:
            raise RuntimeError(f"Command failed: {args[0]}")
        return result.stdout
    (out / "schema.json").write_text(cli("schema"))
    pairs = out / "refunds.jsonl"
    pairs.write_text(cli("example"))
    print(cli("validate", pairs, "--model-dir", directory, expected=(0, 4)))
    report = out / "report.json"
    print(cli("run", pairs, "--model-dir", directory, "--out", report, expected=(0, 4)))
    result = Report.model_validate(decode(report.read_bytes()))
    summary = cli("inspect", report)
    print(summary)
    assert "Refund policy" in summary
    print(result.seconds, result.peak_rss_bytes)
    assert any(row.status == "measured" for row in result.results)
    assert all(row.status != "control_failed" for row in result.results)

    matching = out / "approval-match.jsonl"
    matching.write_text(cli("example", "--preset", "approval-match"))
    matched = out / "approval-match.json"
    print(cli("run", matching, "--model-dir", directory, "--out", matched))
    study = Report.model_validate(decode(matched.read_bytes()))
    summary = cli("inspect", matched)
    print(summary)
    assert "Approval matching" in summary
    assert study.source == "synthetic" and len(study.results) == 8
    assert all(row.status in ("measured", "inconclusive") for row in study.results)
    assert any(a.split == b.split == "held_out" and a.status == b.status == "measured"
               for a, b in zip(study.results[::2], study.results[1::2]))
