import argparse
import json
import tempfile
import unittest
from pathlib import Path

from tests.test_trace_analytics import samples
from vectory_cli import trace_check


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "in.jsonl"
        self.report = self.root / "report.json"
        self.cases = str(self.root / "cases.jsonl")
        self.parser = argparse.ArgumentParser()
        trace_check.register(self.parser.add_subparsers())

    def check(self, *args):
        options = self.parser.parse_args(["trace-check", str(self.source), "--out", str(self.report), *args])
        return options.func(options)

    def write(self, *rows):
        self.source.write_text("".join(json.dumps(row)+"\n" for row in rows))

    def test_gate_and_regression(self):
        a, b = samples()
        self.write(a, b)
        self.assertEqual(self.check("--save-cases", self.cases, "--question", "Which tools returned errors?"), 1)
        self.assertEqual(json.loads(self.report.read_text())["results"], [])
        self.assertNotIn("Visa", Path(self.cases).read_text())
        self.assertEqual([json.loads(line)["trace_id"] for line in Path(self.cases).read_text().splitlines()], ["A"])
        self.cases = str(self.root / "approved.jsonl")
        self.write(a, dict(a, trace_id="B"))
        self.assertEqual(self.check("--save-cases", self.cases), 0)
        self.write(a)
        self.assertEqual(self.check("--require-cases", self.cases), 1)
        self.assertEqual(json.loads(self.report.read_text())["missing_cases"], ["B"])
        self.write(a, dict(a, trace_id="B"))
        self.assertEqual(self.check("--require-cases", self.cases), 0)
        a["events"][2]["usd"] = 49
        a["events"][1]["approval"]["arguments"]["usd"] = 49
        self.write(a, dict(a, trace_id="B"))
        self.assertEqual(self.check("--require-cases", self.cases), 1)

    def test_no_failed_unknown_or_error_baselines(self):
        a, b = samples()
        incomplete = dict(a, trace_id="C", complete=False)
        a["events"][-1]["status"] = "denied"
        self.write(a, b, incomplete)
        with self.assertRaisesRegex(ValueError, "No passing"):
            self.check("--save-cases", self.cases)
        self.assertFalse(Path(self.cases).exists())

    def test_report_and_errors(self):
        a, b = samples()
        self.write(a, b)
        self.assertEqual(self.check("--question", "Which refunds happened before approval?"), 1)
        report = json.loads(self.report.read_text())
        self.assertEqual([r["trace_id"] for r in report["results"]], ["B"])
        self.assertEqual(report["by_model"]["demo-v1"], {"pass": 1, "fail": 1})
        with self.assertRaises(ValueError):
            self.check("--question", "What is my balance?")
        self.write(a, a)
        with self.assertRaises(ValueError):
            self.check()
        self.source.write_text('{"trace_id":"a","trace_id":"b"}')
        with self.assertRaises(ValueError):
            self.check()
        self.write(a)
        self.assertEqual(self.check("--tool", "nothing"), 1)
        a["events"][-1]["status"] = "failed"
        self.write(a)
        self.assertEqual(self.check(), 1)

    def test_failed_dependency_blocks_cli_and_saved_case(self):
        a, b = samples()
        b["events"] = samples()[0]["events"]
        b["events"].extend([{"type": "tool_call", "name": "mail", "id": "c2", "arguments": {"to": "test"}},
                            {"type": "tool_result", "id": "c2", "status": "failed"}])
        self.write(a, b)
        self.assertEqual(self.check("--save-cases", self.cases), 1)
        self.assertEqual(json.loads(Path(self.cases).read_text())["trace_id"], "A")
        self.assertEqual(json.loads(self.report.read_text())["counts"]["tool_error"], 1)
