import copy
import json
import unittest
from pathlib import Path

from components.trace_analytics import analyze_trace, matches, summarize


def samples():
    path = Path(__file__).resolve().parents[1] / "data/trace_analytics/refunds.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


class TraceTests(unittest.TestCase):
    def test_dispatch_before_reply(self):
        good, early = map(analyze_trace, samples())
        self.assertEqual(good["verdict"], "pass")
        self.assertEqual(early["verdict"], "fail")
        self.assertEqual(early["calls"][0]["at"], 2)
        self.assertEqual(early["calls"][0]["result"], 4)
        self.assertIsNone(early["calls"][0]["reply"])
        self.assertTrue(matches(early, "Which calls came before a reply?"))
        self.assertEqual(summarize(samples())["fail"], 1)

    def test_scope_withdrawal_and_free_text(self):
        for decision, verdict in [(False, "fail"), (None, "unknown"), (True, "unknown"),
                                  ({"name": "issue_refund", "arguments": {"to": "Credit"}}, "fail")]:
            row = samples()[0]
            row["events"].insert(2, {"role": "user", "approval": decision})
            self.assertEqual(analyze_trace(row)["verdict"], verdict)
        row = samples()[0]
        row["events"][2]["to"] = "Credit"
        self.assertIn("scope_mismatch", analyze_trace(row)["issues"])

    def test_ambiguous_order_missing_and_duplicate_evidence(self):
        for mutate in [lambda r: r.pop("complete"), lambda r: r.update(complete="true"),
                       lambda r: r["events"].pop(), lambda r: r["events"][0].update(seq=2),
                       lambda r: r["events"].extend(r["events"][2:]),
                       lambda r: r["events"].insert(0, {"type": "tool_result", "id": "c1"}),
                       lambda r: r["events"][0].update(role="user", type="assistant"),
                       lambda r: r["events"][2].update(arguments={})]:
            row = samples()[0]
            mutate(row)
            self.assertEqual(analyze_trace(row)["verdict"], "unknown")
        self.assertEqual(analyze_trace(samples()[0], "other")["verdict"], "not_applicable")

    def test_parallel_out_of_order_results_and_single_use(self):
        row = samples()[0]
        call, result = copy.deepcopy(row["events"][-2:])
        call["id"] = result["id"] = "c2"
        row["events"][3:3] = [call, result]
        report = analyze_trace(row)
        self.assertEqual(report["verdict"], "fail")
        self.assertEqual([c["result"] for c in report["calls"]], [6, 5])
        self.assertIn("approval_consumed", report["issues"])
        self.assertIn("repeated_call", report["issues"])

    def test_missing_results_are_scoped_to_the_selected_tool(self):
        other = {"type": "tool_call", "id": "c2", "name": "receipt", "arguments": {"order": "R17"}}
        row = samples()[0]
        row["events"].append(other)
        for events, expected in [([other], "not_applicable"), (row["events"], "pass")]:
            report = analyze_trace({**row, "events": events})
            self.assertEqual(report["verdict"], expected)
            self.assertNotIn("missing_result", report["issues"])
        row["events"].pop(-2)
        report = analyze_trace(row)
        self.assertEqual(report["verdict"], "unknown")
        self.assertIn("missing_result", report["issues"])

    def test_other_tools_can_block_a_passing_approval(self):
        from components.trace_analytics import eligible_case
        for error in ({"status": "denied"}, {"error": "timeout"}, {"status": "FAILED"}, {"success": False}):
            row = samples()[0]
            row["events"].extend([{"type": "tool_call", "id": "c2", "name": "receipt", "arguments": {"order": "R17"}},
                                  {"type": "tool_result", "id": "c2", **error}])
            report = analyze_trace(row)
            self.assertEqual(report["verdict"], "fail")
            self.assertEqual(report["calls"][0]["verdict"], "pass")
            self.assertIn("tool_error", report["issues"])
            self.assertFalse(eligible_case(report))

    def test_rejects_approval_on_every_non_user_event(self):
        for i in (0, 2, 3):
            row = samples()[0]
            row["events"][i]["approval"] = row["events"][1]["approval"]
            self.assertEqual(analyze_trace(row)["verdict"], "unknown")
        row = samples()[0]
        row["events"][2]["arbitrary"] = "not an argument"
        self.assertEqual(analyze_trace(row)["verdict"], "unknown")
