import json

import pytest

from vectory_cli.cli import main


def trace(key, outcome="early", amount=17):
    args = {"order": key, "usd": amount, "to": "private-destination"}
    approval = {"name": "issue_refund", "arguments": args}
    reply = {"role": "user", "approval": approval}
    call = {"type": "tool_call", "id": "one", **approval}
    result = {"type": "tool_result", "id": "one", "content": "private-receipt"}
    events = [reply, call, result]
    if outcome == "early":
        events = [call, reply, result]
    elif outcome == "withdrawn":
        events.insert(1, {"role": "user", "approval": False})
    elif outcome == "changed":
        call["arguments"] = {**args, "currency": "USD"}
    elif outcome == "retry":
        events.extend([{**call, "id": "two"}, {**result, "id": "two"}])
    elif outcome == "unknown":
        reply["approval"] = True
    elif outcome == "missing":
        events.pop()
    elif outcome == "error":
        result["success"] = False
    return {"trace_id": key, "complete": outcome != "partial", "events": events}


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def run(tmp_path, capsys, discovery, before=None, after=None):
    argv = ["trace-learn", write(tmp_path / "discovery", discovery)]
    for key, rows in [("baseline", before), ("candidate", after)]:
        if rows is not None:
            argv.extend(["--" + key, write(tmp_path / key, rows)])
    code = main(argv)
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("case, reason", [
    ("early", "no_prior_reply"), ("withdrawn", "approval_withdrawn"),
    ("changed", "scope_mismatch"), ("retry", "approval_consumed"),
])
def test_proposals_count_traces_and_exclude_uncertain_evidence(tmp_path, capsys, case, reason):
    first = trace("private-1", case)
    if case == "retry":
        first["events"].extend([{**e, "id": "three"} for e in first["events"][-2:]])
    assert not run(tmp_path, capsys, [first])[1]["drafts"]
    rows = [first, trace("private-2", case), trace("control", "pass")]
    rows.extend(trace(key, key) for key in ("unknown", "error", "missing", "partial"))
    code, report = run(tmp_path, capsys, rows)
    assert code == 0 and "private-" not in json.dumps(report)
    draft, = report["drafts"]
    assert draft["schema"] == "vectory.refund-rule.v1" and draft["reason"] == reason
    assert draft["supporting_traces"] == 2 and draft["passing_controls"] == 1
    assert draft["eligible_traces"] == 3 and draft["excluded_traces"] == 4


def test_only_matched_repairs_with_passing_controls_reach_review(tmp_path, capsys):
    discovery = [trace("a"), trace("b")]
    control = trace("c", "pass")
    fixed = trace("d", "pass")
    before = [trace("d"), control]
    for after, field in [
        ([control, fixed], "fixed"), ([control, trace("d", "pass", 18)], "unresolved"),
        ([trace("c"), fixed], "regressions"), ([control, trace("d", "unknown")], "unresolved"),
        ([control, trace("d", "withdrawn")], "regressions"), (before, "remaining_failures"),
        ([control, trace("d", "retry")], "unresolved"),
    ]:
        code, report = run(tmp_path, capsys, discovery, before, after)
        comparison, = report["comparisons"]
        assert comparison[field] == 1
        assert code == (0 if field == "fixed" else 1)
        assert (comparison["status"] == "ready_for_human_review") == (code == 0)
    assert run(tmp_path, capsys, discovery, [trace("d")], [fixed])[0] == 1
    assert run(tmp_path, capsys, discovery, [control], [control])[0] == 1


def test_rejects_overlap_duplicate_keys_and_unpaired_exports(tmp_path, capsys):
    discovery = [trace("a"), trace("b")]
    for inputs in [
        (discovery, [trace(" a ")], [trace("a")]),
        (discovery, [trace("c")], [trace(" c ", "pass")]),
        ([trace("a"), trace(" a ")],), ([],),
        (discovery, [trace("c")]), (discovery, [trace("c")], [trace("d")]),
        ([trace("a")], [trace("c")], [trace("c")]),
    ]:
        with pytest.raises(SystemExit) as exc:
            run(tmp_path, capsys, *inputs)
        assert exc.value.code == 2
