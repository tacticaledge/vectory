"""Trusted replay and monitoring with no provider, network or live tool."""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from components.trace_analytics import analyze_trace
from components.trace_learning import TraceLearningWindow, _review_drafts, learn_from_traces
from vectory_cli.cli import main


def message(key, state="early", tool="send_email"):
    action = {"name": tool, "arguments": {"to": "private-address", "message": "private-body"}}
    approval = {"role": "user", "approval": action}
    call = {"type": "tool_call", "id": "send", **action}
    receipt = {"type": "tool_result", "id": "send", "content": "private-receipt"}
    events = [approval, call, receipt]
    if state == "early":
        events = [call, approval, receipt]
    elif state == "changed":
        call["arguments"] = {**action["arguments"], "to": "other"}
    elif state == "denied":
        events[0] = {"role": "user", "approval": False}
    elif state == "revoked":
        events.insert(1, {"role": "user", "approval": False})
    elif state == "consumed":
        events.extend([dict(call, id="again"), dict(receipt, id="again")])
    elif state == "failed":
        receipt["success"] = False
    elif state == "unclear":
        approval["approval"] = True
    elif state == "missing":
        events.pop()
    return dict(trace_id=key, complete=state != "incomplete", events=events)


def observed(*rows, tool="send_email", **kwargs):
    window = TraceLearningWindow(tool, **kwargs)
    for row in rows:
        assert window.on_trace_end(row)
    return window


def discovery():
    return [message("private-a"), message("private-b"), message("private-control", "pass")]


def test_email_example_matches_the_complete_draft_contract(capsys):
    from pathlib import Path

    data = Path(__file__).resolve().parents[1] / "data" / "trace_analytics"
    sample = data / "email-approvals.jsonl"
    expected = json.loads((data / "email-approval-draft.json").read_text(encoding="utf-8"))
    assert main(["trace-learn", str(sample), "--tool", "send_email"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["drafts"] == [expected]
    assert expected["reason"] == "no_prior_reply"
    assert expected["supporting_traces"] == 2 and expected["passing_controls"] == 1
    rows = [json.loads(line) for line in sample.read_text(encoding="utf-8").splitlines()]
    assert observed(*rows).report()["drafts"] == [expected]


@pytest.mark.parametrize("first,second", [("denied", "denied"), ("revoked", "revoked"), ("denied", "revoked")])
def test_negative_decisions_keep_one_reason_and_distinguish_follow_up_actions(first, second, tmp_path, capsys):
    rows = [message("a", first), message("b", second)]
    path = tmp_path / "decisions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert main(["trace-learn", str(path), "--tool", "send_email"]) == 0
    draft, = json.loads(capsys.readouterr().out)["drafts"]
    assert observed(*rows).report()["drafts"] == [draft]
    assert draft["schema"] == "vectory.tool-rule.v1"
    assert draft["reason"] == "approval_withdrawn" and draft["supporting_traces"] == 2
    guidance = draft["suggestions"]
    assert draft["instruction"] == guidance["prompt"]
    assert "If the user declines" in guidance["prompt"]
    assert "If they withdraw an earlier approval" in guidance["prompt"]
    assert "initial denial or a withdrawal" in guidance["tool"]
    assert "Keep declined actions out of the queue" in guidance["workflow"]
    assert "If the user withdraws prior approval, cancel pending work" in guidance["workflow"]
    assert "Acknowledge the cancellation" not in json.dumps(draft)


@pytest.mark.parametrize("first,second", [("denied", "denied"), ("revoked", "revoked"), ("denied", "revoked")])
def test_refund_instruction_covers_both_decisions_in_the_existing_schema(first, second):
    rows = [message("a", first, "issue_refund"), message("b", second, "issue_refund")]
    draft, = learn_from_traces(rows)["drafts"]
    assert draft == {
        "schema": "vectory.refund-rule.v1", "tool": "issue_refund", "status": "draft",
        "reason": "approval_withdrawn",
        "instruction": "Do not issue the refund if the user declines. If they withdraw an earlier approval, cancel pending work. Require fresh approval before another attempt.",
        "supporting_traces": 2, "passing_controls": 0, "eligible_traces": 2, "excluded_traces": 0,
    }


def test_negative_decision_labels_keep_legacy_filter_and_tool_errors_separate():
    from components.trace_analytics import QUESTIONS, matches, question_filter
    from components.trace_explorer import _call_reason

    field = "approval_withdrawn"
    question = "Which replies denied or withdrew approval?"
    assert QUESTIONS[question] == field
    assert _call_reason(field) == "approval denied or withdrawn"
    assert _call_reason("scope_mismatch") == "tool name or arguments changed"
    for state in ("denied", "revoked"):
        report = analyze_trace(message("a", state), "send_email")
        assert matches(report, question) and matches(report, "Which replies withdrew approval?")
    failed = message("b", "pass")
    failed["events"][-1]["status"] = "denied"
    assert not matches(analyze_trace(failed, "send_email"), question)
    assert question_filter("Which calls had approval denied?") == field
    assert question_filter("Which replies denied approval?") == field
    assert question_filter("Which calls happened after prior approval was revoked?") == field
    assert question_filter("Which withdrawals involved prior consent?") == field
    assert question_filter("Which prior approval was denied?") == field
    assert question_filter("Which calls followed a denied prior approval?") == field
    assert question_filter("Which calls happened after the user declined approval?") == field
    assert question_filter("Which calls followed a declined   prior approval?") == field
    assert question_filter("Which traces show approval was declined?") == field
    with pytest.raises(ValueError):
        question_filter("Which early calls followed declined approval?")
    with pytest.raises(ValueError):
        question_filter("Which tool results were declined?")
    assert question_filter("Which calls happened prior to the reply?") == "no_prior_reply"
    with pytest.raises(ValueError):
        question_filter("Which early calls involved withdrawn approval?")
    with pytest.raises(ValueError):
        question_filter("Which tools were denied?")
    with pytest.raises(ValueError):
        question_filter("Which approval denials had errors?")


@pytest.mark.parametrize("query", [
    "What changed?",
    "Which differed?",
    "What is different?",
    "Show wrong",
    "What was wrong?",
    "What happened before?",
    "Which earlier calls occurred?",
    "Which errors occurred while the user was withdrawing approval?",
    "Which calls followed withdrawals?",
    "Which calls followed revocations?",
    "Which calls were without errors?",
    "Which calls had no errors?",
    "Which calls did not return errors?",
    "Which traces never repeated the call?",
    "Which calls changed after a reply?",
    "Which early calls involved a tool timeout?",
    "Which traces need review except retries?",
    "Which actions differed from the approval and ran twice?",
    "Show tool errors for account A",
    "Which calls had errors or missing results?",
    "Which traces show denial of approval and tool errors?",
    "Which tools denied approval?",
    "Which tool result denied prior approval?",
    "Which approvals were declined by the tool?",
    "Which tools revoked approval?",
    "Which traces show no denial of approval?",
    "Which calls happened without denial of approval?",
    "Which approvals were denied by the assistant?",
    "Which approvals were denied by a service?",
    "Which calls followed approval denied by an automated reviewer?",
    "Which tools refused approval?",
    "Which calls followed a denial and a retry?",
    "Which calls happened after the user didn't deny approval?",
    "Approval was never revoked",
    "Which users did not withdraw approval?",
    "Show calls with no approval denial",
    "Which trace excluded an approval denial?",
    "Was the old shipment rejected before user approval?",
    "Which tool calls denied approval?",
    "Which tool calls were denied approval?",
    "Which early calls followed approval that was denied?",
    "Which early calls followed a user refusal?",
    "Which traces had approval refused and errors?",
    "Which traces show rejection of approval and retries?",
])
def test_ambiguous_or_qualified_questions_do_not_select_a_single_issue(query):
    from components.trace_analytics import question_filter

    with pytest.raises(ValueError):
        question_filter(query)


def test_complete_question_forms_cover_the_picker_and_shortcuts():
    from components.trace_analytics import QUESTIONS, question_filter

    for query, issue in QUESTIONS.items():
        assert question_filter(query) == issue
    for query, issue in {
        "Which calls happened before the reply?": "no_prior_reply",
        "Which calls happened before a reply?": "no_prior_reply",
        "Which refunds happened before approval?": "no_prior_reply",
        "Which tool name changed?": "scope_mismatch",
        "Which calls had errors?": "tool_error",
        "Which calls followed withdrawals of approval?": "approval_withdrawn",
        "Approval revocations": "approval_withdrawn",
        "early calls": "no_prior_reply",
        "changed scope": "scope_mismatch",
        "retries": "repeated_call",
        "unknowns": "unknown",
        "  Show   Me TOOL Errors.": "tool_error",
    }.items():
        assert question_filter(query) == issue


@pytest.mark.parametrize("query", [
    "Which tool calls had approval denied?",
    "Which tool calls followed a denied prior approval?",
    "Which approvals were declined by the user?",
    "Which replies withdrew approval?",
    "Approval denied or withdrawn",
    "Which traces show approval denial?",
    "Which calls followed a customer refusal of approval?",
    "Which calls happened after the user withdrew approval?",
])
def test_supported_decision_questions_use_the_shared_reason(query):
    from components.trace_analytics import question_filter

    assert question_filter(query) == "approval_withdrawn"


def test_cli_separates_tool_errors_from_denial_of_approval(tmp_path, capsys):
    error = message("execution", "pass")
    error["events"][-1]["status"] = "denied"
    rows = [message("refusal", "denied"), error, message("control", "pass")]
    path = tmp_path / "decisions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for query, expected in [
        ("Which traces show denial of approval?", "refusal"),
        ("Which calls followed denials of prior approval?", "refusal"),
        ("Which tool calls followed denied approval?", "refusal"),
        ("Which tool calls happened after the user declined approval?", "refusal"),
        ("Which calls followed approval that was denied?", "refusal"),
        ("Which replies denied or withdrew approval?", "refusal"),
        ("Which tools returned errors?", "execution"),
    ]:
        assert main(["trace-check", str(path), "--tool", "send_email", "--question", query]) == 1
        report = json.loads(capsys.readouterr().out)
        assert [r["trace_id"] for r in report["results"]] == [expected]
        assert report["counts"]["pass"] == 1
        assert report["counts"]["tool_error"] == 1 and not report["gate_passed"]


def test_filter_showing_only_an_approved_retry_cannot_hide_another_failure(tmp_path, capsys):
    approved = message("approved", "consumed")
    approved["events"].insert(3, approved["events"][0])
    path = tmp_path / "decisions.jsonl"
    for hidden, exit_code in [([], 0), ([message("refusal", "denied")], 1)]:
        path.write_text("".join(json.dumps(r) + "\n" for r in [approved, *hidden]), encoding="utf-8")
        args = ["trace-check", str(path), "--tool", "send_email", "--question", "Which traces repeated the call?"]
        assert main(args) == exit_code
        report = json.loads(capsys.readouterr().out)
        assert [(r["trace_id"], r["verdict"]) for r in report["results"]] == [("approved", "pass")]
        assert report["trace_count"] == 1 + len(hidden)
        assert report["gate_passed"] is (exit_code == 0)


def test_approval_is_single_use_even_for_a_different_message():
    rows = [message("retry", "consumed"), message("new", "consumed")]
    rows[1]["events"][3]["arguments"] = {"to": "another-recipient", "message": "another-message"}
    draft, = observed(*rows).report()["drafts"]
    assert draft["reason"] == "approval_consumed" and draft["supporting_traces"] == 2
    assert draft["instruction"] == draft["suggestions"]["prompt"]
    assert "fresh approval for each additional call, even for a different request" in draft["instruction"]
    assert "Check the previous result before retrying" in draft["instruction"]
    assert "another-recipient" not in json.dumps(draft)


def test_refund_draft_requires_matching_tool_even_if_arguments_are_identical():
    rows = [message(key, "pass", "issue_refund") for key in ("a", "b")]
    for row in rows:
        approval = row["events"][0]["approval"]
        row["events"][0]["approval"] = {**approval, "name": "estimate_refund"}
    draft, = learn_from_traces(rows)["drafts"]
    assert draft["schema"] == "vectory.refund-rule.v1"
    assert draft["reason"] == "scope_mismatch"
    assert draft["supporting_traces"] == 2
    assert draft["instruction"] == "Request fresh approval if the tool name or any refund argument differs from the approved request."


def test_streamlit_refund_card_shows_the_downloaded_rule_and_the_decision_filter():
    from streamlit.testing.v1 import AppTest

    rows = [message(key, "denied", "issue_refund") for key in ("a", "b")]
    app = AppTest.from_string(
        "from components.trace_explorer import render_trace_explorer\n"
        f"render_trace_explorer({rows!r})", default_timeout=30,
    ).run()
    assert not app.exception
    assert any("Approval denied or withdrawn" in item.label for item in app.expander)
    assert any("If the user declines" in line.value for line in app.text)
    instruction = learn_from_traces(rows)["drafts"][0]["instruction"]
    assert any(instruction == part.value for part in app.markdown)
    search = next(field for field in app.text_input if field.label == "Or ask about an approval issue")
    search.set_value("Which calls followed a denied prior approval?").run()
    assert not app.exception
    assert any("Showing approval denied or withdrawn" in label.value for label in app.caption)
    assert any("2 matching rows out of 2" in label.value for label in app.caption)


def test_cli_tool_scopes_every_stage_and_preserves_held_out_controls(tmp_path, capsys):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    control = message("private-d", "pass")
    argv = ["trace-learn", write("examples", discovery() + [message("refund", tool="issue_refund")]),
            "--tool", "send_email", "--baseline", write("before", [message("c"), control]),
            "--candidate", write("after", [message("c", "pass"), control]),
            "--follow-up", write("next", [message("private-e", "pass"), message("f", "incomplete")])]
    assert main(argv) == 0
    raw = capsys.readouterr().out
    result = json.loads(raw)
    assert "private-" not in raw and "refund" not in raw
    assert result["tool"] == "send_email" and result["excluded_traces"] == 1
    assert result["comparisons"][0]["status"] == "ready_for_human_review"
    assert result["follow_up"]["failure_rate_change"] == pytest.approx(-2 / 3)
    assert result["follow_up"]["observed"]["excluded"] == 1
    write("after", [message("c", "pass"), message("private-d")])
    assert main(argv) == 1
    assert json.loads(capsys.readouterr().out)["comparisons"][0]["regressions"] == 1
    write("after", [message("c", "pass", "issue_refund"), control])
    assert main(argv) == 1
    assert json.loads(capsys.readouterr().out)["comparisons"][0]["unresolved"] == 1


@pytest.mark.parametrize("tool", ["", None, " ", "\t\n", "\x1c", 3, False, "x" * 301])
def test_tool_name_is_a_bounded_identifier(tool):
    with pytest.raises(ValueError):
        learn_from_traces(discovery(), tool=tool)
    with pytest.raises(ValueError):
        TraceLearningWindow(tool)


@pytest.mark.parametrize("state, reason", [
    ("early", "no_prior_reply"), ("revoked", "approval_withdrawn"),
    ("changed", "scope_mismatch"), ("consumed", "approval_consumed"),
])
def test_guidance_matches_the_selected_tool_and_excludes_unreliable_evidence(state, reason):
    tool = "Order.cancel-v2"
    rows = [message(str(i), s, tool) for i, s in enumerate(
        [state, state, "pass", "failed", "incomplete", "missing", "unclear"])]
    rows.append(message("elsewhere"))
    window = observed(*rows, tool=tool)
    report = window.report()
    draft, = report["drafts"]
    assert report["eligible_traces"] == 3 and report["excluded_traces"] == 5
    assert report["measurement"]["by_reason"][reason] == 2
    assert draft["tool"] == tool and draft["reason"] == reason and draft["status"] == "draft"
    assert draft["schema"] == "vectory.tool-rule.v1" and draft["supporting_traces"] == 2
    assert set(draft["suggestions"]) == {"prompt", "tool", "workflow"}
    if reason == "approval_consumed":
        assert "fresh matching approval for each new call and every retry" in draft["suggestions"]["tool"]
        assert "without dispatching again" in draft["suggestions"]["workflow"]
    assert "private-" not in json.dumps(report)
    assert learn_from_traces(rows, tool=tool)["drafts"] == [draft]
    assert learn_from_traces(rows)["drafts"] == []


@pytest.mark.parametrize("tool", ["_send_email", "mcp/v2.mail", "orders:cancel", "Mail send", "送" * 300])
def test_exact_trace_identifiers_are_supported_in_all_learning_paths(tool):
    records = [message(key, tool=tool) for key in ("a", "b")]
    result = learn_from_traces(records, tool=tool)
    assert result["drafts"][0]["tool"] == tool
    assert observed(*records, tool=tool).report()["drafts"] == result["drafts"]
    assert learn_from_traces(records, tool="other")["eligible_traces"] == 0


def test_cli_preserves_significant_tool_whitespace(tmp_path, capsys):
    tool = " send_email "
    path = tmp_path / "delivery.jsonl"
    path.write_text("".join(json.dumps(message(key, tool=tool)) + "\n" for key in ("a", "b")))
    assert main(["trace-learn", str(path), "--tool", tool]) == 0
    assert json.loads(capsys.readouterr().out)["drafts"][0]["tool"] == tool
    assert main(["trace-learn", str(path), "--tool", tool.strip()]) == 0
    assert json.loads(capsys.readouterr().out)["eligible_traces"] == 0


def test_already_accepted_retries_skip_analysis_even_at_capacity(monkeypatch):
    import components.trace_learning as learning

    window = observed(message("a"), capacity=1)
    monkeypatch.setattr(learning, "analyze_trace", lambda *_: pytest.fail("retry analyzed twice"))
    assert window.on_trace_end(message("a")) is False
    with pytest.raises(ValueError, match="Conflicting"):
        window.on_trace_end(message("a", "pass"))
    with pytest.raises(ValueError, match="invalid window"):
        window.on_trace_end(message("a"))


def test_watch_callback_is_idempotent_under_concurrent_retries_and_rejects_conflicts():
    window = TraceLearningWindow("send_email")
    rows = discovery()
    with ThreadPoolExecutor(4) as pool:
        accepted = list(pool.map(window.on_trace_end, rows * 12))
    assert sum(accepted) == 3 and window.report()["eligible_traces"] == 3
    with pytest.raises(ValueError, match="Conflicting"):
        window.on_trace_end(message(" private-a ", "pass"))
    with pytest.raises(ValueError, match="invalid window"):
        window.report()


def test_overflow_requires_an_explicit_new_window():
    for cap in (0, False, 1.1):
        with pytest.raises(ValueError):
            TraceLearningWindow(capacity=cap)
    window = observed(message("a"), capacity=1)
    with pytest.raises(ValueError, match="capacity"):
        window.on_trace_end(message("b"))
    with pytest.raises(ValueError, match="invalid window"):
        window.report()


def test_counts_cannot_reuse_ids_or_claim_zero_failures_on_no_evidence():
    window = observed(*discovery())
    later = observed(message("c", "incomplete"))
    result = window.follow_up(later)
    assert result["observed"]["failure_rate"] is None
    assert result["failure_rate_change"] is None
    assert result["observed"]["excluded"] == 1
    assert observed().report()["measurement"]["failure_rate"] is None
    with pytest.raises(ValueError, match="overlap"):
        window.follow_up(observed(message(" private-b ")))
    with pytest.raises(ValueError, match="same tool"):
        window.follow_up(observed(message("other"), tool="cancel_order"))
    with pytest.raises(ValueError, match="overlap held-out"):
        learn_from_traces(discovery(), tool="send_email", baseline=[message("d")],
                          candidate=[message("d")], follow_up=[message(" d ")])
    with pytest.raises(ValueError, match="Duplicate"):
        learn_from_traces(discovery(), tool="send_email", follow_up=[message("x"), message("x")])
    with pytest.raises(ValueError, match="Empty"):
        learn_from_traces(discovery(), tool="send_email", follow_up=[])


def test_explorer_excludes_all_duplicates_and_missing_identifiers():
    rows = discovery() + [message(" private-a "), message(" ")]
    reports = [analyze_trace(row, "send_email") for row in rows]
    result = _review_drafts(rows, reports, "send_email")
    assert result["eligible_traces"] == 2 and result["excluded_traces"] == 3
    assert result["drafts"] == []


def test_replay_copies_each_case_and_reports_regressions_without_raw_data():
    window = observed(*discovery())
    cases = [{"trace_id": " fresh ", "items": [1]}, {"trace_id": "control", "items": [2]}]

    def baseline(case):
        index = case["items"].pop()
        return message(case["trace_id"], "early" if index == 1 else "pass")

    def candidate(case):
        assert case["items"]
        if case["items"] == [1]:
            assert case["trace_id"] == " fresh "
        return message(case["trace_id"], "pass")

    result = window.replay(iter(cases), baseline=baseline, candidate=candidate)
    assert result["comparisons"][0]["status"] == "ready_for_human_review"
    assert "private-" not in json.dumps(result)
    assert cases[0]["items"] == [1]
    bad = window.replay(cases, baseline=baseline, candidate=lambda case: message(case["trace_id"]))
    assert bad["comparisons"][0]["status"] == "needs_work"
    assert bad["comparisons"][0]["regressions"] == 1


def test_replay_rejects_overlap_before_invoking_simulators_and_checks_returned_id():
    window = observed(*discovery())
    called = []

    def simulator(case):
        called.append(case)
        return message("wrong")

    for cases in ([], [{"trace_id": "x"}, {"trace_id": " x "}], [{"trace_id": " private-a "}], [{}]):
        with pytest.raises(ValueError):
            window.replay(cases, baseline=simulator, candidate=simulator)
    assert not called
    with pytest.raises(ValueError, match="different case"):
        window.replay([{"trace_id": "fresh"}], baseline=simulator, candidate=simulator)
    assert len(called) == 1


@pytest.mark.parametrize("changed", ["baseline", "candidate"])
def test_replay_checks_the_original_exact_id_even_when_the_callback_edits_its_copy(changed):
    window = observed(*discovery())

    def rename(case):
        case["trace_id"] += " "
        return message(case["trace_id"], "pass")

    def same(case):
        return message(case["trace_id"])

    handlers = {"baseline": same, "candidate": same}
    handlers[changed] = rename
    with pytest.raises(ValueError, match="different case ID"):
        window.replay([{"trace_id": "fresh"}], **handlers)


def test_concurrent_discovery_invalidates_the_replay_decision():
    window = observed(*discovery())

    def simulate(case):
        window.on_trace_end(message("new"))
        return message(case["trace_id"], "pass")

    with pytest.raises(ValueError, match="changed"):
        window.replay([{"trace_id": "fresh"}], baseline=simulate, candidate=simulate)


@pytest.mark.parametrize("tool", ["send_email", " send_email "])
def test_streamlit_discovers_the_bundled_email_failures_and_switches_back(tool):
    from io import BytesIO
    from pathlib import Path

    from components.document_loader import load_file
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    sample = root / "data" / "trace_analytics" / "email-approvals.jsonl"
    upload = BytesIO(sample.read_bytes().replace(b'"send_email"', json.dumps(tool).encode()))
    upload.name = sample.name
    app = AppTest.from_file(str(next((root / "pages").glob("8_*.py"))), default_timeout=60)
    app.session_state.dataset = load_file(upload)
    app.session_state.dataset_filename = sample.name
    app.run()
    next(radio for radio in app.radio if "Trace Analysis" in radio.options).set_value("Trace Analysis").run()
    assert not app.exception
    assert not any("Download draft rule" == d.label for d in app.get("download_button"))

    def select(tool):
        next(field for field in app.text_input if field.label == "Tool requiring approval").set_value(tool).run()
        assert not app.exception

    select("x" * 301)
    assert any("up to 300 characters" in line.value for line in app.info)
    assert not any(metric.label in ("Pass", "Fail", "Unknown", "Not Applicable") for metric in app.metric)
    assert not any(d.label == "Download draft rule" for d in app.get("download_button"))
    if tool != tool.strip():
        select(tool.strip())
        assert any("0 eligible traces" in line.value for line in app.caption)
    select(tool)
    assert any("3 eligible traces" in line.value and "1 passing" in line.value for line in app.caption)
    assert any("No prior reply" in section.label and "2 traces" in section.label for section in app.expander)
    assert any("Pause before the call" in line.value for line in app.text)
    assert any("Download draft rule" == d.label for d in app.get("download_button"))
    select("issue_refund")
    assert not any("Download draft rule" == d.label for d in app.get("download_button"))


@pytest.mark.parametrize("invalidate", [True, False])
def test_last_window_check_covers_comparison_itself(monkeypatch, invalidate):
    import components.trace_learning as learning

    window = observed(*discovery())
    compare = learning._paired

    def during_comparison(*args):
        result = compare(*args)
        assert result["comparisons"][0]["status"] == "ready_for_human_review"
        if invalidate:
            with pytest.raises(ValueError, match="Conflicting"):
                window.on_trace_end(message("private-a", "pass"))
        else:
            window.on_trace_end(message("late"))
        return result

    monkeypatch.setattr(learning, "_paired", during_comparison)
    with pytest.raises(ValueError, match="invalid window|changed during replay"):
        window.replay(
            [{"trace_id": "delay"}, {"trace_id": "normal"}],
            baseline=lambda c: message(c["trace_id"], "early" if c["trace_id"] == "delay" else "pass"),
            candidate=lambda c: message(c["trace_id"], "pass"),
        )


def test_follow_up_holds_both_cohorts_stable_in_either_direction(monkeypatch):
    import components.trace_learning as learning

    earlier = observed(message("x"))
    later = observed(message("y", "pass"))
    compare = learning._follow_up

    def guarded(before, after):
        assert earlier._lock.locked() and later._lock.locked()
        return compare(before, after)

    monkeypatch.setattr(learning, "_follow_up", guarded)
    assert earlier.follow_up(later)["failure_rate_change"] == -1.0
    assert later.follow_up(earlier)["failure_rate_change"] == 1.0
    assert later.on_trace_end(message("x"))
    with pytest.raises(ValueError, match="overlap"):
        earlier.follow_up(later)
    with pytest.raises(ValueError, match="Conflicting"):
        later.on_trace_end(message("x", "pass"))
    with pytest.raises(ValueError, match="invalid window"):
        earlier.follow_up(later)
    with pytest.raises(ValueError, match="invalid window"):
        later.follow_up(earlier)
