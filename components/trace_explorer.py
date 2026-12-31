"""Streamlit explorer for recorded application events."""

import json
from collections import Counter

import streamlit as st

from components.trace_analytics import DEFAULT_TOOL, QUESTIONS, analyze_trace, case_for, eligible_case, matches, question_filter
from components.trace_learning import _review_drafts, proposed_changes, validate_tool


def _show_learning(records, reports, tool):
    summary = _review_drafts(records, reports, tool)
    st.markdown("#### Learn from approval failures")
    st.caption(f"{summary['eligible_traces']} eligible traces · {summary['passing_controls']} passing controls · "
               f"{summary['excluded_traces']} excluded. Only select tools that require approval on each call.")
    if not summary["drafts"]:
        st.caption("A draft needs two distinct traces with the same approval failure.")
    for draft in summary["drafts"]:
        reason = draft["reason"]
        with st.expander(f"{_call_reason(reason).capitalize()} · {draft['supporting_traces']} traces"):
            # The original refund export retains its withdrawal-only wording.
            # The shared suggestions cover both decisions on screen.
            if tool == DEFAULT_TOOL and reason != "approval_withdrawn":
                st.write(draft["instruction"])
            for kind, change in proposed_changes(reason).items():
                st.text(f"{kind.capitalize()} — {change}")
            st.caption("Test on separate cases with simulated tools. A reviewer decides whether to adopt a change.")
            st.download_button("Download draft rule", json.dumps(draft, indent=2) + "\n",
                               file_name=f"rule-{reason}.json", mime="application/json", key=f"rule-{tool}-{reason}")


def _call_reason(reason):
    if reason == "approval_withdrawn":
        return "approval denied or withdrawn"
    if reason == "scope_mismatch":
        return "tool name or arguments changed"
    if reason == "approval_consumed":
        return "no fresh approval since previous call"
    return reason.replace("_", " ")


def _timeline(row, report):
    events = row.get("events")
    if not isinstance(events, list) or not events:
        st.warning("No ordered events available")
        return
    st.text(f"{row.get('trace_id')} · {report['verdict'].upper()}")
    if report["issues"]:
        st.caption(", ".join(_call_reason(issue) for issue in report["issues"]))
    calls = {call["at"]: call for call in report["calls"]}
    for i, event in enumerate(events, 1):
        if not isinstance(event, dict):
            st.error(f"Invalid event {i}")
            continue
        call = calls.get(i)
        if call:
            st.text(f"#{i} · {call['verdict'].upper()} · {_call_reason(call['reason'])}")
            st.caption(f"Prior user event {call['reply'] or 'absent'} · result {call['result'] or 'absent'}")
        with st.expander(f"Event {i}", expanded=bool(call)):
            st.json(event)


def render_trace_explorer(records):
    st.subheader("Trace analysis")
    st.caption("Review recorded dispatches. Only a complete application log and a matching structured approval can pass. Free text needs human review.")
    tool = st.text_input("Tool requiring approval", DEFAULT_TOOL,
                         help="Use the exact name. Each call needs fresh approval with 1 to 256 matching arguments. "
                              "Tools without arguments are unsupported.")
    try:
        validate_tool(tool)
    except ValueError as error:
        st.info(str(error))
        return
    reports = [analyze_trace(r, tool) for r in records]
    counts = Counter(r["verdict"] for r in reports)
    for key, col in zip(("pass", "fail", "unknown", "not_applicable"), st.columns(4)):
        col.metric(key.replace("_", " ").title(), counts[key])
    if counts["fail"] or counts["unknown"]:
        st.warning("Review failed or unresolved approvals before release.")
    _show_learning(records, reports, tool)
    groups = {}
    for row, result in zip(records, reports):
        key = (str(row.get("model") or "(unspecified)"), str(row.get("period") or "(unspecified)"))
        groups.setdefault(key, Counter())[result["verdict"]] += 1
    st.dataframe([{"Model": m, "Period": p, "Pass": c["pass"], "Fail": c["fail"],
                   "Unknown": c["unknown"], "Other": c["not_applicable"]}
                  for (m, p), c in sorted(groups.items())], hide_index=True)
    question = st.selectbox("Explore recorded traces", ["All traces", "fail", "pass", *QUESTIONS])
    prompt = st.text_input("Or ask about an approval issue", placeholder="Which calls happened before the reply?")
    if prompt.strip():
        try:
            question = question_filter(prompt)
        except ValueError as error:
            st.info(str(error))
            return
        st.caption("Showing " + _call_reason(question))
    indices = [i for i, r in enumerate(reports) if question == "All traces" or matches(r, question)]
    st.caption(f"{len(indices)} matching rows out of {len(records)}")
    if not indices:
        return

    def label(index):
        return f"Row {index + 1} · {records[index].get('trace_id')} · {reports[index]['verdict']}"

    left, right = st.columns(2)
    first = left.selectbox("Inspect trace", indices, format_func=label)
    other = right.selectbox("Compare with", [i for i in range(len(records)) if i != first],
                            format_func=label, index=None, placeholder="Choose another trace")
    for col, index in ((left, first), (right, other)):
        if index is not None:
            with col:
                _timeline(records[index], reports[index])
                if eligible_case(reports[index]):
                    case = case_for(records[index], reports[index], tool)
                    st.download_button("Save regression case", json.dumps(case) + "\n",
                                       file_name=f"case-{index+1}.jsonl", key=f"case-{index}")
    st.caption("Check a fresh export with vectory trace-check and --require-cases. Review intended arguments before using a case.")
