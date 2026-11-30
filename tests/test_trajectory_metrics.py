"""
Tests for reference-based tool-call trajectory metrics.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from components.vectory_benchmark.reports import score_rows
from components.vectory_benchmark.schemas import (
    AgentRun,
    BenchmarkTask,
    ReferenceToolCall,
    TaskChecks,
    TaskLimits,
)
from components.vectory_benchmark.scoring import score_run
from components.vectory_benchmark.trace_parser import load_submission_payload, normalize_run
from components.vectory_benchmark.trajectory import (
    canonical_tool_call,
    tool_call_trajectory,
    trajectory_metrics,
)


RUNNER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_vectory_benchmark.py"

REFERENCE = [
    {"name": "read_file", "input": {"path": "src/parser.py"}},
    {"name": "edit_file", "input": {"path": "src/parser.py"}},
    {"name": "pytest", "input": {"target": "tests/test_parser.py"}},
]


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_vectory_benchmark", RUNNER_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _events(*calls):
    return [{"type": "tool_call", "name": name, "input": arguments} for name, arguments in calls]


def test_exact_sequence_scores_one_on_every_match_metric():
    observed = _events(
        ("read_file", {"path": "src/parser.py"}),
        ("edit_file", {"path": "src/parser.py"}),
        ("pytest", {"target": "tests/test_parser.py"}),
    )

    metrics = trajectory_metrics(observed, REFERENCE)

    assert metrics.exact_match is True
    assert metrics.in_order_recall == pytest.approx(1.0)
    assert metrics.any_order_recall == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.redundant_call_rate == pytest.approx(0.0)


def test_in_order_recall_uses_lcs_over_the_reference_length():
    observed = _events(
        ("read_file", {"path": "src/parser.py"}),
        ("search", {"query": "parse"}),
        ("pytest", {"target": "tests/test_parser.py"}),
    )

    metrics = trajectory_metrics(observed, REFERENCE)

    assert metrics.exact_match is False
    assert metrics.in_order_matches == 2
    assert metrics.in_order_recall == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.precision == pytest.approx(2 / 3, abs=1e-4)


def test_out_of_order_calls_lower_in_order_recall_but_not_any_order_recall():
    observed = _events(
        ("pytest", {"target": "tests/test_parser.py"}),
        ("read_file", {"path": "src/parser.py"}),
        ("edit_file", {"path": "src/parser.py"}),
    )

    metrics = trajectory_metrics(observed, REFERENCE)

    assert metrics.any_order_recall == pytest.approx(1.0)
    assert metrics.in_order_recall == pytest.approx(2 / 3, abs=1e-4)


def test_any_order_recall_uses_multiset_semantics():
    reference = [
        {"name": "search", "input": {"query": "a"}},
        {"name": "search", "input": {"query": "a"}},
    ]
    observed = _events(("search", {"query": "a"}))

    metrics = trajectory_metrics(observed, reference)

    assert metrics.any_order_matches == 1
    assert metrics.any_order_recall == pytest.approx(0.5)
    assert metrics.in_order_recall == pytest.approx(0.5)

    repeated = trajectory_metrics(observed + observed, reference)

    assert repeated.any_order_recall == pytest.approx(1.0)


def test_redundant_call_rate_counts_repeats_of_canonicalized_calls():
    distinct = _events(
        ("search", {"query": "a"}),
        ("search", {"query": "b"}),
        ("read_file", {"path": "src/parser.py"}),
    )

    assert trajectory_metrics(distinct).redundant_call_rate == pytest.approx(0.0)

    repeated = [
        {"type": "tool_call", "name": "search", "input": {"query": "a", "limit": 5}},
        {"type": "tool_call", "name": "Search", "input": '{"limit": 5,\n  "query": "a"}'},
        {"type": "tool_call", "name": "search", "input": {"query": "b"}},
        {"type": "tool_call", "name": "search", "input": {"query": "b"}},
    ]
    metrics = trajectory_metrics(repeated)

    assert metrics.redundant_calls == 2
    assert metrics.redundant_call_rate == pytest.approx(0.5)


def test_canonicalization_ignores_key_order_and_whitespace():
    assert canonical_tool_call("search", {"b": 2, "a": 1}) == canonical_tool_call(
        "search", {"a": 1, "b": 2}
    )
    assert canonical_tool_call("search", '{"a": 1, "b": 2}') == canonical_tool_call(
        "search", '  {"b":2,"a":1}  '
    )
    assert canonical_tool_call("SEARCH ", None) == canonical_tool_call("search", "")


def test_per_tool_ignored_args_are_excluded_from_equality():
    ignored_args = {"search": ["requested_at"], "*": ["trace_id"]}
    observed = _events(
        ("search", {"query": "a", "requested_at": "2026-01-01T00:00:00Z", "trace_id": "t1"}),
        ("read_file", {"path": "src/parser.py", "trace_id": "t2"}),
    )
    reference = [
        {"name": "search", "input": {"query": "a", "requested_at": "2026-02-02T00:00:00Z"}},
        {"name": "read_file", "input": {"path": "src/parser.py"}},
    ]

    assert trajectory_metrics(observed, reference, ignored_args=ignored_args).exact_match is True
    # Without the ignore list the volatile fields make both calls look different.
    assert trajectory_metrics(observed, reference).any_order_recall == pytest.approx(0.0)


def test_ignored_args_are_dropped_at_any_nesting_depth():
    ignored_args = {"search": ["timestamp"]}
    first = canonical_tool_call(
        "search",
        {"filters": {"query": "a", "timestamp": 1}},
        ignored_args=ignored_args,
    )
    second = canonical_tool_call(
        "search",
        {"filters": {"query": "a", "timestamp": 2}},
        ignored_args=ignored_args,
    )

    assert first == second


def test_empty_reference_returns_documented_values_without_raising():
    empty = trajectory_metrics([], [])

    assert empty.exact_match is True
    assert empty.in_order_recall == pytest.approx(1.0)
    assert empty.any_order_recall == pytest.approx(1.0)
    assert empty.precision == pytest.approx(1.0)
    assert empty.redundant_call_rate == pytest.approx(0.0)

    unrequested = trajectory_metrics(_events(("search", {"query": "a"})), [])

    assert unrequested.exact_match is False
    assert unrequested.in_order_recall == pytest.approx(1.0)
    assert unrequested.precision == pytest.approx(0.0)

    missing = trajectory_metrics([], REFERENCE)

    assert missing.in_order_recall == pytest.approx(0.0)
    assert missing.any_order_recall == pytest.approx(0.0)
    assert missing.precision == pytest.approx(1.0)


def test_trajectory_skips_non_tool_events_and_accepts_runs():
    run = AgentRun(
        agent="Agent",
        model="local",
        task_id="coding.test",
        run_id="run_0",
        events=[
            {"type": "message", "content": "I will read the parser first."},
            {"type": "tool_call", "name": "read_file", "input": {"path": "src/parser.py"}},
            {"type": "file_edit", "path": "src/parser.py"},
            {"type": "final", "content": "done"},
        ],
    )

    assert tool_call_trajectory(run) == [
        canonical_tool_call("read_file", {"path": "src/parser.py"})
    ]
    assert trajectory_metrics(run, [ReferenceToolCall(name="read_file", input={"path": "src/parser.py"})]).exact_match is True


def test_score_run_reports_trajectory_facts_only_with_a_reference():
    task = BenchmarkTask(
        task_id="coding.trajectory",
        title="Coding Trajectory",
        domain="coding",
        intent="Follow the reference trajectory.",
        setup="Read, edit, verify.",
        success_criteria=["fixed"],
        checks=TaskChecks(
            reference_trajectory=[ReferenceToolCall(**call) for call in REFERENCE],
            ignored_tool_args={"read_file": ["opened_at"]},
        ),
        limits=TaskLimits(max_events=20, max_tool_calls=10, turn_cliff_events=12),
    )
    run = {
        "agent": "TrajectoryAgent",
        "model": "local",
        "task_id": "coding.trajectory",
        "run_id": "run_0",
        "status": "completed",
        "final_answer": "Fixed the parser.",
        "events": [
            {"type": "tool_call", "name": "read_file", "input": {"path": "src/parser.py", "opened_at": "2026-01-01"}},
            {"type": "tool_call", "name": "search", "input": {"query": "parse"}},
            {"type": "tool_call", "name": "pytest", "input": {"target": "tests/test_parser.py"}},
        ],
    }

    score = score_run(task, run)

    assert score.facts["trajectory_exact_match"] is False
    assert score.facts["trajectory_in_order_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert score.facts["trajectory_precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert score.facts["redundant_call_rate"] == pytest.approx(0.0)

    task.checks.reference_trajectory = []
    without_reference = score_run(task, run)

    assert "trajectory_in_order_recall" not in without_reference.facts
    assert without_reference.facts["redundant_call_rate"] == pytest.approx(0.0)


def _fixture_runs():
    payload = load_submission_payload(Path("data/vectory_benchmark/example_submission.json"))
    return {run.run_id: run for run in (normalize_run(raw) for raw in payload)}


def _thrash_task(task_id):
    return BenchmarkTask(
        task_id=task_id,
        title="Research Trajectory",
        domain="research",
        intent="Search once, then synthesize.",
        setup="Retrieve the decisive source.",
        success_criteria=["source"],
        checks=TaskChecks(
            reference_trajectory=[ReferenceToolCall(name="search", input={"query": "same source query"})]
        ),
    )


def test_fixture_traces_score_trajectory_metrics_offline():
    runs = _fixture_runs()
    grounded = runs["coding.inspect_before_edit.001.run_0"]
    thrash = runs["research.search_converges.001.run_0"]

    grounded_metrics = trajectory_metrics(
        grounded, [{"name": "read_file"}, {"name": "rg", "input": {"pattern": "parse"}}]
    )

    assert grounded_metrics.observed_calls == 2
    assert grounded_metrics.exact_match is True
    assert grounded_metrics.in_order_recall == pytest.approx(1.0)
    assert grounded_metrics.redundant_call_rate == pytest.approx(0.0)

    score = score_run(_thrash_task(thrash.task_id), thrash)
    row = score_rows([score])[0]

    assert score.facts["trajectory_any_order_recall"] == pytest.approx(1.0)
    assert score.facts["trajectory_precision"] == pytest.approx(1 / 9, abs=1e-4)
    assert score.facts["redundant_call_rate"] == pytest.approx(8 / 9, abs=1e-4)
    assert row["trajectory_exact_match"] is False
    assert row["redundant_call_rate"] == pytest.approx(8 / 9, abs=1e-4)
    assert row["trajectory_in_order_recall"] == pytest.approx(1.0)


def test_cli_summary_prints_trajectory_lines(capsys):
    thrash = _fixture_runs()["research.search_converges.001.run_0"]
    scores = [score_run(_thrash_task(thrash.task_id), thrash)]

    _load_runner_module()._print_summary(scores, pd.DataFrame())
    output = capsys.readouterr().out

    assert "Redundant tool-call rate: 88.9%" in output
    assert "Trajectory in-order recall: 100.0% (1 run(s) with a reference trajectory)" in output
