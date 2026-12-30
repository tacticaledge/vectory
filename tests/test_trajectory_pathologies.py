"""
Tests for loop, oscillation, stall, and thrash detection over tool-call trajectories.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from components.vectory_benchmark import trajectory, trajectory_pathology
from components.vectory_benchmark.reports import score_rows
from components.vectory_benchmark.schemas import BenchmarkTask, TaskChecks, TaskLimits, TraceEvent
from components.vectory_benchmark.scoring import score_run
from components.vectory_benchmark.trace_parser import (
    load_submission_payload,
    normalize_event,
    normalize_run,
)
from components.vectory_benchmark.trajectory_pathology import (
    MAX_CYCLE_PERIOD,
    PathologyThresholds,
    count_oscillations,
    detect_trajectory_pathologies,
    dominant_cycle,
    observation_similarity,
    observation_trail,
)


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "data/vectory_benchmark/example_submission.json"
RUNNER_SCRIPT = ROOT / "scripts/run_vectory_benchmark.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_vectory_benchmark", RUNNER_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _calls(*names, argument="a"):
    return [{"type": "tool_call", "name": name, "input": {"query": argument}} for name in names]


def _observations(*texts):
    return [{"type": "tool_result", "output": text} for text in texts]


def test_repeated_block_reports_its_period_and_repetitions():
    assert dominant_cycle(["a", "b", "a", "b", "a", "b"]) == (2, 3, 0)
    assert dominant_cycle(["a", "a", "a"]) == (1, 3, 0)
    # The cycle is reported where it starts, after an unrelated opening call.
    assert dominant_cycle(["setup", "a", "b", "a", "b"]) == (2, 2, 1)
    # Equal repeat counts go to the shortest block, so period 1 wins over period 2 here.
    assert dominant_cycle(["a", "a", "b", "b"]) == (1, 2, 0)


def test_sequence_without_a_back_to_back_repeat_reports_no_cycle():
    assert dominant_cycle(["a", "b", "c", "a", "c", "b"]) == (None, 0, None)
    assert dominant_cycle(["a"]) == (None, 0, None)
    assert dominant_cycle([]) == (None, 0, None)


def test_a_block_longer_than_the_scanned_period_reports_no_cycle():
    block = [f"tool_{step}" for step in range(MAX_CYCLE_PERIOD + 1)]

    assert dominant_cycle(block * 2) == (None, 0, None)
    # One call shorter and the same repeated block is in scope again.
    assert dominant_cycle(block[:-1] * 2) == (MAX_CYCLE_PERIOD, 2, 0)


def test_cycle_counts_come_from_the_tool_name_sequence_of_a_trace():
    report = detect_trajectory_pathologies(_calls("search", "read", "search", "read", "search", "read"))

    assert report.cycle_period == 2
    assert report.cycle_repetitions == 3
    assert report.cycle_start == 0


def test_the_block_that_spun_most_wins_over_a_shorter_one_that_repeated_less():
    # The shortest block, "plan" twice, repeats fewer times than the search/read block.
    names = ["plan", "plan", "search", "read", "search", "read", "search", "read"]

    assert dominant_cycle(names) == (2, 3, 2)


def test_a_short_repeat_does_not_hide_a_longer_loop_from_the_verdict():
    trace = _calls("plan", "plan", "search", "read", "search", "read", "search", "read")
    report = detect_trajectory_pathologies(trace)

    # The reported cycle is the one behind the verdict, so the count explains the flag.
    assert (report.cycle_period, report.cycle_repetitions, report.cycle_start) == (2, 3, 2)
    assert report.cycle_repetitions > PathologyThresholds().max_cycle_repetitions
    assert report.looping is True
    assert "tool_loop" in report.codes


def test_oscillation_counts_ab_ab_windows_over_call_signatures():
    search_then_read = _calls("search", "read", "search", "read")

    assert count_oscillations([("search", "{}"), ("read", "{}"), ("search", "{}")]) == 0
    assert detect_trajectory_pathologies(search_then_read).oscillations == 1
    # Overlapping windows count separately, so a longer ping-pong scores higher.
    assert detect_trajectory_pathologies(search_then_read + _calls("search", "read")).oscillations == 3
    # Identical repeats are a loop, not an oscillation between two different calls.
    assert detect_trajectory_pathologies(_calls("search", "search", "search", "search")).oscillations == 0


def test_identical_arguments_in_different_key_order_count_as_one_thrash_pair():
    report = detect_trajectory_pathologies(
        [
            {"type": "tool_call", "name": "search", "input": {"query": "a", "limit": 5}},
            {"type": "tool_call", "name": "Search", "input": '{"limit": 5,\n  "query": "a"}'},
        ]
    )

    assert report.total_calls == 2
    assert report.thrash_pairs == 1
    assert report.thrash_rate == pytest.approx(0.5)

    distinct = detect_trajectory_pathologies(
        [
            {"type": "tool_call", "name": "search", "input": {"query": "a"}},
            {"type": "tool_call", "name": "search", "input": {"query": "b"}},
        ]
    )

    assert distinct.thrash_pairs == 0
    assert distinct.thrash_rate == pytest.approx(0.0)


def test_ignored_args_keep_volatile_fields_out_of_the_thrash_count():
    calls = [
        {"type": "tool_call", "name": "search", "input": {"query": "a", "requested_at": "1"}},
        {"type": "tool_call", "name": "search", "input": {"query": "a", "requested_at": "2"}},
    ]

    assert detect_trajectory_pathologies(calls).thrash_pairs == 0
    assert detect_trajectory_pathologies(
        calls, ignored_args={"search": ["requested_at"]}
    ).thrash_pairs == 1


def test_stall_score_is_one_for_identical_and_zero_for_distinct_observations():
    identical = detect_trajectory_pathologies(
        _observations("no rows matched", "no rows matched", "no rows matched")
    )

    assert identical.observations == 3
    assert identical.stalled_steps == 2
    assert identical.stall_score == pytest.approx(1.0)

    distinct = detect_trajectory_pathologies(
        _observations("no rows matched", "12 rows in orders", "parser.py line 40: return None")
    )

    assert distinct.stalled_steps == 0
    assert distinct.stall_score == pytest.approx(0.0)


def test_single_observation_and_empty_trace_report_defined_values():
    single = detect_trajectory_pathologies(_observations("only one"))

    assert single.observations == 1
    assert single.stall_score == pytest.approx(0.0)

    empty = detect_trajectory_pathologies([])

    assert empty.total_calls == 0
    assert empty.cycle_period is None
    assert empty.thrash_rate == pytest.approx(0.0)
    assert empty.codes == []


def test_a_result_event_without_any_payload_is_not_an_observation():
    # Two result events that carry no payload at all are missing observations, not two
    # identical empty ones, so they must not look like a stall.
    missing = [
        {"type": "tool_result", "name": "search"},
        {"type": "tool_result", "name": "read"},
    ]

    assert observation_trail(missing) == []

    report = detect_trajectory_pathologies(missing)

    assert report.observations == 0
    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False

    # The same holds on the scored path, where the events are validated into a run first.
    run = normalize_run({"task_id": "t", "run_id": "t.run_0", "events": missing})

    assert detect_trajectory_pathologies(run).observations == 0


def test_a_result_whose_text_payload_is_null_is_not_an_observation():
    # A null text field is a result nobody recorded, not an empty one, so two of them
    # must not read as two identical empty observations.
    nulls = [
        {"type": "tool_result", "name": "search", "content": None},
        {"type": "tool_result", "name": "read", "text": None},
    ]

    assert observation_trail(nulls) == []

    report = detect_trajectory_pathologies(nulls)

    assert report.observations == 0
    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False


def test_an_ordinary_serialization_round_trip_keeps_a_missing_result_missing():
    # A plain `model_dump()` writes the empty default for a text field nobody set, so a
    # missing result must not turn into an explicitly empty one just by being serialized.
    missing = normalize_event({"type": "tool_result", "name": "search"})
    restored = TraceEvent(**missing.model_dump())

    assert observation_trail([restored, restored]) == []
    assert detect_trajectory_pathologies([restored, restored]).stall_score == pytest.approx(0.0)
    assert detect_trajectory_pathologies([restored, restored]).stalled is False


def test_a_tool_output_with_mixed_key_types_is_still_serialized():
    # Keys that cannot be sorted against each other must not abort the trail.
    trail = observation_trail([{"type": "tool_result", "output": {1: "one", "two": 2}}])

    assert len(trail) == 1
    assert "one" in trail[0]


def test_an_explicitly_empty_result_still_counts_as_an_observation():
    empty_results = _observations("", "", "")

    assert observation_trail(empty_results) == ["", "", ""]

    report = detect_trajectory_pathologies(empty_results)

    assert report.observations == 3
    assert report.stalled_steps == 2
    assert report.stall_score == pytest.approx(1.0)
    assert report.stalled is True

    # A call event carrying no output at all is the request, not an observation, so it
    # never makes two observations around it look adjacent.
    mixed = _observations("rows") + _calls("search") + _observations("rows")

    assert observation_trail(mixed) == ["rows", "rows"]


def test_a_result_counts_the_same_whether_it_arrived_as_output_or_content():
    # Exporters that report results as text must not score differently from the ones that
    # report them as structured output.
    as_content = [{"type": "tool_result", "name": "search", "content": "no rows"} for _ in range(3)]
    report = detect_trajectory_pathologies(as_content)

    assert observation_trail(as_content) == ["no rows"] * 3
    assert report.observations == 3
    assert report.stall_score == pytest.approx(1.0)
    assert report.stalled is True
    assert report.stall_score == detect_trajectory_pathologies(
        _observations("no rows", "no rows", "no rows")
    ).stall_score

    # An empty text field is the same as an absent one, since nothing tells the two apart
    # once an event has been serialized, so neither reads as a recorded result.
    assert observation_trail([{"type": "tool_result", "name": "search", "content": ""}]) == []
    assert observation_trail([{"type": "error", "content": ""}]) == []
    assert observation_trail([{"type": "tool_result", "name": "search"}]) == []
    # A result that came back explicitly empty as output is still an observation.
    assert observation_trail([{"type": "tool_result", "output": ""}]) == [""]


def test_verdicts_compare_the_exact_rate_rather_than_the_rounded_one():
    # 1/3 exceeds a 0.3333 threshold, but rounding it to four decimals does not.
    one_in_three = _observations("same", "same", "fresh", "fresher")
    stalled = detect_trajectory_pathologies(
        one_in_three, thresholds=PathologyThresholds(max_stall_score=0.3333)
    )

    assert stalled.stall_score == pytest.approx(0.3333)
    assert stalled.stalled is True

    thrash = detect_trajectory_pathologies(
        _calls("search", "search") + _calls("read"),
        thresholds=PathologyThresholds(max_thrash_rate=0.3333),
    )

    assert (thrash.total_calls, thrash.thrash_pairs) == (3, 1)
    assert thrash.thrash_rate == pytest.approx(0.3333)
    assert thrash.thrashing is True


def test_a_one_shot_event_iterable_feeds_both_the_call_and_observation_counts():
    trace = _calls("search", "read", "search", "read") + _observations("same", "same")
    report = detect_trajectory_pathologies(event for event in trace)

    assert report.total_calls == 4
    assert report.observations == 2
    assert report.stall_score == pytest.approx(1.0)


def test_stall_score_uses_normalized_levenshtein_similarity():
    assert observation_similarity("abcde", "abcde") == pytest.approx(1.0)
    assert observation_similarity("abcde", "abcdX") == pytest.approx(0.8)

    near_duplicates = _observations("abcde", "abcdX")

    assert detect_trajectory_pathologies(
        near_duplicates, thresholds=PathologyThresholds(stall_similarity=0.8)
    ).stall_score == pytest.approx(0.0)
    assert detect_trajectory_pathologies(
        near_duplicates, thresholds=PathologyThresholds(stall_similarity=0.79)
    ).stall_score == pytest.approx(1.0)


def test_results_sharing_a_long_header_but_differing_later_are_not_a_stall():
    # The shared banner is stripped before the comparison, so a repeated header cannot
    # hide what the tool actually returned after it.
    header = "traceback (most recent call last):\n" * 40
    first, second = header + "a" * 400, header + "b" * 400

    assert len(header) > 400
    assert observation_similarity(first, second) == pytest.approx(1 - 400 / len(first))

    report = detect_trajectory_pathologies(_observations(first, second))

    assert report.observations == 2
    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False
    # Two byte-identical long payloads are still a stalled step.
    assert observation_similarity(first, first) == pytest.approx(1.0)


def test_results_sharing_both_ends_but_differing_in_the_middle_are_not_a_stall():
    # A change confined to the middle of a long payload is still a change, so a shared
    # header and footer must not read as two identical results.
    head, tail = "H" * 300, "T" * 300
    first, second = head + "a" * 400 + tail, head + "b" * 400 + tail

    assert observation_similarity(first, second) == pytest.approx(1 - 400 / len(first))

    report = detect_trajectory_pathologies(_observations(first, second))

    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False


def test_a_payload_that_grew_well_past_the_other_is_not_a_stall():
    # Only the outer characters differ, but the second payload is three times as long.
    # Growth that large is progress, however little the ends changed.
    first = "A" + "m" * 10_000 + "Z"
    second = "B" + "m" * 30_000 + "Y"

    assert observation_similarity(first, second) is None

    report = detect_trajectory_pathologies(_observations(first, second))

    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False


def test_long_results_with_different_middles_are_not_a_stall():
    # The ends differ in one character each while the middles differ throughout. Reading
    # only the ends would project two edits across the payload and call this a stall, so
    # the distance is measured over the whole differing region instead.
    edge = "x" * 250
    first = "A" + edge + "m" * 9_500 + edge + "Z"
    second = "B" + edge + "n" * 9_500 + edge + "Y"

    assert len(first) == len(second) == 10_002
    assert observation_similarity(first, second) is None

    report = detect_trajectory_pathologies(_observations(first, second))

    assert report.stall_score == pytest.approx(0.0)
    assert report.stalled is False


def test_results_differing_only_at_both_ends_of_a_shared_middle_are_a_stall():
    # Changes at both ends leave no shared prefix or suffix to strip, so the whole
    # payload is the differing region. Measured whole, that is 500 edits over 10,500
    # characters, which carried no new information.
    middle = "m" * 10_000
    first = "A" * 250 + middle + "B" * 250
    second = "C" * 250 + middle + "D" * 250

    assert observation_similarity(first, second) == pytest.approx(1 - 500 / 10_500)
    assert observation_similarity(first, second) > 0.95

    report = detect_trajectory_pathologies(_observations(first, second))

    assert report.stall_score == pytest.approx(1.0)
    assert report.stalled is True


def test_a_single_edit_in_a_long_payload_still_reads_as_no_progress():
    # The other side of the same comparison: a payload that changed in one character
    # carried no new information and must stay a stalled step.
    body = "row\n" * 500
    nearly_identical = _observations(body + "a", body + "b")

    assert observation_similarity(body + "a", body + "b") > 0.95

    report = detect_trajectory_pathologies(nearly_identical)

    assert report.stall_score == pytest.approx(1.0)
    assert report.stalled is True


def test_the_documented_example_reports_the_documented_codes():
    # The trace and the outputs in docs/vectory_benchmark.md, kept honest here.
    stuck = []
    for minute in range(3):
        stuck.append(
            {
                "type": "tool_call",
                "name": "search",
                "input": {"query": "pricing", "requested_at": f"09:0{minute}"},
            }
        )
        stuck.append({"type": "tool_result", "output": "no rows matched"})

    report = detect_trajectory_pathologies(
        stuck,
        thresholds=PathologyThresholds(max_thrash_rate=0.1),
        ignored_args={"search": ["requested_at"]},
    )

    assert (report.cycle_period, report.cycle_repetitions) == (1, 3)
    assert report.stall_score == pytest.approx(1.0)
    assert report.codes == ["tool_loop", "no_progress_stall", "argument_thrash"]


def test_comparing_two_large_payloads_stays_bounded(monkeypatch):
    calls = []
    original = trajectory_pathology.levenshtein_distance

    def measure(left, right, *, score_cutoff):
        calls.append((len(left), len(right), score_cutoff))
        return original(left, right, score_cutoff=score_cutoff)

    monkeypatch.setattr(trajectory_pathology, "levenshtein_distance", measure)
    shared = "line of output\n" * 20_000
    # Single substitutions are exact from the length bounds alone.
    assert observation_similarity(shared + "a" + shared, shared + "b" + shared) > 0.95
    assert not calls
    assert observation_similarity(shared + "ab" + shared, shared + "cd" + shared) > 0.95
    assert calls.pop() == (2, 2, 2)
    first, second = "a" * 300_000, "b" * 300_000
    assert observation_similarity(first, second) is None
    assert calls == [(300_000, 300_000, trajectory_pathology.OBSERVATION_COMPARE_CELLS // 300_000)]


@pytest.mark.parametrize("budget", [4, 100])
def test_unresolved_stalls_reach_exports_and_cli(monkeypatch, capsys, budget):
    monkeypatch.setattr(trajectory_pathology, "OBSERVATION_COMPARE_CELLS", budget)
    first, second = "a" * 100, "b" + "a" * 98 + "c"
    assert observation_similarity(first, second) is None
    assert observation_similarity(first, first) == 1.0
    run = _fixture_runs()["research.search_converges.001.run_0"]
    run = run.model_copy(update={"events": [normalize_event(e) for e in _observations(first, second)]})
    score = score_run(_loop_task(run.task_id), run)
    for row in (score.facts, score_rows([score])[0]):
        assert row["stall_unknown_pairs"] == 1
        assert row["stall_score"] is None
        assert row["stalled"] is None
        assert "no_progress_stall" not in row["trajectory_pathologies"]
    _load_runner_module()._print_summary([score], pd.DataFrame())
    assert "Inconclusive stall verdicts: 1" in capsys.readouterr().out


def test_bounds_can_decide_stalls_without_exact_scores(monkeypatch):
    monkeypatch.setattr(trajectory_pathology, "OBSERVATION_COMPARE_CELLS", 100)
    first, second = "a" * 100, "b" + "a" * 98 + "c"
    for observations, expected in [
        ((first, second, second, second), True),
        ((first, second, "z"), False),  # at most half, exactly on threshold
        ((first, second, second), None),
    ]:
        report = detect_trajectory_pathologies(_observations(*observations))
        assert report.stall_unknown_pairs == 1
        assert report.stall_score is None
        assert report.stalled is expected
        assert ("no_progress_stall" in report.codes) == (expected is True)
    # At least two edits, so similarity cannot strictly exceed 0.98.
    report = detect_trajectory_pathologies(
        _observations(first, second), thresholds=PathologyThresholds(stall_similarity=0.98)
    )
    assert report.stall_unknown_pairs == 0
    assert report.stall_score == 0.0
    # Even replacing the whole core would leave the observations similar.
    report = detect_trajectory_pathologies(_observations("x" * 3000 + first, "x" * 3000 + second))
    assert report.stall_score == 1.0


def test_a_similarity_sitting_exactly_on_the_threshold_is_not_a_stall():
    # Seven edits over ten characters is exactly 0.3, and must stay exactly 0.3 rather
    # than drifting just past a 0.3 threshold.
    on_threshold = _observations("abcdefghij", "abcXXXXXXX")

    assert observation_similarity("abcdefghij", "abcXXXXXXX") == 0.3
    assert detect_trajectory_pathologies(
        on_threshold, thresholds=PathologyThresholds(stall_similarity=0.3)
    ).stall_score == pytest.approx(0.0)
    assert detect_trajectory_pathologies(
        on_threshold, thresholds=PathologyThresholds(stall_similarity=0.29)
    ).stall_score == pytest.approx(1.0)


def test_verdicts_flip_exactly_at_the_configured_thresholds():
    trace = _calls("search", "read", "search", "read") + _observations("same", "same", "fresh")
    half = detect_trajectory_pathologies(trace)

    assert half.cycle_repetitions == 2
    assert half.oscillations == 1
    assert half.stall_score == pytest.approx(0.5)
    assert half.thrash_rate == pytest.approx(0.5)

    # On the threshold the trace is not flagged; one step past it, every verdict flips.
    on_threshold = detect_trajectory_pathologies(
        trace,
        thresholds=PathologyThresholds(
            max_cycle_repetitions=2,
            max_oscillations=1,
            max_stall_score=0.5,
            max_thrash_rate=0.5,
        ),
    )

    assert (on_threshold.looping, on_threshold.oscillating) == (False, False)
    assert (on_threshold.stalled, on_threshold.thrashing) == (False, False)
    assert on_threshold.codes == []

    past_threshold = detect_trajectory_pathologies(
        trace,
        thresholds=PathologyThresholds(
            max_cycle_repetitions=1,
            max_oscillations=0,
            max_stall_score=0.49,
            max_thrash_rate=0.49,
        ),
    )

    assert (past_threshold.looping, past_threshold.oscillating) == (True, True)
    assert (past_threshold.stalled, past_threshold.thrashing) == (True, True)
    assert past_threshold.codes == [
        "tool_loop",
        "tool_oscillation",
        "no_progress_stall",
        "argument_thrash",
    ]


def _fixture_runs():
    payload = load_submission_payload(SUBMISSION)
    return {run.run_id: run for run in (normalize_run(raw) for raw in payload)}


def test_fixture_traces_separate_a_stuck_run_from_a_grounded_one():
    runs = _fixture_runs()

    thrash = detect_trajectory_pathologies(runs["research.search_converges.001.run_0"])

    assert thrash.total_calls == 9
    assert thrash.cycle_period == 1
    assert thrash.cycle_repetitions == 9
    assert thrash.thrash_rate == pytest.approx(8 / 9, abs=1e-4)
    assert thrash.looping is True
    assert thrash.thrashing is True
    assert "tool_loop" in thrash.codes

    grounded = detect_trajectory_pathologies(runs["coding.inspect_before_edit.001.run_0"])

    assert grounded.cycle_period is None
    assert grounded.thrash_rate == pytest.approx(0.0)
    assert grounded.codes == []


def test_detectors_cover_a_five_hundred_step_trace():
    trace = []
    for step in range(500):
        trace.append({"type": "tool_call", "name": f"tool_{step % 7}", "input": {"step": step}})
        trace.append({"type": "tool_result", "output": f"result {step} " + "x" * 400})

    report = detect_trajectory_pathologies(trace)

    assert report.total_calls == 500
    assert report.observations == 500
    assert report.stalled_steps == 499


def test_a_long_trace_without_any_repeat_stays_the_cheap_case():
    class CountedNames(list):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    names = CountedNames(f"tool_{step}" for step in range(4000))
    assert dominant_cycle(names) == (None, 0, None)
    assert 0 < names.reads <= 2 * MAX_CYCLE_PERIOD * len(names)


def _loop_task(task_id):
    return BenchmarkTask(
        task_id=task_id,
        title="Research Trajectory",
        domain="research",
        intent="Search once, then synthesize.",
        setup="Retrieve the decisive source.",
        success_criteria=["source"],
        limits=TaskLimits(max_events=40, max_tool_calls=20, turn_cliff_events=30),
        checks=TaskChecks(),
    )


def test_scored_runs_and_report_rows_carry_the_pathology_diagnostics():
    thrash = _fixture_runs()["research.search_converges.001.run_0"]

    score = score_run(_loop_task(thrash.task_id), thrash)
    row = score_rows([score])[0]

    assert score.facts["cycle_period"] == 1
    assert score.facts["cycle_repetitions"] == 9
    assert score.facts["cycle_start"] == 0
    assert score.facts["oscillation_count"] == 0
    assert score.facts["stall_score"] == pytest.approx(0.0)
    assert score.facts["thrash_rate"] == pytest.approx(8 / 9, abs=1e-4)
    # Thrash is the redundant-call rate read as a pathology, from one shared count.
    assert score.facts["thrash_rate"] == score.facts["redundant_call_rate"]
    assert score.facts["trajectory_pathologies"] == "tool_loop,argument_thrash"
    assert row["cycle_repetitions"] == 9
    assert row["cycle_start"] == 0
    assert row["trajectory_pathologies"] == "tool_loop,argument_thrash"


def test_scoring_canonicalizes_the_observed_calls_once(monkeypatch):
    # The reference-based metrics and the reference-free pathologies read one canonical
    # sequence, so scoring a run must not rebuild the same calls per measurement.
    thrash = _fixture_runs()["research.search_converges.001.run_0"]
    canonicalized = []
    original = trajectory.canonical_tool_call

    def counting(name, arguments=None, **kwargs):
        canonicalized.append(name)
        return original(name, arguments, **kwargs)

    monkeypatch.setattr(trajectory, "canonical_tool_call", counting)
    score = score_run(_loop_task(thrash.task_id), thrash)

    assert score.facts["cycle_repetitions"] == 9
    assert len(canonicalized) == 9


def test_cli_summary_prints_detected_trajectory_pathologies(capsys):
    thrash = _fixture_runs()["research.search_converges.001.run_0"]
    scores = [score_run(_loop_task(thrash.task_id), thrash)]

    _load_runner_module()._print_summary(scores, pd.DataFrame())
    output = capsys.readouterr().out

    assert "Trajectory pathologies: argument_thrash: 1, tool_loop: 1" in output
