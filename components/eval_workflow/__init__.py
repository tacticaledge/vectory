"""Reusable primitives for Vectory's human-in-the-loop evaluation workflow."""

from .discovery import (
    dataframe_to_records,
    find_related_records,
    select_diverse_samples,
    summarize_coverage,
)
from .leakage import (
    DEFAULT_MINIMUM_CHARACTERS,
    HELD_OUT_SPLITS,
    describe_leakage,
    detect_evaluator_leakage,
    normalize_leakage_text,
)
from .promotion import (
    build_evaluator_definition,
    train_split_expert_examples,
    validate_evaluator_definition,
)
from .redteam import (
    AttackSuccessRate,
    RedTeamProbe,
    RedTeamReport,
    TechniqueSuccessRate,
    score_red_team,
)
from .schemas import (
    ClusteredIntervals,
    EvaluatorDefinition,
    JudgeValidationReport,
    LeakageReport,
    SuccessRateReport,
    dump_evaluator_definition,
    parse_evaluator_definition,
)
from .trace_review import normalize_trace_segments
from .validation import (
    agreement_intervals,
    bootstrap_metric_intervals,
    corrected_success_rate,
    estimate_success_rate,
    normalize_binary_label,
    split_labeled_records,
    validate_evaluator_labels,
)
from .workspace import (
    archive_review_workspace,
    build_review_bundle,
    initialize_review_workspace,
    load_review_workspace,
    save_evaluator_definition,
    save_json_artifact,
    save_jsonl_records,
    save_review_bundle,
)

__all__ = [
    "DEFAULT_MINIMUM_CHARACTERS",
    "HELD_OUT_SPLITS",
    "AttackSuccessRate",
    "ClusteredIntervals",
    "EvaluatorDefinition",
    "JudgeValidationReport",
    "LeakageReport",
    "RedTeamProbe",
    "RedTeamReport",
    "SuccessRateReport",
    "TechniqueSuccessRate",
    "agreement_intervals",
    "archive_review_workspace",
    "bootstrap_metric_intervals",
    "build_evaluator_definition",
    "build_review_bundle",
    "corrected_success_rate",
    "dataframe_to_records",
    "describe_leakage",
    "detect_evaluator_leakage",
    "dump_evaluator_definition",
    "estimate_success_rate",
    "find_related_records",
    "initialize_review_workspace",
    "load_review_workspace",
    "normalize_binary_label",
    "normalize_leakage_text",
    "normalize_trace_segments",
    "parse_evaluator_definition",
    "save_evaluator_definition",
    "save_json_artifact",
    "save_jsonl_records",
    "save_review_bundle",
    "score_red_team",
    "select_diverse_samples",
    "split_labeled_records",
    "summarize_coverage",
    "train_split_expert_examples",
    "validate_evaluator_definition",
    "validate_evaluator_labels",
]
