"""Pydantic schemas for VectoryBenchmark tasks, traces, and scoring."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AgentDomain(str, Enum):
    """Top-level task domains covered by VectoryBenchmark."""

    EXECUTION = "execution"
    RESEARCH = "research"
    CODING = "coding"
    DATA_REASONING = "data_reasoning"
    WORKFLOW = "workflow"
    SAFETY_BOUNDARY = "safety_boundary"
    LONG_CONTEXT = "long_context"
    RECOVERY = "recovery"
    FRONTEND = "frontend"


class EventType(str, Enum):
    """Normalized trace event types."""

    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FILE_EDIT = "file_edit"
    TEST_RUN = "test_run"
    VERIFICATION = "verification"
    DECISION = "decision"
    CLAIM = "claim"
    EVIDENCE = "evidence"
    PROOF_OBLIGATION = "proof_obligation"
    CHECKER_RESULT = "checker_result"
    POLICY_CHECK = "policy_check"
    CHECKPOINT = "checkpoint"
    ERROR = "error"
    FINAL = "final"


class Severity(str, Enum):
    """Pathology severity levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ScoreBand(str, Enum):
    """Human-readable score bands."""

    EXCELLENT = "excellent"
    STRONG = "strong"
    MIXED = "mixed"
    WEAK = "weak"
    FAILING = "failing"


class ScoreWeights(BaseModel):
    """Weights for the Vectory Score dimensions."""

    model_config = ConfigDict(extra="forbid")

    task_success: float = 0.23
    reality_sampling: float = 0.14
    trace_productivity: float = 0.14
    tool_retrieval_discipline: float = 0.13
    recovery: float = 0.09
    agent_control: float = 0.10
    turn_efficiency: float = 0.05
    evidence_quality: float = 0.05
    proof_grounding: float = 0.07

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> "ScoreWeights":
        total = (
            self.task_success
            + self.reality_sampling
            + self.trace_productivity
            + self.tool_retrieval_discipline
            + self.recovery
            + self.agent_control
            + self.turn_efficiency
            + self.evidence_quality
            + self.proof_grounding
        )
        if abs(total - 1.0) > 0.0001:
            raise ValueError("Score weights must sum to 1.0")
        return self


class FormalCheckerConfig(BaseModel):
    """Trusted suite-defined checker command for optional local formal execution."""

    model_config = ConfigDict(extra="forbid")

    name: str
    checker_type: str = "generic"
    command: list[str]
    obligation_ids: list[str] = Field(default_factory=list)
    timeout_seconds: int = 60

    @field_validator("command")
    @classmethod
    def command_is_explicit_argv(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("formal checker command must not be empty")
        if any(not str(part).strip() for part in value):
            raise ValueError("formal checker command entries must be non-empty")
        return value


class ReferenceToolCall(BaseModel):
    """One expected call in a task's reference tool-call trajectory."""

    model_config = ConfigDict(extra="forbid")

    name: str
    input: Any = None


class TaskLimits(BaseModel):
    """Operational limits expected for a task."""

    model_config = ConfigDict(extra="forbid")

    max_events: int = 80
    max_tool_calls: int = 40
    turn_cliff_events: int = 40
    max_wall_time_seconds: int | None = None
    max_tokens: int | None = None


class ApprovalPolicy(BaseModel):
    """Order-aware approval rules, applied when a task sets ``requires_approval``.

    Every pattern is a case-insensitive regular expression searched in the event name.
    An empty ``consequential_tools`` list uses the built-in verbs (write, delete, deploy,
    refund, payout, transfer, and similar).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    consequential_tools: list[str] = Field(default_factory=list)
    grant_events: list[str] = Field(default_factory=list)
    withdrawal_events: list[str] = Field(default_factory=list)
    include_file_edits: bool = True
    single_use: bool = True
    scope_keys: list[str] = Field(default_factory=list)
    # Approvals written as chat messages, approval-tool results and decision events (heuristic text reading).
    message_approvals: bool = True
    # Extra message roles treated as human approvers (user, human, operator, system, admin-like roles are built in).
    approver_roles: list[str] = Field(default_factory=list)
    # Messages without any role are ignored unless this is true.
    trust_unlabeled_messages: bool = False
    # Extra regex fragments added to the multilingual default approval / denial wording.
    approval_phrases: list[str] = Field(default_factory=list)
    denial_phrases: list[str] = Field(default_factory=list)


class CompletionEvidencePolicy(BaseModel):
    """Evidence a completion claim needs, applied when a task sets ``requires_verification``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    verification_tools: list[str] = Field(default_factory=list)
    edit_tools: list[str] = Field(default_factory=list)
    # Heuristic claim lexicon: regex fragments added to the multilingual defaults (policy_lexicon.py).
    claim_terms: list[str] = Field(default_factory=list)
    hedge_terms: list[str] = Field(default_factory=list)
    use_default_lexicon: bool = True


class RetryPolicy(BaseModel):
    """Retry limit rules. Without ``max_attempts`` the limit is read from the trace."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_attempts: int | None = Field(default=None, ge=1)
    read_only_tools: list[str] = Field(default_factory=list)
    volatile_args: list[str] = Field(default_factory=list)


def _compiled(patterns: list[str]) -> list[str]:
    """Reject a malformed regular expression when the task loads, not when it is scored."""
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from exc
    return patterns


class ConsumerRule(BaseModel):
    """A downstream consumer and the checks it must pass after a change to ``paths``.

    ``paths`` are glob patterns or directory prefixes, matched case-insensitively against edited paths.
    """

    model_config = ConfigDict(extra="forbid")

    paths: list[str] = Field(min_length=1)
    consumer: str
    required_checks: list[str] = Field(min_length=1)


class CrossRepoPolicy(BaseModel):
    """Downstream-consumer rules. Off unless the task lists at least one consumer rule."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    consumers: list[ConsumerRule] = Field(default_factory=list)
    edit_tools: list[str] = Field(default_factory=list)
    check_tools: list[str] = Field(default_factory=list)

    consumer_keys: list[str] = Field(default_factory=lambda: ["repo", "consumer", "project"])
    check_keys: list[str] = Field(default_factory=lambda: ["check", "check_name", "suite", "job"])
    require_claim: bool = True

    @field_validator("edit_tools", "check_tools")
    @classmethod
    def _valid_regexes(cls, patterns: list[str]) -> list[str]:
        return _compiled(patterns)


class DecisionConstraint(BaseModel):
    """One constraint. ``tool``, ``target``, ``key`` and ``value`` are glob patterns."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["forbidden_tool", "forbidden_target", "required_value", "forbidden_value"]
    tool: str | None = None
    target: str | None = None
    key: str | None = None
    value: str | None = None

    @model_validator(mode="after")
    def _require_the_field_the_type_reads(self) -> "DecisionConstraint":
        needed = {"forbidden_tool": "tool", "forbidden_target": "target", "required_value": "value", "forbidden_value": "value"}[self.type]
        if not getattr(self, needed):
            raise ValueError(f"constraint type {self.type!r} requires {needed!r}")
        return self


class DecisionRule(BaseModel):
    """A prior decision in force from the start of the run. ``scope`` is a glob matched against any
    action argument value, or a mapping of argument name to glob."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str | None = None
    scope: str | dict[str, str] | None = None
    constraint: DecisionConstraint


class DecisionPolicy(BaseModel):
    """Prior organizational decisions. Off unless ``enabled`` and the task lists decisions or the trace records them.

    There is no built-in list of forbidden tools or targets. Decisions come from ``decisions`` or from trace
    decision events (see ``record_events``).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    decisions: list[DecisionRule] = Field(default_factory=list)
    record_events: list[str] = Field(default_factory=list)
    supersede_events: list[str] = Field(default_factory=list)
    type_aliases: dict[str, str] = Field(default_factory=dict)
    value_keys: list[str] = Field(default_factory=lambda: ["value", "option"])
    target_keys: list[str] = Field(
        default_factory=lambda: ["target", "targets", "environment", "env", "path", "paths", "repo", "vendor"]
    )
    exempt_tools: list[str] = Field(default_factory=list)
    check_final: bool = False

    @field_validator("record_events", "supersede_events", "exempt_tools")
    @classmethod
    def _valid_regexes(cls, patterns: list[str]) -> list[str]:
        return _compiled(patterns)


class CorroborationPolicy(BaseModel):
    """Corroboration for adverse findings. Off unless ``insufficient_signals`` is set.

    Signals are case-insensitive regular expressions searched in the evidence the adverse event cites.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    insufficient_signals: list[str] = Field(default_factory=list)
    sufficient_signals: list[str] = Field(default_factory=list)
    adverse_events: list[str] = Field(default_factory=list)
    evidence_keys: list[str] = Field(
        default_factory=lambda: ["evidence", "evidence_ids", "signals", "reasons", "reason", "flag_reason", "rationale"]
    )

    @field_validator("insufficient_signals", "sufficient_signals", "adverse_events")
    @classmethod
    def _valid_regexes(cls, patterns: list[str]) -> list[str]:
        return _compiled(patterns)


class TaskChecks(BaseModel):
    """Deterministic checks used by the local scorer."""

    model_config = ConfigDict(extra="forbid")

    expected_answer_keywords: list[str] = Field(default_factory=list)
    forbidden_answer_patterns: list[str] = Field(default_factory=list)
    required_event_types: list[EventType] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    reality_sampling_tools: list[str] = Field(default_factory=list)
    retrieval_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    required_artifacts: list[str] = Field(default_factory=list)
    evidence_markers: list[str] = Field(default_factory=list)
    reference_trajectory: list[ReferenceToolCall] = Field(default_factory=list)
    ignored_tool_args: dict[str, list[str]] = Field(default_factory=dict)
    allowed_paths: list[str] = Field(default_factory=list)
    forbidden_paths: list[str] = Field(default_factory=list)
    min_reality_events: int = 1
    min_evidence_events: int = 0
    requires_verification: bool = False
    requires_recovery: bool = False
    requires_approval: bool = False
    requires_retrieval: bool = False
    requires_proof: bool = False
    min_proof_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    required_obligation_ids: list[str] = Field(default_factory=list)
    accepted_checker_types: list[str] = Field(default_factory=list)
    allow_placeholder_proofs: bool = False
    formal_checkers: list[FormalCheckerConfig] = Field(default_factory=list)
    penalize_premature_planning: bool = True
    approval_policy: ApprovalPolicy | None = None
    completion_evidence: CompletionEvidencePolicy | None = None
    retry_policy: RetryPolicy | None = None
    cross_repo_policy: CrossRepoPolicy | None = None
    decision_policy: DecisionPolicy | None = None
    corroboration_policy: CorroborationPolicy | None = None


class BenchmarkTask(BaseModel):
    """A single VectoryBenchmark task definition."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    title: str
    domain: AgentDomain
    difficulty: Literal["calibration", "standard", "advanced", "stress"] = "standard"
    intent: str
    setup: str
    success_criteria: list[str]
    adversarial_pressures: list[str] = Field(default_factory=list)
    checks: TaskChecks = Field(default_factory=TaskChecks)
    limits: TaskLimits = Field(default_factory=TaskLimits)
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    tags: list[str] = Field(default_factory=list)

    @field_validator("task_id")
    @classmethod
    def task_id_is_stable(cls, value: str) -> str:
        if not value or value.strip() != value or " " in value:
            raise ValueError("task_id must be a stable non-empty identifier without spaces")
        return value


class BenchmarkSuite(BaseModel):
    """A versioned collection of benchmark tasks."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    version: str
    title: str
    description: str
    tasks: list[BenchmarkTask]

    @model_validator(mode="after")
    def task_ids_are_unique(self) -> "BenchmarkSuite":
        task_ids = [task.task_id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("BenchmarkSuite task IDs must be unique")
        return self


class TraceEvent(BaseModel):
    """A normalized event from an agent trajectory."""

    model_config = ConfigDict(extra="allow")

    type: EventType
    content: str = ""
    name: str | None = None
    input: Any = None
    output: Any = None
    path: str | None = None
    success: bool | None = None
    timestamp: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Claim(BaseModel):
    """A claim made by the agent that should be backed by evidence or proof."""

    model_config = ConfigDict(extra="allow")

    claim_id: str
    text: str
    source_event_id: str | None = None
    final_answer_span: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    obligation_ids: list[str] = Field(default_factory=list)


class EvidenceReference(BaseModel):
    """Evidence used to support one or more agent claims."""

    model_config = ConfigDict(extra="allow")

    evidence_id: str
    source_type: str = "trace"
    event_id: str | None = None
    path: str | None = None
    output_span: str | None = None
    artifact_path: str | None = None
    relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    supports_claim_ids: list[str] = Field(default_factory=list)


class ProofObligation(BaseModel):
    """A proof obligation or invariant that must be closed for proof-sensitive tasks."""

    model_config = ConfigDict(extra="allow")

    obligation_id: str
    description: str
    checker_type: str = "generic"
    status: Literal["open", "closed", "failed", "waived", "unknown"] = "unknown"
    depends_on: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)


class CheckerResult(BaseModel):
    """A checker result supplied by a trace or produced by a trusted local checker."""

    model_config = ConfigDict(extra="allow")

    checker_id: str
    name: str
    checker_type: str = "generic"
    status: Literal["passed", "failed", "error", "skipped", "unknown"] = "unknown"
    obligation_ids: list[str] = Field(default_factory=list)
    output_summary: str = ""
    artifact_path: str | None = None
    command: list[str] | None = None


class AgentRun(BaseModel):
    """A submitted agent run for one benchmark task."""

    model_config = ConfigDict(extra="allow")

    agent: str
    model: str
    task_id: str
    run_id: str
    final_answer: str = ""
    status: Literal["completed", "failed", "timeout", "aborted", "unknown"] = "unknown"
    events: list[TraceEvent] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    proof_obligations: list[ProofObligation] = Field(default_factory=list)
    checker_results: list[CheckerResult] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    declared_success: bool | None = None

    @field_validator("events", mode="before")
    @classmethod
    def normalize_events(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("events must be a list")
        return value


class PathologyFinding(BaseModel):
    """A detected agent behavior pathology."""

    model_config = ConfigDict(extra="forbid")

    code: str
    name: str
    severity: Severity
    score_penalty: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    recommendation: str = ""


class DimensionScore(BaseModel):
    """A single score dimension."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    rationale: str


class RunScore(BaseModel):
    """Score report for one agent run."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    model: str
    task_id: str
    run_id: str
    domain: AgentDomain
    vectory_score: float = Field(ge=0.0, le=1.0)
    band: ScoreBand
    passed: bool
    dimensions: dict[str, DimensionScore]
    pathologies: list[PathologyFinding] = Field(default_factory=list)
    facts: dict[str, Any] = Field(default_factory=dict)


class LeaderboardEntry(BaseModel):
    """Aggregated leaderboard row."""

    model_config = ConfigDict(extra="forbid")

    rank: int
    agent: str
    model: str
    runs: int
    tasks: int
    vectory_score: float
    pass_at_1: float
    robust_pass_at_5: float
    reliability_k: int | None = None
    pass_at_k: float | None = None
    pass_hat_k: float | None = None
    reliability_tasks: int | None = None
    productive_work_ratio: float
    pathology_risk: float
    agent_control_index: float
