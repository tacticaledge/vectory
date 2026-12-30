"""Promote accepted failure modes into inspectable evaluator definitions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .schemas import (
    BinaryJudgeOutputSchema,
    dump_evaluator_definition,
    parse_evaluator_definition,
)
from .validation import normalize_binary_label


DEFAULT_INPUT_FIELDS = ("input", "output", "reference", "trace", "events")


def _mapped_field(field, mapping):
    """Resolve logical evaluator fields against the Dataset page selection."""
    aliases = {"input": mapping.get("input"), "output": mapping.get("output"),
               "reference": mapping.get("expected")}
    return aliases.get(field) or field


def promoted_consent_key(provider, model, definition, mapping, include_reference, records):
    """Every promoted prompt needs approval, including arbitrary column names."""
    scope = [provider, model, definition, mapping, include_reference, records]
    encoded = json.dumps(scope, default=str, sort_keys=True).encode()
    return "trace-consent-" + hashlib.sha256(encoded).hexdigest()


def approved_batch(frame, max_samples):
    """Use the same ordered rows for approval, token estimates and evaluation."""
    return frame.head(int(max_samples))


def evaluator_binding(definition):
    """Only new artifacts explicitly declaring columns require every field."""
    if definition.get("input_binding"):
        return definition["input_binding"]
    if tuple(definition["input_fields"]) == DEFAULT_INPUT_FIELDS[:-1]:
        return "roles"
    return "legacy"


def complete_fields(frame, candidates):
    """Default to fields with evidence on every row, including event-only traces."""
    return [field for field in dict.fromkeys(candidates)
            if field in frame.columns and frame[field].notna().all()
            and frame[field].map(has_evidence).all()]


def result_evidence(frame, mapping, projected=None):
    """Use the same projected JSON as the provider for promoted results and exports."""
    if projected is not None:
        evidence = frame.iloc[:, :0].reset_index(drop=True).copy()
        evidence["Judge evidence"] = projected
        return evidence
    fields = [mapping.get(k) for k in ("input", "expected", "output")]
    return frame[[key for key in dict.fromkeys(fields) if key]].reset_index(drop=True).copy()


def promoted_input(record, fields, mapping, include_reference=True, *, binding="columns"):
    """Project a row onto the reviewed field list, retaining structured tool evidence."""
    values = {}
    for field in fields:
        key = _mapped_field(field, mapping) if binding == "roles" else field
        is_reference = (key == mapping.get("expected") or
                        (binding != "columns" and field in ("expected", "reference")))
        if not include_reference and is_reference:
            continue
        if binding == "columns" and not has_evidence(record.get(key)):
            raise ValueError(f"Missing selected evaluator field: {field}. Check the dataset before judging.")
        if key is not None and key in record:
            values[field] = record[key]
    if not any(has_evidence(v) for v in values.values()):
        raise ValueError("No selected evaluator fields are available for this row.")
    return json.dumps(values, ensure_ascii=False, default=str, allow_nan=False)


def project_batch(frame, definition, mapping, include_reference):
    """Prepare the exact evidence once, preserving floats and treating missing cells as null."""
    if not frame.columns.is_unique:
        raise ValueError("Select a dataset with unique column names before judging.")
    rows = frame.astype(object).where(frame.notna(), None).to_dict(orient="records")
    binding = evaluator_binding(definition)
    return [promoted_input(row, definition["input_fields"], mapping, include_reference,
                           binding=binding) for row in rows]


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "failure-mode"


def _example_texts(failure_mode: Mapping[str, Any]) -> list[str]:
    examples = failure_mode.get("examples") or failure_mode.get("example_quotes") or []
    if isinstance(examples, str):
        examples = [examples]
    return [str(example).strip() for example in examples if str(example).strip()]


def has_evidence(value: Any) -> bool:
    """Report whether a record value carries text a judge example could show."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, Sequence, set, frozenset)):
        return len(value) > 0
    return True


def _example_input(
    record: Mapping[str, Any], fields: Sequence[str], index: int
) -> dict[str, Any]:
    """Collect the declared input fields a record actually carries.

    Absent fields are dropped so an optional column does not block promotion, but a
    record carrying none of them would become a content-free example that teaches the
    judge nothing, so it is rejected instead of silently promoted.
    """
    values = {field: record[field] for field in fields if field in record}
    if not any(has_evidence(value) for value in values.values()):
        raise ValueError(
            f"Train split record {index} carries no content in any requested input "
            f"field: {', '.join(fields)}"
        )
    return values


def train_split_expert_examples(
    records: Sequence[Mapping[str, Any]],
    *,
    input_fields: Sequence[str],
    label_field: str,
    critique_field: str,
    id_field: str = "id",
    limit_per_class: int = 4,
) -> list[dict[str, Any]]:
    """Select balanced judge examples from the train split only.

    Drawing examples from the train partition keeps dev and test records out of the
    evaluator definition, so later validation measures the judge on text it never saw.
    Records without an expert critique are skipped, because an example without the
    reasoning behind its verdict cannot teach the judge. A critiqued record that
    carries none of the requested input fields is rejected rather than promoted into
    an example with an empty input. The critiqued records must cover both verdicts, so
    a promoted evaluator always carries Pass and Fail examples.
    """
    if limit_per_class < 1:
        raise ValueError("At least one example per class is required")
    fields = list(dict.fromkeys(input_fields))
    if not fields:
        raise ValueError("At least one input field is required to build judge examples")
    grouped: dict[str, list[dict[str, Any]]] = {"Fail": [], "Pass": []}
    for index, record in enumerate(records):
        if label_field not in record:
            raise ValueError(f"Train split record {index} is missing the label field: {label_field}")
        critique = str(record.get(critique_field) or "").strip()
        if not critique:
            continue
        result = normalize_binary_label(record[label_field])
        source = record.get(id_field)
        grouped[result].append(
            {
                "source_id": f"train:{source if source is not None else index}",
                "input": _example_input(record, fields, index),
                "critique": critique,
                "result": result,
            }
        )
    examples = [*grouped["Fail"][:limit_per_class], *grouped["Pass"][:limit_per_class]]
    if not examples:
        raise ValueError(
            f"No train split record carries a non-empty {critique_field!r} critique"
        )
    if {example["result"] for example in examples} != {"Pass", "Fail"}:
        raise ValueError(
            "Train split needs at least one critiqued Pass record and one critiqued "
            "Fail record, because a judge taught only one verdict cannot be validated"
        )
    return examples


def validate_evaluator_definition(
    value: Mapping[str, Any], *, required_kind: str | None = None
) -> dict[str, Any]:
    """Validate the complete portable evaluator contract at an import boundary."""
    evaluator = parse_evaluator_definition(value, required_kind=required_kind)
    return dump_evaluator_definition(evaluator)


def build_evaluator_definition(
    name: str,
    failure_mode: Mapping[str, Any],
    *,
    kind: str = "llm_judge",
    input_fields: Sequence[str] | None = None,
    input_binding: str | None = None,
    pass_definition: str | None = None,
    rule_pattern: str | None = None,
    source_annotation_ids: Sequence[int | str] | None = None,
    expert_examples: Sequence[Mapping[str, Any]] | None = None,
    errors_reviewed: bool = False,
) -> dict[str, Any]:
    """Build an unvalidated evaluator artifact from a human-accepted failure mode."""
    description = str(failure_mode.get("description") or failure_mode.get("definition") or "").strip()
    if not description:
        raise ValueError("Failure mode must have a description before promotion")
    if kind not in {"llm_judge", "regex", "contains"}:
        raise ValueError(f"Unsupported evaluator kind: {kind}")
    if kind in {"regex", "contains"} and not rule_pattern:
        raise ValueError(f"{kind} evaluators require a rule pattern")

    evaluator_id = f"failure-{_slugify(name)}"
    examples = _example_texts(failure_mode)
    fields = list(input_fields or DEFAULT_INPUT_FIELDS)
    pass_text = pass_definition or (
        f"The failure mode '{name}' is not present. The output satisfies the relevant requirement."
    )
    fail_text = description
    normalized_expert_examples = []
    for example in expert_examples or []:
        critique = str(example.get("critique") or "").strip()
        result = str(example.get("result") or "").strip().casefold()
        if not critique:
            raise ValueError("Every expert example must include a detailed critique")
        if result not in {"pass", "fail"}:
            raise ValueError("Every expert example result must be Pass or Fail")
        normalized_expert_examples.append(
            {
                "input": dict(example.get("input") or {}),
                "critique": critique,
                "result": result.title(),
            }
        )

    definition: dict[str, Any] = {
        "schema_version": "1.0",
        "evaluator_id": evaluator_id,
        "name": name,
        "kind": kind,
        "status": "draft_unvalidated",
        "input_fields": fields,
        "input_binding": input_binding or ("columns" if input_fields else "roles"),
        "failure_mode": {
            "name": name,
            "description": description,
            "source_examples": examples,
            "source_annotation_ids": [str(value) for value in (source_annotation_ids or [])],
        },
        "decision": {
            "type": "binary",
            "pass_definition": pass_text,
            "fail_definition": fail_text,
        },
        "validation": {
            "required": True,
            "validated": False,
            "minimum_tpr": 0.8,
            "minimum_tnr": 0.8,
            "note": "Do not use as a release gate until measured against held-out human labels.",
        },
        "lifecycle_checkpoints": {
            "human_review_completed": bool(source_annotation_ids),
            "obvious_errors_reviewed": bool(errors_reviewed),
            "expert_examples_include_pass_and_fail": {
                example["result"] for example in normalized_expert_examples
            } == {"Pass", "Fail"},
            "note": (
                "Fix pervasive product errors and repeat human review before investing in automation."
            ),
        },
        "expert_examples": normalized_expert_examples,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if kind == "llm_judge":
        rendered_expert_examples = []
        for index, example in enumerate(normalized_expert_examples[:8], start=1):
            rendered_expert_examples.append(
                f"<example-{index}>\n"
                f"<input>{json.dumps(example['input'], ensure_ascii=False, default=str)}</input>\n"
                f"<critique>{example['critique']}</critique>\n"
                f"<result>{example['result']}</result>\n"
                f"</example-{index}>"
            )
        example_section = "\n\n".join(rendered_expert_examples)
        if not example_section:
            example_section = "No expert examples attached yet. Add both Pass and Fail critiques before validation."
        definition["prompt"] = f"""You are evaluating one specific failure mode: {name}.

## Definitions
PASS: {pass_text}
FAIL: {fail_text}

## Principal domain expert examples
{example_section}

## Trace or output to evaluate
{{{{evaluation_input}}}}

Assess only this failure mode. Cite concrete evidence from the supplied input in the critique.
Return JSON that conforms to the required schema. Write the critique before the result."""
        definition["output_schema"] = BinaryJudgeOutputSchema().model_dump(
            mode="json", by_alias=True
        )
    else:
        definition["rule"] = {
            "pattern": rule_pattern,
            "match_means": "Fail",
            "case_sensitive": False,
        }
    return validate_evaluator_definition(definition)
