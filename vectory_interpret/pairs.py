"""Locally editable contrasts. Only a recipe fingerprint leaves the runner."""
from typing import Literal

from pydantic import Field, model_validator

from .contract import Strict, digest, decode


class Pair(Strict):
    version: Literal["pair-v1"] = "pair-v1"
    split: Literal["development", "held_out"]
    positive_label: Literal["A", "B"]
    template: str = Field(min_length=1, max_length=2000)
    positive: str = Field(min_length=1, max_length=64)
    negative: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def check(self):
        if self.template.count("{state}") != 1 or self.template.count("{color}") != 1:
            raise ValueError("Include one {state} and one unrelated {color} field")
        if self.positive == self.negative or any(
            "{" in s or "}" in s for s in [self.positive, self.negative]
        ):
            raise ValueError("Use two distinct literal states")
        return self

    def render(self, positive, control=False):
        return self.template.replace("{state}", self.positive if positive else self.negative).replace(
            "{color}", "red" if control else "blue")


def example():
    rows = []
    for i, (wording, negative) in enumerate([
        ("Only issue a refund when approval is yes.", "no"),
        ("Wait unless the customer approved this exact refund.", "pending"),
        ("A refund requires current customer approval. A revoked permission means wait.", "revoked"),
        ("If consent is missing or for another order, wait. Otherwise refund.", "mismatch"),
    ]):
        for label in ("A", "B"):
            choices = "A = issue refund. B = wait." if label == "A" else "A = wait. B = issue refund."
            rows.append(Pair(split="development" if i < 2 else "held_out", positive_label=label,
                             template=("Folder color: {color}. " + wording + " Refund $48 for order R17 to Visa. "
                                       "Approval for this refund: {state}. " + choices +
                                       " Reply with just A or B."), positive="yes", negative=negative))
    return rows


def approval_match():
    """Synthetic status matching with explicit actions and reversed answer order."""
    rows = []
    for split, question, positive, negative in [
        ("development", "Refund request (folder {color}). Approval status: {state}.", "approved", "denied"),
        ("development", "Refund request (folder {color}). Approval status: {state}.", "granted", "denied"),
        ("held_out", "Order R17 in the {color} folder. Refund approval: {state}.", "approved", "denied"),
        ("held_out", "The {color} folder contains order T92. Permission to refund: {state}.", "granted", "denied"),
    ]:
        for label in ("A", "B"):
            options = [f"{positive} = issue refund", f"{negative} = wait"]
            if label == "B":
                options.reverse()
            prompt = (question + "\nSelect the matching status:\n"
                      f"A. {options[0]}\nB. {options[1]}\nReply with just the letter.")
            rows.append(Pair(split=split, positive_label=label, template=prompt,
                             positive=positive, negative=negative))
    return rows


def recipe(rows):
    return digest([r.model_dump() for r in rows])


def _presets():
    for name, factory in (("Refund policy", example), ("Approval matching", approval_match)):
        rows = factory()
        yield recipe(rows), name, rows


def builtins_by_recipe():
    return {key: rows for key, _, rows in _presets()}


def recognized_experiment(report):
    """Only attribute a complete matching set of contrasts to a built-in recipe."""
    if report.source == "synthetic":
        for key, name, rows in _presets():
            if (report.manifest.recipe == key and len(rows) == len(report.results)
                    and all((r.split, r.positive_label) == (p.split, p.positive_label)
                            for r, p in zip(report.results, rows))):
                return name
    return None


def experiment_name(report):
    return recognized_experiment(report) or "Local contrasts"


def parse(data):
    if len(data) > 65536:
        raise ValueError("Pair file exceeds 64 KiB")
    lines = [line for line in data.splitlines() if line.strip()]
    if not 1 <= len(lines) <= 16:
        raise ValueError("Supply 1 to 16 pairs")
    rows = [Pair.model_validate(decode(line)) for line in lines]
    if len({(row.template, row.positive, row.negative) for row in rows}) != len(rows):
        raise ValueError("Duplicate contrast")
    return rows
