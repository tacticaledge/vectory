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


def recipe(rows):
    return digest([r.model_dump() for r in rows])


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
