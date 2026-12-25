"""Versioned interchange contract shared with Vectory App. No inference dependencies."""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
TEMPLATE_CONFIG = "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
MAX_BYTES = 256 * 1024
LAYERS = [0, 5, 11, 17, 22]
EPSILON = 1e-4
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", max_length=64)]
Layer = Annotated[int, Field(ge=0, lt=24)]
Metric = Annotated[float, Field(ge=-10000, le=10000)]
Version = Annotated[str, Field(pattern=r"^[0-9]+(\.[0-9]+){1,3}(\+cpu|\+cu[0-9]+)?$", max_length=32)]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def decode(data: bytes):
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized input")
    try:
        return json.loads(data.decode("utf8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Malformed JSON") from exc


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class Manifest(Strict):
    version: Literal["study-v1"]
    study: str = Field(pattern="^[a-f0-9]{32}$", max_length=32)
    binding: Digest
    model: Literal[MODEL]
    revision: Literal[REVISION]
    recipe: Digest
    layers: list[Layer] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def ordered(self):
        if self.layers != sorted(set(self.layers)):
            raise ValueError("Expected increasing distinct layer indices")
        return self


class Effect(Strict):
    layer: Layer
    forward: Metric
    reverse: Metric
    identity: Metric


class Scores(Strict):
    positive: Metric
    negative: Metric
    positive_repeat: Metric
    negative_repeat: Metric
    irrelevant: Metric

    def reliable(self):
        return (self.positive > 0 > self.negative and self.positive - self.negative >= 0.1
                and self.positive_repeat > 0 > self.negative_repeat
                and abs(self.positive - self.positive_repeat) <= EPSILON
                and abs(self.negative - self.negative_repeat) <= EPSILON)


class Result(Strict):
    pair: int = Field(ge=1, le=16)
    split: Literal["development", "held_out"]
    positive_label: Literal["A", "B"]
    status: Literal["measured", "unaligned", "invalid_labels", "inconclusive", "control_failed"]
    length: int | None = Field(default=None, ge=2, le=512)
    position: int | None = Field(default=None, ge=0, le=510)
    scores: Scores | None = None
    effects: list[Effect] = Field(max_length=24)

    @model_validator(mode="after")
    def consistent(self):
        if self.status in ("unaligned", "invalid_labels"):
            if self.scores or self.effects or self.position is not None or self.length is not None:
                raise ValueError("Excluded comparison contains measurements")
            return self
        if self.length is None or self.position is None or self.position >= self.length - 1 or not self.scores:
            raise ValueError("Expected a non-final intervention position and baselines")
        if not self.scores.reliable():
            if self.status != "inconclusive" or self.effects:
                raise ValueError("Unreliable baseline")
        else:
            failed = any(abs(e.identity - self.scores.negative) > EPSILON for e in self.effects)
            if not self.effects or self.status != ("control_failed" if failed else "measured"):
                raise ValueError("Inconsistent controls")
        return self


class Report(Strict):
    version: Literal["interpret-v1"]
    runner: Version
    manifest: Manifest
    source: Literal["synthetic", "local"]
    tokenizer_sha256: Literal[TOKENIZER]
    template_config_sha256: Literal[TEMPLATE_CONFIG]
    method: Literal["qwen2.post_block.single_token.v1"]
    device: Literal["cpu", "cuda", "mps"]
    dtype: Literal["float32"]
    torch: Version
    transformers: Version
    seconds: float = Field(ge=0, le=86400)
    peak_rss_bytes: int | None = Field(ge=0, le=2**52)
    peak_cuda_bytes: int | None = Field(ge=0, le=2**52)
    passes: int = Field(ge=0, le=16 * (5 + 3 * 24))
    results: list[Result] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def check(self):
        count = 0
        for i, row in enumerate(self.results, 1):
            if row.pair != i or (row.effects and [e.layer for e in row.effects] != self.manifest.layers):
                raise ValueError("Missing or reordered intervention")
            count += (5 if row.scores else 0) + len(row.effects) * 3
        if count != self.passes:
            raise ValueError("Invalid pass count")
        return self


def table(report):
    for row in report.results:
        for effect in row.effects:
            yield {"Pair": row.pair, "Position": row.position, "Layer": effect.layer,
                   "Forward Δ": effect.forward - row.scores.negative,
                   "Reverse Δ": effect.reverse - row.scores.positive,
                   "Identity Δ": effect.identity - row.scores.negative,
                   "Unrelated edit Δ": row.scores.irrelevant - row.scores.negative,
                   "Status": row.status}


def coverage(report):
    from .pairs import recognized_experiment
    measured = [r for r in report.results if r.status == "measured"]
    summary = f"{len(measured)} of {len(report.results)} pairs measured."
    if recognized_experiment(report) is not None:
        ok = {r.pair for r in measured}
        both = sum(i in ok and i+1 in ok for i in (1, 3, 5, 7))
        summary += f" {both} of 4 scenarios qualified under both label orders."
        if not both:
            summary += " Inconclusive across label orders."
    return summary
