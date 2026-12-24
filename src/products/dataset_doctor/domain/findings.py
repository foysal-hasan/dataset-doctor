"""What a check can find, and what is saved about it."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field


class Kind(StrEnum):
    MISSING = "missing"
    LABEL_SPELLING = "label_spelling"
    LEAKAGE = "leakage"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"
    NEAR_DUPLICATE = "near_duplicate"
    LABEL_ERROR = "label_error"
    IMBALANCE = "imbalance"
    SPLIT_DRIFT = "split_drift"


@dataclass(frozen=True)
class Finding:
    kind: Kind
    message: str
    rows: list[int] = field(default_factory=list)
    drop: list[int] = field(default_factory=list)
    relabel: dict[int, str] = field(default_factory=dict)
    safe: bool = False  # accepted unless somebody rejects it
    score: float = 0.0
    current: str = ""  # for a suspect label: what it says now, in its usual spelling
    suggested: str = ""


class LabelCheck(BaseModel):
    """A model that is trained on the other rows predicts each label."""

    checked: int = 0
    skipped_labels: list[str] = Field(default=[], description="Labels with too few different texts to check")
    skipped: str | None = Field(default=None, description="Why labels were not checked")
    accuracy: float | None = Field(default=None, description="How often the model agrees with the labels")
    baseline: float | None = Field(default=None, description="Share of the largest label")


class Report(BaseModel):
    labels: dict[str, int]
    splits: dict[str, int]
    label_check: LabelCheck
    near_duplicates_left_out: int = Field(description="Less similar pairs that are not listed")
    near_duplicates_skipped: str | None = Field(description="Why similar texts were not searched")
