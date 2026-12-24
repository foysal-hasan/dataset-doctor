"""Uploaded datasets, and the findings that people decide on."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from .data import Columns, Dataset, Format
from .findings import Finding, Kind, Report
from .opinion import CheckedOpinion

EXCERPTS = 8
EXCERPT = 600


class Status(StrEnum):
    CHECKING = "checking"
    READY = "ready"
    FAILED = "failed"


class OpinionStatus(StrEnum):
    NONE = "none"
    WORKING = "working"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class Upload:
    name: str
    form: Format
    content: str
    columns: Columns
    threshold: float


@dataclass(frozen=True)
class KindCount:
    kind: Kind
    findings: int
    fixable: int
    accepted: int


@dataclass(frozen=True)
class DatasetInfo:
    id: UUID
    name: str
    status: Status
    rows: int
    created_by: str
    created_at: datetime


@dataclass(frozen=True)
class CheckedDataset(DatasetInfo):
    form: Format
    columns: Columns
    threshold: float
    error: str | None
    report: Report | None
    kinds: Sequence[KindCount]


@dataclass(frozen=True)
class Excerpt:
    row: int
    text: str
    label: str
    split: str


@dataclass(frozen=True)
class SavedFinding:
    id: UUID
    kind: Kind
    message: str
    rows: Sequence[int]
    drop: Sequence[int]
    relabel: Mapping[int, str]
    current: str
    suggested: str
    excerpts: Sequence[Excerpt]
    accepted: bool
    revision: int
    decided_by: str | None
    opinion_status: OpinionStatus
    opinion_run: int
    opinion: CheckedOpinion | None
    opinion_error: str | None

    @property
    def fixable(self) -> bool:
        return bool(self.drop or self.relabel)


def excerpts(dataset: Dataset, findings: Sequence[Finding]) -> list[list[Excerpt]]:
    """For each finding, the start of its first rows."""
    columns = dataset.columns
    texts, labels, splits = (dataset.values(c) for c in (columns.text, columns.label, columns.split))
    return [[Excerpt(i, texts[i][:EXCERPT], labels[i], splits[i]) for i in f.rows[:EXCERPTS]] for f in findings]
