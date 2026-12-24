"""Request and response shapes. Row numbers start at 0 and do not count the header."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from products.dataset_doctor.domain.data import Format
from products.dataset_doctor.domain.datasets import OpinionStatus, Status
from products.dataset_doctor.domain.findings import Kind, Report
from products.dataset_doctor.domain.opinion import CheckedOpinion


def _no_null_bytes(text: str) -> str:
    if "\x00" in text:
        raise ValueError("Text cannot contain null bytes")
    return text


ColumnName = Annotated[str, Field(max_length=200), AfterValidator(_no_null_bytes)]


class DatasetInfoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    status: Status
    rows: int
    created_by: str
    created_at: datetime


class ColumnsOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    text: str
    label: str
    split: str | None


class KindCountOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    kind: Kind
    findings: int
    fixable: int
    accepted: int


class DatasetOut(DatasetInfoOut):
    form: Format
    columns: ColumnsOut
    threshold: float
    error: str | None = Field(description="Why the dataset could not be checked")
    report: Report | None
    kinds: list[KindCountOut]


class ExcerptOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    row: int
    text: str
    label: str
    split: str


class FindingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    kind: Kind
    message: str
    rows: list[int]
    drop: list[int] = Field(description="Rows that the fix deletes")
    relabel: dict[int, str] = Field(description="Row to new label")
    excerpts: list[ExcerptOut] = Field(description="The start of the first rows")
    accepted: bool
    revision: int = Field(description="Send this back with a decision")
    decided_by: str | None
    opinion_status: OpinionStatus
    opinion: CheckedOpinion | None
    opinion_error: str | None = Field(description="Why the last attempt gave no opinion")


class DecisionIn(BaseModel):
    accepted: bool
    revision: int = Field(ge=0, le=2**31 - 1, description="The revision you saw. A newer one gives a conflict")


class KindDecisionIn(BaseModel):
    accepted: bool


class PreviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    before: int
    after: int
    relabelled: int
