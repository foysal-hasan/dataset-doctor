"""What the checks need: storage, and a model that learns from the texts."""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from typing import Protocol
from uuid import UUID

from foundation.application.ports import JobQueue
from products.dataset_doctor.domain.checks import Learned, Lesson
from products.dataset_doctor.domain.datasets import CheckedDataset, DatasetInfo, Excerpt, SavedFinding, Upload
from products.dataset_doctor.domain.findings import Finding, Kind, Report
from products.dataset_doctor.domain.fixes import Fix
from products.dataset_doctor.domain.opinion import CheckedOpinion


class Learner(Protocol):
    async def learn(self, lesson: Lesson) -> Learned:
        """If it is too much work, the result says so and has no findings."""


class DatasetStore(Protocol):
    async def plan(self) -> str: ...
    async def lock(self) -> None:
        """Serialize changes that are checked against a limit."""

    async def usage(self) -> tuple[int, int]:
        """Rows in all datasets, and the number of datasets that are being checked."""

    async def add(self, upload: Upload, rows: int, actor: str) -> UUID: ...
    async def get(self, dataset_id: UUID) -> CheckedDataset | None: ...
    async def list(self, before: UUID | None, limit: int) -> builtins.list[DatasetInfo]: ...
    async def delete(self, dataset_id: UUID) -> bool: ...
    async def upload(self, dataset_id: UUID) -> Upload | None: ...

    async def save_report(
        self, dataset_id: UUID, report: Report, findings: Sequence[Finding], excerpts: Sequence[Sequence[Excerpt]]
    ) -> bool:
        """Only while the dataset is being checked."""

    async def save_failure(self, dataset_id: UUID, error: str) -> bool:
        """Only while the dataset is being checked. Its rows are deleted."""

    # Findings
    async def findings(
        self, dataset_id: UUID, kind: Kind | None, after: UUID | None, limit: int
    ) -> builtins.list[SavedFinding]: ...
    async def finding(self, dataset_id: UUID, finding_id: UUID) -> SavedFinding | None: ...
    async def accepted_fixes(self, dataset_id: UUID) -> builtins.list[Fix]: ...
    async def decide(self, finding_id: UUID, accepted: bool, revision: int, actor: str) -> bool:
        """Only if nobody decided since this revision."""

    async def decide_kind(self, dataset_id: UUID, kind: Kind, accepted: bool, actor: str) -> None:
        """Every finding of a kind that has a fix."""

    # Second opinions
    async def start_opinion(self, finding_id: UUID) -> int | None:
        """Return the new run number, or None if an opinion is on its way."""

    async def save_opinion(self, finding_id: UUID, run: int, opinion: CheckedOpinion) -> bool:
        """Only if this run is still the current one."""

    async def save_opinion_failure(self, finding_id: UUID, run: int, error: str) -> bool:
        """Only if this run is still the current one."""


class DatasetUnit(Protocol):
    @property
    def store(self) -> DatasetStore: ...
    @property
    def jobs(self) -> JobQueue: ...


class DatasetUnits(Protocol):
    def __call__(self, org_id: UUID) -> AbstractAsyncContextManager[DatasetUnit]: ...
