"""Deciding on findings, and downloading the cleaned data."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from foundation.domain.errors import Conflict, InvalidInput, NotFound
from foundation.domain.files import write_table
from products.dataset_doctor.domain.data import Dataset, Format, dump, parse
from products.dataset_doctor.domain.datasets import CheckedDataset, SavedFinding, Status
from products.dataset_doctor.domain.findings import Kind
from products.dataset_doctor.domain.fixes import Plan, changes, cleaned, plan

from .checking import NOT_FOUND
from .ports import DatasetStore, DatasetUnits

NO_FINDING = "There is no such finding."


@dataclass(frozen=True)
class Preview:
    before: int
    after: int
    relabelled: int


class Reviewing:
    def __init__(self, units: DatasetUnits):
        self._units = units

    async def findings(
        self, org_id: UUID, dataset_id: UUID, kind: Kind | None, after: UUID | None, limit: int
    ) -> list[SavedFinding]:
        async with self._units(org_id) as unit:
            await _checked(unit.store, dataset_id)
            return await unit.store.findings(dataset_id, kind, after, limit)

    async def finding(self, org_id: UUID, dataset_id: UUID, finding_id: UUID) -> SavedFinding:
        async with self._units(org_id) as unit:
            return await _finding(unit.store, dataset_id, finding_id)

    async def decide(
        self, org_id: UUID, dataset_id: UUID, finding_id: UUID, accepted: bool, revision: int, actor: str
    ) -> SavedFinding:
        async with self._units(org_id) as unit:
            finding = await _finding(unit.store, dataset_id, finding_id)
            if accepted and not finding.fixable:
                raise InvalidInput("This finding has no automatic fix.")
            if not await unit.store.decide(finding_id, accepted, revision, actor):
                raise Conflict("Someone else decided on this finding. Open the dataset again to see it.")
            return await _finding(unit.store, dataset_id, finding_id)

    async def decide_kind(self, org_id: UUID, dataset_id: UUID, kind: Kind, accepted: bool, actor: str) -> None:
        async with self._units(org_id) as unit:
            await _checked(unit.store, dataset_id)
            await unit.store.decide_kind(dataset_id, kind, accepted, actor)

    async def preview(self, org_id: UUID, dataset_id: UUID) -> Preview:
        async with self._units(org_id) as unit:
            dataset = await _checked(unit.store, dataset_id)
            accepted = plan(await unit.store.accepted_fixes(dataset_id))
        return Preview(dataset.rows, dataset.rows - len(accepted.drop), len(accepted.relabel))

    async def cleaned(self, org_id: UUID, dataset_id: UUID) -> tuple[Format, str]:
        def write(data: Dataset, accepted: Plan, form: Format) -> str:
            return dump(cleaned(data, accepted), data.names, form)

        return await self._export(org_id, dataset_id, write)

    async def changes(self, org_id: UUID, dataset_id: UUID) -> str:
        def write(data: Dataset, accepted: Plan, _: Format) -> str:
            return write_table([("row", "action", "reason", "from", "to"), *changes(data, accepted)])

        return (await self._export(org_id, dataset_id, write))[1]

    async def _export(
        self, org_id: UUID, dataset_id: UUID, write: Callable[[Dataset, Plan, Format], str]
    ) -> tuple[Format, str]:
        async with self._units(org_id) as unit:
            await _checked(unit.store, dataset_id)
            upload = await unit.store.upload(dataset_id)
            fixes = await unit.store.accepted_fixes(dataset_id)
        if upload is None:
            raise NotFound(NOT_FOUND)

        def work() -> str:
            return write(parse(upload.content, upload.form, upload.columns), plan(fixes), upload.form)

        return upload.form, await asyncio.to_thread(work)


async def _checked(store: DatasetStore, dataset_id: UUID) -> CheckedDataset:
    dataset = await store.get(dataset_id)
    if dataset is None:
        raise NotFound(NOT_FOUND)
    if dataset.status is not Status.READY:
        raise Conflict("This dataset has no finished check.")
    return dataset


async def _finding(store: DatasetStore, dataset_id: UUID, finding_id: UUID) -> SavedFinding:
    finding = await store.finding(dataset_id, finding_id)
    if finding is None:
        raise NotFound(NO_FINDING)
    return finding
