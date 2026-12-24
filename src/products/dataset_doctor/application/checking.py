"""Adding datasets and checking them in the background."""

from __future__ import annotations

import asyncio
from uuid import UUID

from foundation.domain.errors import Conflict, InvalidInput, LimitReached, NotFound
from foundation.domain.plans import PLANS
from products.dataset_doctor.domain.checks import conclude, inspect, lesson
from products.dataset_doctor.domain.data import parse
from products.dataset_doctor.domain.datasets import CheckedDataset, DatasetInfo, Upload, excerpts

from .ports import DatasetUnits, Learner

CHECK_JOB = "dataset_doctor.check"
MAX_CHECKING = 2  # Checks are heavy, so one organization cannot fill the queue.
NOT_FOUND = "There is no such dataset."


class Checking:
    def __init__(self, units: DatasetUnits, learner: Learner):
        self._units, self._learner = units, learner

    async def add(self, org_id: UUID, upload: Upload, actor: str) -> CheckedDataset:
        rows = len((await asyncio.to_thread(parse, upload.content, upload.form, upload.columns)).rows)
        async with self._units(org_id) as unit:
            await unit.store.lock()
            stored, checking = await unit.store.usage()
            limit = PLANS[await unit.store.plan()].storage_items
            if stored + rows > limit:
                raise LimitReached(
                    f"Your plan keeps {limit:,} rows over all datasets, and this file has {rows:,}. "
                    "Delete a dataset or upgrade."
                )
            if checking >= MAX_CHECKING:
                raise Conflict(f"{MAX_CHECKING} datasets are being checked. Wait until one is done.")
            dataset_id = await unit.store.add(upload, rows, actor)
            await unit.jobs.add(CHECK_JOB, {"dataset_id": str(dataset_id)}, org_id)
        return await self.get(org_id, dataset_id)

    async def check(self, org_id: UUID, dataset_id: UUID) -> None:
        async with self._units(org_id) as unit:
            dataset, upload = await unit.store.get(dataset_id), await unit.store.upload(dataset_id)
        if dataset is None or upload is None or dataset.report is not None:
            return
        try:
            data = await asyncio.to_thread(parse, upload.content, upload.form, upload.columns)
            basics = await asyncio.to_thread(inspect, data)
        except InvalidInput as e:
            await self._fail(org_id, dataset_id, e.message)
            return
        learned = await self._learner.learn(lesson(basics, upload.threshold))
        report, findings = await asyncio.to_thread(conclude, basics, learned)
        async with self._units(org_id) as unit:
            await unit.store.save_report(dataset_id, report, findings, excerpts(data, findings))

    async def give_up(self, org_id: UUID, dataset_id: UUID) -> None:
        await self._fail(org_id, dataset_id, "The app failed while checking this dataset.")

    async def get(self, org_id: UUID, dataset_id: UUID) -> CheckedDataset:
        async with self._units(org_id) as unit:
            dataset = await unit.store.get(dataset_id)
        if dataset is None:
            raise NotFound(NOT_FOUND)
        return dataset

    async def list(self, org_id: UUID, before: UUID | None, limit: int) -> list[DatasetInfo]:
        async with self._units(org_id) as unit:
            return await unit.store.list(before, limit)

    async def delete(self, org_id: UUID, dataset_id: UUID) -> None:
        async with self._units(org_id) as unit:
            if not await unit.store.delete(dataset_id):
                raise NotFound(NOT_FOUND)

    async def _fail(self, org_id: UUID, dataset_id: UUID, error: str) -> None:
        async with self._units(org_id) as unit:
            await unit.store.save_failure(dataset_id, error)
