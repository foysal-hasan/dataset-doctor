"""The background job that asks the AI for a second opinion on one suspect label."""

from __future__ import annotations

import asyncio
from uuid import UUID

from foundation.application.ports import LanguageModel
from foundation.domain.errors import Conflict, InvalidInput, LimitReached, NotFound, Unavailable
from products.dataset_doctor.domain.data import parse
from products.dataset_doctor.domain.datasets import OpinionStatus, SavedFinding, Upload
from products.dataset_doctor.domain.findings import Kind
from products.dataset_doctor.domain.opinion import INSTRUCTIONS, MAX_TEXT, Opinion, build_prompt, verify

from .ports import DatasetUnits
from .reviewing import NO_FINDING

PRODUCT = "dataset-doctor"
OPINION_JOB = "dataset_doctor.opinion"


class Opinions:
    def __init__(self, units: DatasetUnits, model: LanguageModel):
        self._units, self._model = units, model

    async def start(self, org_id: UUID, dataset_id: UUID, finding_id: UUID) -> SavedFinding:
        async with self._units(org_id) as unit:
            finding = await unit.store.finding(dataset_id, finding_id)
            if finding is None:
                raise NotFound(NO_FINDING)
            if finding.kind is not Kind.LABEL_ERROR:
                raise InvalidInput("The AI gives an opinion on suspect labels only.")
            run = await unit.store.start_opinion(finding_id)
            if run is None:
                raise Conflict("The AI is looking at this text already.")
            payload = {"dataset_id": str(dataset_id), "finding_id": str(finding_id), "run": run}
            await unit.jobs.add(OPINION_JOB, payload, org_id)
            started = await unit.store.finding(dataset_id, finding_id)
        if started is None:
            raise NotFound(NO_FINDING)
        return started

    async def give(self, org_id: UUID, dataset_id: UUID, finding_id: UUID, run: int) -> None:
        async with self._units(org_id) as unit:
            finding = await unit.store.finding(dataset_id, finding_id)
            dataset, upload = await unit.store.get(dataset_id), await unit.store.upload(dataset_id)
            plan = await unit.store.plan()
        if finding is None or finding.opinion_status is not OpinionStatus.WORKING or finding.opinion_run != run:
            return
        if dataset is None or dataset.report is None or upload is None:
            return
        text, labels = await asyncio.to_thread(_text, upload, finding.rows[0]), dataset.report.labels
        if len(text) > MAX_TEXT:
            await self._fail(org_id, finding_id, run, f"This text is longer than {MAX_TEXT:,} characters.")
            return
        try:
            opinion = await self._model.structured(
                org_id=org_id, plan=plan, product=PRODUCT, system=INSTRUCTIONS, prompt=build_prompt(text, labels),
                schema=Opinion,
            )
        except (LimitReached, Unavailable) as e:
            await self._fail(org_id, finding_id, run, e.message)
            return
        checked = verify(opinion, text, finding.current, finding.suggested, labels)
        async with self._units(org_id) as unit:
            await unit.store.save_opinion(finding_id, run, checked)

    async def give_up(self, org_id: UUID, finding_id: UUID, run: int) -> None:
        await self._fail(org_id, finding_id, run, "The app failed while asking the AI.")

    async def _fail(self, org_id: UUID, finding_id: UUID, run: int, error: str) -> None:
        async with self._units(org_id) as unit:
            await unit.store.save_opinion_failure(finding_id, run, error)


def _text(upload: Upload, row: int) -> str:
    data = parse(upload.content, upload.form, upload.columns)
    return data.values(data.columns.text)[row]
