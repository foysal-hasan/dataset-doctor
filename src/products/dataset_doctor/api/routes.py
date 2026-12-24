"""HTTP routes. They translate between JSON and the use cases, and nothing else."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, Response, UploadFile

from foundation.api.dependencies import PrincipalDep
from foundation.domain.files import decode_text
from products.dataset_doctor.application.checking import Checking
from products.dataset_doctor.application.opinions import Opinions
from products.dataset_doctor.application.reviewing import Reviewing
from products.dataset_doctor.domain.data import Columns, Format
from products.dataset_doctor.domain.datasets import Upload
from products.dataset_doctor.domain.findings import Kind

from .schemas import (
    ColumnName,
    DatasetInfoOut,
    DatasetOut,
    DecisionIn,
    FindingOut,
    KindDecisionIn,
    PreviewOut,
)

Limit = Annotated[int, Query(ge=1, le=100)]
Before = Annotated[UUID | None, Query(description="Return datasets older than this id")]
After = Annotated[UUID | None, Query(description="Return the findings that follow this id")]
MEDIA = {Format.CSV: "text/csv", Format.JSONL: "application/x-ndjson"}


def build_router(checking: Checking, reviewing: Reviewing, opinions: Opinions, sample: Upload) -> APIRouter:
    router = APIRouter(tags=["Dataset doctor"])

    @router.post("/datasets", status_code=202)
    async def add_dataset(
        file: Annotated[UploadFile, File()], who: PrincipalDep,
        text: Annotated[ColumnName, Form()] = "text", label: Annotated[ColumnName, Form()] = "label",
        split: Annotated[ColumnName, Form(description="Without it, a column named split is used")] = "",
        threshold: Annotated[float, Form(ge=0.5, le=0.99, description="Similarity of near duplicates")] = 0.9,
    ) -> DatasetOut:
        """A CSV or JSONL file with one labelled text in each row, up to 5 MB and 20,000 rows. It is checked in the
        background: read the dataset until its status is no longer `checking`."""
        name = (file.filename or "data.csv")[-200:]
        columns = Columns(text, label, split or None)
        upload = Upload(name, Format.of(name), decode_text(await file.read()), columns, threshold)
        return DatasetOut.model_validate(await checking.add(who.org_id, upload, who.actor))

    @router.post("/datasets/sample", status_code=202)
    async def add_sample(who: PrincipalDep) -> DatasetOut:
        """Invented support tickets with mistakes in them, to try the product with."""
        return DatasetOut.model_validate(await checking.add(who.org_id, sample, who.actor))

    @router.get("/datasets")
    async def list_datasets(who: PrincipalDep, before: Before = None, limit: Limit = 50) -> list[DatasetInfoOut]:
        """The newest first. Continue with `before` and the last id."""
        return [DatasetInfoOut.model_validate(d) for d in await checking.list(who.org_id, before, limit)]

    @router.get("/datasets/{dataset_id}")
    async def get_dataset(dataset_id: UUID, who: PrincipalDep) -> DatasetOut:
        """The status, the report, and how many findings of each kind there are and are accepted."""
        return DatasetOut.model_validate(await checking.get(who.org_id, dataset_id))

    @router.delete("/datasets/{dataset_id}", status_code=204)
    async def delete_dataset(dataset_id: UUID, who: PrincipalDep) -> None:
        """Deletes the uploaded rows and all findings."""
        await checking.delete(who.org_id, dataset_id)

    @router.get("/datasets/{dataset_id}/findings")
    async def list_findings(
        dataset_id: UUID, who: PrincipalDep, kind: Kind | None = None, after: After = None, limit: Limit = 50
    ) -> list[FindingOut]:
        """The findings of one kind or of all kinds, each with its rows, its fix and the start of its texts."""
        found = await reviewing.findings(who.org_id, dataset_id, kind, after, limit)
        return [FindingOut.model_validate(f) for f in found]

    @router.get("/datasets/{dataset_id}/findings/{finding_id}")
    async def get_finding(dataset_id: UUID, finding_id: UUID, who: PrincipalDep) -> FindingOut:
        """One finding, with its newest `revision` and its AI opinion if there is one."""
        return FindingOut.model_validate(await reviewing.finding(who.org_id, dataset_id, finding_id))

    @router.put("/datasets/{dataset_id}/findings/{finding_id}")
    async def decide(dataset_id: UUID, finding_id: UUID, body: DecisionIn, who: PrincipalDep) -> FindingOut:
        """Accept or reject the fix. Your data only changes in the file that you download."""
        return FindingOut.model_validate(
            await reviewing.decide(who.org_id, dataset_id, finding_id, body.accepted, body.revision, who.actor)
        )

    @router.put("/datasets/{dataset_id}/kinds/{kind}", status_code=204)
    async def decide_kind(dataset_id: UUID, kind: Kind, body: KindDecisionIn, who: PrincipalDep) -> None:
        """Accept or reject every fix of one kind."""
        await reviewing.decide_kind(who.org_id, dataset_id, kind, body.accepted, who.actor)

    @router.post("/datasets/{dataset_id}/findings/{finding_id}/opinion", status_code=202)
    async def ask_opinion(dataset_id: UUID, finding_id: UUID, who: PrincipalDep) -> FindingOut:
        """Sends the text and the list of labels to the AI, without the current label. Read the finding until
        `opinion_status` is no longer `working`. An opinion never changes data."""
        return FindingOut.model_validate(await opinions.start(who.org_id, dataset_id, finding_id))

    @router.get("/datasets/{dataset_id}/preview")
    async def preview(dataset_id: UUID, who: PrincipalDep) -> PreviewOut:
        """What the accepted fixes change."""
        return PreviewOut.model_validate(await reviewing.preview(who.org_id, dataset_id))

    @router.get("/datasets/{dataset_id}/cleaned", response_class=Response)
    async def download_cleaned(dataset_id: UUID, who: PrincipalDep) -> Response:
        """The data with the accepted fixes, in the format of the upload. All other cells are unchanged, so a text
        that starts like a formula can run in a spreadsheet."""
        form, content = await reviewing.cleaned(who.org_id, dataset_id)
        return _file(content, f"cleaned.{form}", MEDIA[form])

    @router.get("/datasets/{dataset_id}/changes.csv", response_class=Response)
    async def download_changes(dataset_id: UUID, who: PrincipalDep) -> Response:
        """Every row that the accepted fixes delete or relabel, and why."""
        return _file(await reviewing.changes(who.org_id, dataset_id), "changes.csv", MEDIA[Format.CSV])

    return router


def _file(content: str, name: str, media: str) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(content, media_type=f"{media}; charset=utf-8", headers=headers)
