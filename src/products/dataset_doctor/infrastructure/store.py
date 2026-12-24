"""Datasets in Postgres. Every query names the organization, and row-level security enforces it again."""

from __future__ import annotations

import builtins
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from uuid import UUID

from psycopg.types.json import Jsonb

from foundation.infrastructure.database import Database, Row
from foundation.infrastructure.jobs import PostgresJobs
from foundation.infrastructure.organization_store import OrganizationStore
from products.dataset_doctor.domain.data import Columns, Format
from products.dataset_doctor.domain.datasets import (
    CheckedDataset,
    DatasetInfo,
    Excerpt,
    KindCount,
    OpinionStatus,
    SavedFinding,
    Status,
    Upload,
)
from products.dataset_doctor.domain.findings import Finding, Kind, Report
from products.dataset_doctor.domain.fixes import Fix
from products.dataset_doctor.domain.opinion import CheckedOpinion

INFO = "id, name, status, rows, created_by, created_at"
DETAILS = "form, text_column, label_column, split_column, threshold, error, report"
FINDING = """id, kind, message, rows, dropped, relabel, current_label, suggested, excerpts, accepted, revision,
    decided_by, opinion_status, opinion_run, opinion, opinion_error"""
FIXABLE = "(cardinality(dropped) > 0 OR relabel <> '{}')"


class PostgresDatasets(OrganizationStore):
    async def lock(self) -> None:
        await self._one("SELECT pg_advisory_xact_lock(hashtextextended('dataset_doctor:' || %(org)s::text, 0))")

    async def usage(self) -> tuple[int, int]:
        row = await self._one(
            """SELECT coalesce(sum(rows), 0)::int AS stored, count(*) FILTER (WHERE status = 'checking') AS checking
               FROM dataset_doctor_datasets WHERE org_id = %(org)s"""
        )
        return (row["stored"], row["checking"]) if row else (0, 0)

    async def add(self, upload: Upload, rows: int, actor: str) -> UUID:
        columns = upload.columns
        row = await self._one(
            """INSERT INTO dataset_doctor_datasets
                 (org_id, name, form, content, text_column, label_column, split_column, threshold, rows, created_by)
               VALUES (%(org)s, %(name)s, %(form)s, %(content)s, %(text)s, %(label)s, %(split)s, %(threshold)s,
                       %(rows)s, %(actor)s) RETURNING id""",
            name=upload.name, form=upload.form.value, content=upload.content, text=columns.text, label=columns.label,
            split=columns.split, threshold=upload.threshold, rows=rows, actor=actor,
        )
        assert row is not None  # noqa: S101
        return row["id"]

    async def get(self, dataset_id: UUID) -> CheckedDataset | None:
        row = await self._one(
            f"""SELECT {INFO}, {DETAILS} FROM dataset_doctor_datasets
                WHERE org_id = %(org)s AND id = %(id)s""",  # noqa: S608
            id=dataset_id,
        )
        if row is None:
            return None
        kinds = await self._all(
            f"""SELECT kind, count(*) AS findings, count(*) FILTER (WHERE {FIXABLE}) AS fixable,
                       count(*) FILTER (WHERE accepted) AS accepted
                FROM dataset_doctor_findings WHERE org_id = %(org)s AND dataset_id = %(id)s
                GROUP BY kind""",  # noqa: S608
            id=dataset_id,
        )
        found = [KindCount(Kind(k["kind"]), k["findings"], k["fixable"], k["accepted"]) for k in kinds]
        return CheckedDataset(
            **vars(_info(row)), form=Format(row["form"]), columns=_columns(row), threshold=row["threshold"],
            error=row["error"], report=Report.model_validate(row["report"]) if row["report"] else None,
            kinds=sorted(found, key=lambda k: list(Kind).index(k.kind)),
        )

    async def list(self, before: UUID | None, limit: int) -> builtins.list[DatasetInfo]:
        older = " AND id < %(before)s" if before else ""
        rows = await self._all(
            f"""SELECT {INFO} FROM dataset_doctor_datasets WHERE org_id = %(org)s{older}
                ORDER BY id DESC LIMIT %(limit)s""",  # noqa: S608
            before=before, limit=limit,
        )
        return [_info(r) for r in rows]

    async def delete(self, dataset_id: UUID) -> bool:
        return await self._changed(
            "DELETE FROM dataset_doctor_datasets WHERE org_id = %(org)s AND id = %(id)s", id=dataset_id
        )

    async def upload(self, dataset_id: UUID) -> Upload | None:
        row = await self._one(
            """SELECT name, form, content, text_column, label_column, split_column, threshold
               FROM dataset_doctor_datasets WHERE org_id = %(org)s AND id = %(id)s AND content IS NOT NULL""",
            id=dataset_id,
        )
        if row is None:
            return None
        return Upload(row["name"], Format(row["form"]), row["content"], _columns(row), row["threshold"])

    async def save_report(
        self, dataset_id: UUID, report: Report, findings: Sequence[Finding], excerpts: Sequence[Sequence[Excerpt]]
    ) -> bool:
        saved = await self._changed(
            """UPDATE dataset_doctor_datasets SET status = 'ready', report = %(report)s
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'checking'""",
            id=dataset_id, report=Jsonb(report.model_dump(mode="json")),
        )
        if saved:
            async with self._db.cursor() as cursor:
                await cursor.executemany(
                    """INSERT INTO dataset_doctor_findings (org_id, dataset_id, kind, message, rows, dropped, relabel,
                         current_label, suggested, excerpts, accepted)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (self._org, dataset_id, f.kind.value, f.message, f.rows, f.drop, _relabel(f.relabel),
                         f.current, f.suggested, Jsonb([asdict(e) for e in shown]), f.safe)
                        for f, shown in zip(findings, excerpts, strict=True)
                    ],
                )
        return saved

    async def save_failure(self, dataset_id: UUID, error: str) -> bool:
        return await self._changed(
            """UPDATE dataset_doctor_datasets SET status = 'failed', content = NULL, rows = 0, error = %(error)s
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'checking'""",
            id=dataset_id, error=error,
        )

    # Findings

    async def findings(
        self, dataset_id: UUID, kind: Kind | None, after: UUID | None, limit: int
    ) -> builtins.list[SavedFinding]:
        filters = (" AND kind = %(kind)s" if kind else "") + (" AND id > %(after)s" if after else "")
        rows = await self._all(
            f"""SELECT {FINDING} FROM dataset_doctor_findings
                WHERE org_id = %(org)s AND dataset_id = %(dataset)s{filters} ORDER BY id LIMIT %(limit)s""",  # noqa: S608
            dataset=dataset_id, kind=kind.value if kind else None, after=after, limit=limit,
        )
        return [_finding(r) for r in rows]

    async def finding(self, dataset_id: UUID, finding_id: UUID) -> SavedFinding | None:
        row = await self._one(
            f"""SELECT {FINDING} FROM dataset_doctor_findings
                WHERE org_id = %(org)s AND dataset_id = %(dataset)s AND id = %(id)s""",  # noqa: S608
            dataset=dataset_id, id=finding_id,
        )
        return _finding(row) if row else None

    async def accepted_fixes(self, dataset_id: UUID) -> builtins.list[Fix]:
        rows = await self._all(
            """SELECT kind, dropped, relabel FROM dataset_doctor_findings
               WHERE org_id = %(org)s AND dataset_id = %(dataset)s AND accepted ORDER BY id""",
            dataset=dataset_id,
        )
        return [Fix(Kind(r["kind"]), r["dropped"], _numbers(r["relabel"])) for r in rows]

    async def decide(self, finding_id: UUID, accepted: bool, revision: int, actor: str) -> bool:
        return await self._changed(
            """UPDATE dataset_doctor_findings SET accepted = %(accepted)s, revision = revision + 1,
               decided_by = %(actor)s WHERE org_id = %(org)s AND id = %(id)s AND revision = %(revision)s""",
            id=finding_id, accepted=accepted, revision=revision, actor=actor,
        )

    async def decide_kind(self, dataset_id: UUID, kind: Kind, accepted: bool, actor: str) -> None:
        await self._changed(
            f"""UPDATE dataset_doctor_findings SET accepted = %(accepted)s, revision = revision + 1,
                decided_by = %(actor)s WHERE org_id = %(org)s AND dataset_id = %(dataset)s AND kind = %(kind)s
                AND accepted <> %(accepted)s AND {FIXABLE}""",  # noqa: S608
            dataset=dataset_id, kind=kind.value, accepted=accepted, actor=actor,
        )

    # Second opinions

    async def start_opinion(self, finding_id: UUID) -> int | None:
        row = await self._one(
            """UPDATE dataset_doctor_findings SET opinion_status = 'working', opinion_run = opinion_run + 1,
               opinion_error = NULL WHERE org_id = %(org)s AND id = %(id)s AND opinion_status <> 'working'
               RETURNING opinion_run""",
            id=finding_id,
        )
        return row["opinion_run"] if row else None

    async def save_opinion(self, finding_id: UUID, run: int, opinion: CheckedOpinion) -> bool:
        return await self._changed(
            """UPDATE dataset_doctor_findings SET opinion_status = 'ready', opinion = %(opinion)s
               WHERE org_id = %(org)s AND id = %(id)s AND opinion_run = %(run)s AND opinion_status = 'working'""",
            id=finding_id, run=run, opinion=Jsonb(opinion.model_dump(mode="json")),
        )

    async def save_opinion_failure(self, finding_id: UUID, run: int, error: str) -> bool:
        return await self._changed(
            """UPDATE dataset_doctor_findings SET opinion_status = 'failed', opinion_error = %(error)s
               WHERE org_id = %(org)s AND id = %(id)s AND opinion_run = %(run)s AND opinion_status = 'working'""",
            id=finding_id, run=run, error=error,
        )


def _info(row: Row) -> DatasetInfo:
    return DatasetInfo(
        row["id"], row["name"], Status(row["status"]), row["rows"], row["created_by"], row["created_at"]
    )


def _columns(row: Row) -> Columns:
    return Columns(row["text_column"], row["label_column"], row["split_column"])


def _relabel(relabel: Mapping[int, str]) -> Jsonb:
    return Jsonb({str(row): label for row, label in relabel.items()})


def _numbers(relabel: Mapping[str, str]) -> dict[int, str]:
    """JSON keys are text."""
    return {int(row): label for row, label in relabel.items()}


def _finding(row: Row) -> SavedFinding:
    return SavedFinding(
        id=row["id"], kind=Kind(row["kind"]), message=row["message"], rows=row["rows"], drop=row["dropped"],
        relabel=_numbers(row["relabel"]), current=row["current_label"], suggested=row["suggested"],
        excerpts=[Excerpt(**e) for e in row["excerpts"]], accepted=row["accepted"], revision=row["revision"],
        decided_by=row["decided_by"], opinion_status=OpinionStatus(row["opinion_status"]),
        opinion_run=row["opinion_run"],
        opinion=CheckedOpinion.model_validate(row["opinion"]) if row["opinion"] else None,
        opinion_error=row["opinion_error"],
    )


@dataclass(frozen=True)
class DatasetSession:
    store: PostgresDatasets
    jobs: PostgresJobs


class PostgresDatasetUnits:
    def __init__(self, database: Database):
        self._database = database

    @asynccontextmanager
    async def __call__(self, org_id: UUID) -> AsyncIterator[DatasetSession]:
        async with self._database.transaction(org_id) as connection:
            yield DatasetSession(PostgresDatasets(connection, org_id), PostgresJobs(connection))
