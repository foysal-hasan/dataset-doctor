"""Connects the parts of the dataset doctor and hands them to the service."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from foundation.infrastructure.jobs import Job
from foundation.services import ProductModule, Services

from .api.routes import build_router
from .application.checking import CHECK_JOB, Checking
from .application.opinions import OPINION_JOB, PRODUCT, Opinions
from .application.reviewing import Reviewing
from .domain.data import Columns, Format
from .domain.datasets import Upload
from .infrastructure.learner import ChildProcessLearner
from .infrastructure.store import PostgresDatasetUnits

SAMPLE = Path(__file__).parent / "data" / "tickets.csv"


def load_sample() -> Upload:
    content = SAMPLE.read_text(encoding="utf-8")
    return Upload("Example tickets.csv", Format.CSV, content, Columns("text", "label", "split"), 0.9)


def create(services: Services) -> ProductModule:
    units = PostgresDatasetUnits(services.database)
    checking, opinions = Checking(units, ChildProcessLearner()), Opinions(units, services.model)

    async def check(job: Job) -> None:
        await checking.check(_org(job), UUID(job.payload["dataset_id"]))

    async def check_failed(job: Job) -> None:
        await checking.give_up(_org(job), UUID(job.payload["dataset_id"]))

    async def opinion(job: Job) -> None:
        dataset_id, finding_id = UUID(job.payload["dataset_id"]), UUID(job.payload["finding_id"])
        await opinions.give(_org(job), dataset_id, finding_id, job.payload["run"])

    async def opinion_failed(job: Job) -> None:
        await opinions.give_up(_org(job), UUID(job.payload["finding_id"]), job.payload["run"])

    return ProductModule(
        slug=PRODUCT,
        name="Dataset doctor",
        summary="Find duplicates, leaks between splits and wrong labels in your training data, and fix them.",
        router=build_router(checking, Reviewing(units), opinions, load_sample()),
        jobs={CHECK_JOB: check, OPINION_JOB: opinion},
        failed_jobs={CHECK_JOB: check_failed, OPINION_JOB: opinion_failed},
    )


def _org(job: Job) -> UUID:
    if job.org_id is None:
        raise ValueError(f"{job.kind} needs an organization")
    return job.org_id
