import asyncio
import json
from typing import Any

import httpx
import pytest

from foundation.domain.errors import Unavailable
from foundation.domain.plans import PLANS
from foundation.infrastructure.jobs import MAX_ATTEMPTS
from tests.conftest import World

pytestmark = [pytest.mark.anyio, pytest.mark.integration]
BASE = "/api/v1/dataset-doctor"
SMALL = b"text,label\nHello,a\nhello!,a\n-5 degrees,b\n=1+1,=c\n=1+1,=c\n"


async def upload(client: httpx.AsyncClient, data: bytes = SMALL, name: str = "a.csv", **form: str) -> httpx.Response:
    return await client.post(f"{BASE}/datasets", files={"file": (name, data)}, data=form)


async def sample(world: World, client: httpx.AsyncClient) -> str:
    response = await client.post(f"{BASE}/datasets/sample")
    assert response.status_code == 202 and response.json()["status"] == "checking", response.text
    await world.work()
    return f"{BASE}/datasets/{response.json()['id']}"


async def suspect(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    return (await client.get(f"{url}/findings?kind=label_error")).json()[0]


async def test_from_upload_to_cleaned_file(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = await sample(world, client)
    data = (await client.get(url)).json()
    assert (data["status"], data["rows"], data["created_by"]) == ("ready", 316, "sam@example.com")
    counts = {k["kind"]: (k["findings"], k["fixable"], k["accepted"]) for k in data["kinds"]}
    assert counts["duplicate"] == (6, 6, 6) and counts["near_duplicate"] == (17, 17, 0)
    assert counts["imbalance"] == (1, 0, 0)
    assert (await client.get(f"{url}/preview")).json() == {"before": 316, "after": 304, "relabelled": 4}
    found = await suspect(client, url)
    assert not found["accepted"] and found["excerpts"][0]["row"] == found["rows"][0]
    decision = {"accepted": True, "revision": 0}
    done = (await client.put(f"{url}/findings/{found['id']}", json=decision)).json()
    assert done["accepted"] and done["decided_by"] == "sam@example.com"
    assert (await client.get(f"{url}/preview")).json()["relabelled"] == 5
    file = await client.get(f"{url}/cleaned")
    assert file.text.startswith("text,label,split\n") and len(file.text.splitlines()) == 305
    assert "Billing" not in file.text and 'filename="cleaned.csv"' in file.headers["content-disposition"]
    assert "label_error" in (await client.get(f"{url}/changes.csv")).text
    assert (await client.delete(url)).status_code == 204 and (await client.get(url)).status_code == 404


async def test_all_fixes_of_a_kind(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = await sample(world, client)
    assert (await client.put(f"{url}/kinds/near_duplicate", json={"accepted": True})).status_code == 204
    assert (await client.put(f"{url}/kinds/imbalance", json={"accepted": True})).status_code == 204
    kinds = {k["kind"]: k["accepted"] for k in (await client.get(url)).json()["kinds"]}
    assert (kinds["near_duplicate"], kinds["imbalance"]) == (17, 0)
    note = (await client.get(f"{url}/findings?kind=imbalance")).json()[0]
    decision = {"accepted": True, "revision": 0}
    assert (await client.put(f"{url}/findings/{note['id']}", json=decision)).status_code == 422


async def test_cleaned_data_is_exact_and_the_change_log_is_safe(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = f"{BASE}/datasets/{(await upload(client)).json()['id']}"
    assert (await client.get(f"{url}/cleaned")).status_code == 409  # It is still being checked.
    await world.work()
    assert (await client.get(f"{url}/cleaned")).text == "text,label\nHello,a\n-5 degrees,b\n=1+1,=c\n"
    assert "4,drop,duplicate,'=c,\n" in (await client.get(f"{url}/changes.csv")).text
    lines = b'{"text": "x", "label": 1}\n{"text": "X", "label": 1}\n'
    url = f"{BASE}/datasets/{(await upload(client, lines, 'a.jsonl')).json()['id']}"
    await world.work()
    assert json.loads((await client.get(f"{url}/cleaned")).text) == {"text": "x", "label": 1}


async def test_opinions_are_checked_and_change_no_data(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = await sample(world, client)
    found = await suspect(client, url)
    one, text = f"{url}/findings/{found['id']}", found["excerpts"][0]["text"]
    label = found["relabel"][str(found["rows"][0])]
    answers = [
        (None, "failed", "not switched on"), (Unavailable("The AI service is busy."), "failed", "busy"),
        ({"label": label, "quote": "words that are not there", "reason": "r"}, "ready", "rejected"),
        ({"label": label, "quote": text, "reason": "r"}, "ready", "agrees with the suggestion"),
    ]
    for answer, status, message in answers:
        world.model.answers = [answer] if answer else []
        started = await asyncio.gather(*(client.post(f"{one}/opinion") for _ in range(3)))
        assert sorted(r.status_code for r in started) == [202, 409, 409]
        await world.work()
        after = (await client.get(one)).json()
        assert after["opinion_status"] == status and message in str(after["opinion_error"]) + str(after["opinion"])
    assert text in world.model.prompts[0] and not after["accepted"]
    other = (await client.get(f"{url}/findings?kind=duplicate")).json()[0]
    assert (await client.post(f"{url}/findings/{other['id']}/opinion")).status_code == 422


async def test_two_people_cannot_overwrite_each_others_decision(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = await sample(world, client)
    one = f"{url}/findings/{(await suspect(client, url))['id']}"
    answers = await asyncio.gather(
        *(client.put(one, json={"accepted": choice, "revision": 0}) for choice in (True, False, True))
    )
    assert sorted(r.status_code for r in answers) == [200, 409, 409]


async def test_unusable_uploads(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    for data in (b"\xff\xfe\x00", b"", b"x\n1\n", b"text,label\na\x00,b\n"):
        assert (await upload(client, data)).status_code == 422
    assert "The file has: x" in (await upload(client, b"x\n1\n")).json()["message"]
    for form in ({"threshold": "1"}, {"threshold": "nan"}, {"text": "nope"}, {"text": "x" * 201}):
        assert (await upload(client, **form)).status_code == 422
    wrong = await upload(client, b"text,label\n" + b"\n".join(b"t,%d" % i for i in range(499)), text="text")
    assert wrong.status_code == 202
    await world.work()
    assert (await client.get(f"{BASE}/datasets/{wrong.json()['id']}")).json()["status"] == "ready"


async def test_a_wrong_label_column_gives_its_rows_back(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    client = await world.sign_up("sam@example.com")
    monkeypatch.setitem(PLANS, "free", PLANS["team"])
    rows = b"text,label\n" + b"\n".join(b"t,%d" % i for i in range(501))
    url = f"{BASE}/datasets/{(await upload(client, rows)).json()['id']}"
    await world.work()
    data = (await client.get(url)).json()
    assert (data["status"], data["rows"]) == ("failed", 0) and "label column" in data["error"]
    assert (await client.get(f"{url}/preview")).status_code == 409


async def test_customers_cannot_reach_each_other(world: World) -> None:
    ann, bob = await world.sign_up("ann@example.com"), await world.sign_up("bob@example.com")
    url, bobs = await sample(world, ann), await sample(world, bob)
    found = (await suspect(ann, url))["id"]
    decision = {"accepted": True, "revision": 0}
    attempts = [
        bob.get(url), bob.delete(url), bob.get(f"{url}/findings"), bob.get(f"{url}/findings/{found}"),
        bob.put(f"{url}/findings/{found}", json=decision), bob.post(f"{url}/findings/{found}/opinion"),
        bob.put(f"{url}/kinds/duplicate", json={"accepted": False}), bob.get(f"{url}/preview"),
        bob.get(f"{url}/cleaned"), bob.get(f"{url}/changes.csv"),
        bob.get(f"{bobs}/findings/{found}"), bob.put(f"{bobs}/findings/{found}", json=decision),
    ]
    assert [r.status_code for r in await asyncio.gather(*attempts)] == [404] * len(attempts)
    assert len((await bob.get(f"{BASE}/datasets")).json()) == 1


async def test_the_database_itself_separates_customers(world: World) -> None:
    await sample(world, await world.sign_up("sam@example.com"))
    async with world.services.database.transaction() as db:
        org = (await (await db.execute("SELECT id FROM organizations")).fetchone())["id"]
    for scope, visible in ((None, False), (org, True)):
        async with world.services.database.transaction(scope) as db:
            for table in ("dataset_doctor_datasets", "dataset_doctor_findings"):
                row = await (await db.execute(f"SELECT count(*) AS n FROM {table}")).fetchone()
                assert (row["n"] > 0) is visible


async def test_paging_and_limits(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    client = await world.sign_up("sam@example.com")
    answers = await asyncio.gather(*(upload(client) for _ in range(4)))
    assert sorted(r.status_code for r in answers) == [202, 202, 409, 409]  # Two are checked at a time.
    await world.work()
    monkeypatch.setitem(PLANS, "free", PLANS["free"].__class__(**{**vars(PLANS["free"]), "storage_items": 19}))
    answers = await asyncio.gather(*(upload(client) for _ in range(2)))
    assert sorted(r.status_code for r in answers) == [202, 402]
    await world.work()
    first = (await client.get(f"{BASE}/datasets?limit=2")).json()
    rest = (await client.get(f"{BASE}/datasets?limit=2&before={first[-1]['id']}")).json()
    assert len({d["id"] for d in first + rest}) == 3 and len(rest) == 1
    url = f"{BASE}/datasets/{first[0]['id']}/findings?limit=1"
    one = (await client.get(url)).json()
    two = (await client.get(f"{url}&after={one[0]['id']}")).json()
    assert one[0]["id"] < two[0]["id"]


async def test_a_stale_job_changes_nothing_and_a_failing_one_is_reported(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    url = await sample(world, client)
    found = await suspect(client, url)
    one = f"{url}/findings/{found['id']}"
    world.model.answers = [RuntimeError("bug")] * MAX_ATTEMPTS
    await client.post(f"{one}/opinion")
    for _ in range(MAX_ATTEMPTS):
        assert await world.worker.run_one()
        async with world.services.database.transaction() as db:
            await db.execute("UPDATE jobs SET run_at = now() WHERE failed_at IS NULL")
    after = (await client.get(one)).json()
    assert after["opinion_status"] == "failed" and "app failed" in after["opinion_error"]
    world.model.answers = [{"label": "unclear", "quote": "", "reason": "r"}]
    async with world.services.database.transaction() as db:
        await db.execute("UPDATE jobs SET failed_at = NULL, run_at = now(), attempts = 0")
    await world.work()
    assert (await client.get(one)).json()["opinion"] is None and len(world.model.prompts) == MAX_ATTEMPTS
