"""Local JSONL store: latest-row selection, mixed timestamps, and cache invalidation."""
from __future__ import annotations

import asyncio
import json

from lethe.models import Fact, iso
from lethe.store.local import LocalStore


def _fact(**overrides) -> Fact:
    data = dict(
        fact_id="abc123",
        run_id="store",
        unit_id="U01",
        subject="listing:1",
        predicate="asking_price",
        value="1000",
        observed_at=iso(),
        confidence=0.8,
        ttl_seconds=7 * 86400,
        generation="working",
        status="active",
        ts="2026-06-01 10:00:00.000",
    )
    data.update(overrides)
    return Fact(**data)


def _write_rows(store: LocalStore, rows: list[dict]) -> None:
    with store.facts_path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_row_without_fact_id_is_kept(tmp_path):
    store = LocalStore(tmp_path / "state")
    row = _fact().model_dump()
    row.pop("fact_id")
    _write_rows(store, [row])
    latest = store._latest_facts("store")
    expected_id = Fact.make_id("listing:1", "asking_price")
    assert expected_id in latest
    assert latest[expected_id].value == "1000"
    assert latest[expected_id].fact_id == expected_id


def test_mixed_timestamp_formats_keep_newest(tmp_path):
    store = LocalStore(tmp_path / "state")
    older = _fact(value="1000", ts="2026-06-01 10:00:00").model_dump()
    middle = _fact(value="1100", ts="2026-06-01 10:00:00.500").model_dump()
    newest = _fact(value="1200", ts="2026-06-01T06:00:01-04:00").model_dump()
    _write_rows(store, [older, newest, middle])
    latest = store._latest_facts("store")
    assert latest["abc123"].value == "1200"
    facts = asyncio.run(store.active_facts("store"))
    assert len(facts) == 1
    assert facts[0].value == "1200"


def test_cache_invalidates_after_append_facts(tmp_path):
    store = LocalStore(tmp_path / "state")

    async def go():
        await store.append_facts([_fact(value="1000")])
        first = await store.active_facts("store")
        assert [f.value for f in first] == ["1000"]
        await store.append_facts([_fact(value="2000", ts="2026-06-01 11:00:00.000")])
        second = await store.active_facts("store")
        assert [f.value for f in second] == ["2000"]

    asyncio.run(go())


def test_cache_invalidates_after_external_file_change(tmp_path):
    store = LocalStore(tmp_path / "state")

    async def go():
        await store.append_facts([_fact(value="1000")])
        first = await store.active_facts("store")
        assert [f.value for f in first] == ["1000"]
        _write_rows(store, [_fact(value="3000", ts="2026-06-01 12:00:00.000").model_dump()])
        second = await store.active_facts("store")
        assert [f.value for f in second] == ["3000"]

    asyncio.run(go())
