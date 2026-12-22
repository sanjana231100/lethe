"""Conflicting and stale memory updates: price supersede, sold cascade, eviction, expiry."""
from __future__ import annotations

import asyncio
from datetime import timedelta

from lethe.llm.mock import MockLLM
from lethe.memory.librarian import Librarian
from lethe.models import Fact, FindingCard, Listing, iso, now
from lethe.runtime.events import EventLog
from lethe.store.local import LocalStore


def _rt(tmp_path, run_id="mem"):
    store = LocalStore(tmp_path / "state")
    log = EventLog(store, run_id, quiet=True)
    lib = Librarian(MockLLM("mock", 6000), store, log, run_id, {"price_ttl_seconds": 7200, "existence_ttl_seconds": 21600})
    return store, log, lib


def _card(price=109995.0, status="for_sale", url="https://www.rvtrader.com/listing/1", src="rvtrader.com", at=None):
    return FindingCard(
        unit_id="U01", strategy="broad", query="q", created_at=at or iso(),
        comps=[Listing(listing_id="rvtrader-1", title="2022 Winnebago Solis 59P", year=2022, make="Winnebago",
                       model="Solis", price=price, mileage=20000, location="Reno, NV", url=url, source=src, status=status)],
    )


def test_later_price_replaces_stale_asking_price(tmp_path):
    async def go():
        store, _, lib = _rt(tmp_path)
        await lib.ingest(_card(price=109995), [])
        facts = await store.active_facts("mem")
        await lib.ingest(_card(price=106995), facts)
        facts = await store.active_facts("mem")
        prices = [f for f in facts if f.predicate == "asking_price"]
        assert len(prices) == 1
        assert prices[0].value == "106995"
        # a second drop still leaves one active price, the newest value
        await lib.ingest(_card(price=104500), facts)
        facts = await store.active_facts("mem")
        prices = [f for f in facts if f.predicate == "asking_price"]
        assert len(prices) == 1 and prices[0].value == "104500"
        superseded = [r for r in store._events("mem") if r["event_type"] == "fact_superseded"]
        assert len(superseded) == 2

    asyncio.run(go())


def test_sold_status_contradicts_price_after_supersede(tmp_path):
    async def go():
        store, _, lib = _rt(tmp_path)
        await lib.ingest(_card(price=109995), [])
        facts = await store.active_facts("mem")
        await lib.ingest(_card(price=106995), facts)
        facts = await store.active_facts("mem")
        await lib.ingest(_card(price=None, status="sold"), facts)
        assert await store.active_facts("mem") == []
        contradicted = [r for r in store._events("mem") if r["event_type"] == "fact_contradicted"]
        assert len(contradicted) >= 3

    asyncio.run(go())


def test_same_price_refresh_does_not_duplicate_active_fact(tmp_path):
    async def go():
        store, _, lib = _rt(tmp_path)
        t0 = now()
        await lib.ingest(_card(price=109995, at=iso(t0)), [])
        facts = await store.active_facts("mem")
        await lib.ingest(_card(price=109995, at=iso(t0 + timedelta(minutes=1))), facts)
        facts = await store.active_facts("mem")
        prices = [f for f in facts if f.predicate == "asking_price"]
        assert len(prices) == 1
        assert prices[0].value == "109995"
        assert prices[0].generation == "working"

    asyncio.run(go())


def test_low_confidence_fact_is_evicted(tmp_path):
    async def go():
        store, _, lib = _rt(tmp_path)
        weak = Fact(
            fact_id=Fact.make_id("listing:weak", "asking_price"),
            run_id="mem", unit_id="U01", subject="listing:weak", predicate="asking_price",
            value="1000", confidence=0.2, ttl_seconds=7200,
        )
        keep = Fact(
            fact_id=Fact.make_id("listing:keep", "asking_price"),
            run_id="mem", unit_id="U01", subject="listing:keep", predicate="asking_price",
            value="2000", confidence=0.8, ttl_seconds=7200,
        )
        await store.append_facts([weak, keep])
        stats = await lib.gc_sweep(await store.active_facts("mem"))
        still = await store.active_facts("mem")
        assert stats["evicted"] == 1
        assert [f.subject for f in still] == ["listing:keep"]

    asyncio.run(go())
