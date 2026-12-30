"""Profile the local store and garbage-collection / eviction paths with cProfile.

    MOCK=1 python scripts/profile.py
"""
from __future__ import annotations

import asyncio
import io
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

# This file is named profile.py, so the script directory would shadow the
# stdlib profile module that cProfile imports. Drop it before that import.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if sys.path and sys.path[0] == _SCRIPT_DIR:
    sys.path.pop(0)

import cProfile
import pstats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["MOCK"] = "1"

from lethe.llm.mock import MockLLM
from lethe.memory.librarian import Librarian
from lethe.models import AuditVerdict, Fact, FindingCard, Listing, iso, now
from lethe.runtime.events import EventLog
from lethe.store.local import LocalStore

RUN_ID = "profile"
N_FACTS = 5000
LOOKUP_ITERS = 20


def _seed_facts(n: int) -> list[Fact]:
    observed = iso()
    facts = []
    for i in range(n):
        subject = f"listing:{i:06d}"
        facts.append(Fact(
            fact_id=Fact.make_id(subject, "asking_price"),
            run_id=RUN_ID,
            unit_id=f"U{(i % 8) + 1:02d}",
            subject=subject,
            predicate="asking_price",
            value=str(15000 + i),
            source_url=f"https://example.com/listings/{i}",
            observed_at=observed,
            confidence=0.8 if i % 11 else 0.2,
            ttl_seconds=7200 if i % 7 else 60,
            generation="working",
            status="active",
        ))
    return facts


def _card(i: int, price: float | None, status: str) -> FindingCard:
    return FindingCard(
        unit_id=f"U{(i % 8) + 1:02d}",
        strategy="broad",
        query="profile",
        created_at=iso(),
        comps=[Listing(
            listing_id=f"{i:06d}",
            title="seeded listing",
            year=2022,
            make="Winnebago",
            model="Solis",
            price=price,
            mileage=20000,
            location="Reno, NV",
            url=f"https://example.com/listings/{i}",
            source="example.com",
            status=status,  # type: ignore[arg-type]
        )],
    )


async def store_and_gc_workload(state_dir: Path) -> None:
    store = LocalStore(state_dir)
    log = EventLog(store, RUN_ID, quiet=True)
    lib = Librarian(
        MockLLM("mock", 6000),
        store,
        log,
        RUN_ID,
        {"price_ttl_seconds": 7200, "existence_ttl_seconds": 21600},
    )
    await store.append_facts(_seed_facts(N_FACTS))
    facts = await store.active_facts(RUN_ID)
    for _ in range(LOOKUP_ITERS):
        facts = await store.active_facts(RUN_ID)

    for i in range(200):
        await lib.ingest(_card(i, 14000.0 + i, "for_sale"), facts)
        facts = await store.active_facts(RUN_ID)
    for i in range(200, 260):
        await lib.ingest(_card(i, None, "sold"), facts)
        facts = await store.active_facts(RUN_ID)

    await lib.gc_sweep(facts, at=now() + timedelta(hours=3))
    remaining = await store.active_facts(RUN_ID)
    rejected = {}
    unit_id = remaining[0].unit_id if remaining else "U01"
    for fact in remaining:
        if fact.unit_id != unit_id:
            continue
        rejected[fact.subject.split(":", 1)[1]] = "profile eviction"
        if len(rejected) >= 40:
            break
    if rejected:
        verdict = AuditVerdict(card_id="profile", unit_id=unit_id, passed=False, rejected=rejected)
        await lib.apply_audit(verdict, remaining)
    await lib.gc_sweep(await store.active_facts(RUN_ID))


def _print_stats(profile: cProfile.Profile, title: str, limit: int = 25) -> None:
    stream = io.StringIO()
    stats = pstats.Stats(profile, stream=stream)
    stats.strip_dirs()
    stats.sort_stats("cumulative")
    print(f"== {title} (cumulative) ==")
    stats.print_stats(limit)
    print(stream.getvalue())
    stream = io.StringIO()
    stats = pstats.Stats(profile, stream=stream)
    stats.strip_dirs()
    stats.sort_stats("tottime")
    print(f"== {title} (tottime) ==")
    stats.print_stats(limit)
    print(stream.getvalue())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="lethe-profile-") as tmp:
        profiler = cProfile.Profile()
        profiler.enable()
        asyncio.run(store_and_gc_workload(Path(tmp)))
        profiler.disable()
        _print_stats(profiler, "store and gc/eviction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
