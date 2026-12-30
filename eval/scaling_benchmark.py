"""Reproducible offline scaling benchmark for the memory store.

Runs on CPU with MOCK=1. No API keys are required.

    MOCK=1 python eval/scaling_benchmark.py
    MOCK=1 python eval/scaling_benchmark.py --smoke
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["MOCK"] = "1"

from lethe.llm.mock import MockLLM
from lethe.memory.librarian import Librarian
from lethe.models import Fact, FindingCard, Listing, iso, now
from lethe.runtime.events import EventLog
from lethe.store.local import LocalStore

SEED = 42
FULL_SIZES = (100, 1000, 10000)
SMOKE_SIZES = (20, 40)
FULL_LATENCY_ITERS = 40
SMOKE_LATENCY_ITERS = 5
FULL_HORIZON_ROUNDS = 6
SMOKE_HORIZON_ROUNDS = 2
TOKEN_BUDGET = 6000
LONG_TTL = 7 * 86400
RESULTS_DIR = ROOT / "eval" / "results"
RUN_ID = "scale"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def hardware_info() -> dict[str, Any]:
    cpu = platform.processor() or ""
    model = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": model or cpu or "unknown",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _subject(i: int) -> str:
    return f"listing:{i:06d}"


def _unit_id(i: int) -> str:
    return f"U{(i % 8) + 1:02d}"


def _price(rng: random.Random, avoid: str | None = None) -> str:
    value = str(rng.randint(12000, 98000))
    while avoid is not None and value == avoid:
        value = str(rng.randint(12000, 98000))
    return value


def make_seed_facts(n: int, rng: random.Random, observed_at: str) -> list[Fact]:
    facts = []
    for i in range(n):
        subject = _subject(i)
        facts.append(Fact(
            fact_id=Fact.make_id(subject, "asking_price"),
            run_id=RUN_ID,
            unit_id=_unit_id(i),
            subject=subject,
            predicate="asking_price",
            value=_price(rng),
            source_url=f"https://example.com/listings/{i}",
            observed_at=observed_at,
            confidence=0.8,
            ttl_seconds=LONG_TTL,
            generation="working",
            status="active",
        ))
    return facts


def _card(listing_index: int, price: float | None, status: str, at: str) -> FindingCard:
    return FindingCard(
        unit_id=_unit_id(listing_index),
        strategy="broad",
        query="scale",
        created_at=at,
        comps=[Listing(
            listing_id=f"{listing_index:06d}",
            title="seeded listing",
            year=2022,
            make="Winnebago",
            model="Solis",
            price=price,
            mileage=20000,
            location="Reno, NV",
            url=f"https://example.com/listings/{listing_index}",
            source="example.com",
            status=status,  # type: ignore[arg-type]
        )],
    )


def _librarian(store: LocalStore) -> Librarian:
    log = EventLog(store, RUN_ID, quiet=True)
    return Librarian(
        MockLLM("mock", TOKEN_BUDGET),
        store,
        log,
        RUN_ID,
        {"price_ttl_seconds": 7200, "existence_ttl_seconds": 21600},
    )


def _index_facts(facts: list[Fact]) -> dict[tuple[str, str], Fact]:
    return {(f.subject, f.predicate): f for f in facts}


def _gold_from_facts(facts: list[Fact]) -> dict[tuple[str, str], str]:
    return {(f.subject, f.predicate): f.value for f in facts if f.status == "active"}


def retrieval_scores(gold: dict[tuple[str, str], str], retrieved: list[Fact]) -> dict[str, float]:
    got = {(f.subject, f.predicate): f.value for f in retrieved}
    true_pos = sum(1 for key, value in got.items() if gold.get(key) == value)
    precision = true_pos / len(got) if got else (1.0 if not gold else 0.0)
    recall = true_pos / len(gold) if gold else 1.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "retrieved": len(got),
        "gold": len(gold),
        "true_positives": true_pos,
    }


def _pick_disjoint(rng: random.Random, n: int, counts: dict[str, int]) -> dict[str, list[int]]:
    ids = list(range(n))
    rng.shuffle(ids)
    out: dict[str, list[int]] = {}
    cursor = 0
    for name, count in counts.items():
        take = min(count, max(0, n - cursor))
        out[name] = ids[cursor:cursor + take]
        cursor += take
    return out


async def apply_horizon(
    store: LocalStore,
    lib: Librarian,
    n: int,
    rng: random.Random,
    rounds: int,
    gold: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Apply seeded updates, contradictions, expiry, and low-confidence eviction."""
    stale_checks: list[dict[str, Any]] = []
    n_update = max(1, n // 5)
    n_sold = max(1, n // 10)
    n_weak = max(1, n // 20)
    n_expire = max(1, n // 20)
    groups = _pick_disjoint(rng, n, {
        "update": n_update,
        "sold": n_sold,
        "weak": n_weak,
        "expire": n_expire,
    })

    existing = await store.active_facts(RUN_ID)
    original_price = {i: gold.get((_subject(i), "asking_price")) for i in groups["update"]}
    latest_price: dict[int, str] = {}
    for round_i in range(rounds):
        at = iso(now() + timedelta(seconds=round_i + 1))
        for i in groups["update"]:
            new_price = _price(rng, avoid=gold.get((_subject(i), "asking_price")))
            latest_price[i] = new_price
            card = _card(i, float(new_price), "for_sale", at)
            written = await lib.ingest(card, existing)
            existing = _merge_active(existing, written)
            gold[(_subject(i), "asking_price")] = new_price
            for fact in written:
                if fact.status == "active":
                    gold[(fact.subject, fact.predicate)] = fact.value
    for i in groups["update"]:
        stale_checks.append({
            "kind": "supersede",
            "subject": _subject(i),
            "old": original_price[i],
            "new": latest_price[i],
        })

    at = iso(now() + timedelta(seconds=rounds + 2))
    for i in groups["sold"]:
        card = _card(i, None, "sold", at)
        written = await lib.ingest(card, existing)
        existing = _merge_active(existing, written)
        for key in [k for k in gold if k[0] == _subject(i)]:
            gold.pop(key, None)
        stale_checks.append({"kind": "contradict", "subject": _subject(i)})

    expire_rows = []
    past = iso(now() - timedelta(hours=5))
    current = await store.active_facts(RUN_ID)
    by_key = _index_facts(current)
    for i in groups["expire"]:
        prev = by_key.get((_subject(i), "asking_price"))
        if prev is None:
            continue
        expire_rows.append(prev.model_copy(update={
            "observed_at": past,
            "ttl_seconds": 60,
            "ts": iso(),
        }))
        stale_checks.append({"kind": "expire", "subject": _subject(i), "value": prev.value})
        gold.pop((_subject(i), "asking_price"), None)
    if expire_rows:
        await store.append_facts(expire_rows)

    weak_rows = []
    current = await store.active_facts(RUN_ID)
    by_key = _index_facts(current)
    for i in groups["weak"]:
        prev = by_key.get((_subject(i), "asking_price"))
        if prev is None:
            continue
        weak_rows.append(prev.model_copy(update={"confidence": 0.2, "ts": iso()}))
        stale_checks.append({"kind": "evict", "subject": _subject(i), "value": prev.value})
        gold.pop((_subject(i), "asking_price"), None)
    if weak_rows:
        await store.append_facts(weak_rows)

    facts = await store.active_facts(RUN_ID)
    stats = await lib.gc_sweep(facts)
    return {
        "groups": {k: len(v) for k, v in groups.items()},
        "stale_checks": stale_checks,
        "gc": stats,
        "horizon_rounds": rounds,
    }


def _merge_active(existing: list[Fact], written: list[Fact]) -> list[Fact]:
    latest = {f.fact_id: f for f in existing}
    for fact in written:
        latest[fact.fact_id] = fact
    return [f for f in latest.values() if f.status == "active"]


def eviction_accuracy(checks: list[dict[str, Any]], retrieved: list[Fact]) -> dict[str, Any]:
    by_key = _index_facts(retrieved)
    by_subject: dict[str, list[Fact]] = {}
    for fact in retrieved:
        by_subject.setdefault(fact.subject, []).append(fact)

    passed = 0
    details = {"supersede": 0, "contradict": 0, "expire": 0, "evict": 0}
    totals = {"supersede": 0, "contradict": 0, "expire": 0, "evict": 0}
    for check in checks:
        kind = check["kind"]
        totals[kind] = totals.get(kind, 0) + 1
        ok = False
        if kind == "supersede":
            current = by_key.get((check["subject"], "asking_price"))
            ok = current is not None and current.value == check["new"] and current.value != check["old"]
        elif kind == "contradict":
            ok = check["subject"] not in by_subject
        elif kind in {"expire", "evict"}:
            ok = (check["subject"], "asking_price") not in by_key
        if ok:
            passed += 1
            details[kind] = details.get(kind, 0) + 1
    total = len(checks)
    return {
        "accuracy": round(passed / total, 6) if total else 1.0,
        "passed": passed,
        "total": total,
        "passed_by_kind": details,
        "total_by_kind": totals,
    }


async def measure_query_latency(store: LocalStore, iterations: int) -> dict[str, Any]:
    await store.active_facts(RUN_ID)
    samples: list[float] = []
    last_n = 0
    for _ in range(iterations):
        t0 = time.perf_counter()
        facts = await store.active_facts(RUN_ID)
        samples.append((time.perf_counter() - t0) * 1000.0)
        last_n = len(facts)
    return {
        "iterations": iterations,
        "active_facts": last_n,
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
        "samples_ms": [round(x, 3) for x in samples],
    }


async def run_size(n: int, *, rounds: int, latency_iters: int, work: Path) -> dict[str, Any]:
    rng = random.Random(SEED + n)
    store = LocalStore(work / f"n-{n}")
    lib = _librarian(store)
    observed = iso()
    seeded = make_seed_facts(n, rng, observed)
    await store.append_facts(seeded)
    gold = _gold_from_facts(seeded)

    horizon = await apply_horizon(store, lib, n, rng, rounds, gold)
    retrieved = await store.active_facts(RUN_ID)
    retrieval = retrieval_scores(gold, retrieved)
    eviction = eviction_accuracy(horizon["stale_checks"], retrieved)
    latency = await measure_query_latency(store, latency_iters)
    return {
        "store_size": n,
        "seeded_facts": n,
        "active_facts": len(retrieved),
        "retrieval_precision": retrieval["precision"],
        "retrieval_recall": retrieval["recall"],
        "retrieval": retrieval,
        "stale_eviction_accuracy": eviction["accuracy"],
        "stale_eviction": eviction,
        "query_p50_ms": latency["p50_ms"],
        "query_p95_ms": latency["p95_ms"],
        "latency": latency,
        "horizon": {
            "rounds": horizon["horizon_rounds"],
            "groups": horizon["groups"],
            "gc": horizon["gc"],
            "stale_checks": len(horizon["stale_checks"]),
        },
    }


async def run_benchmark(*, smoke: bool = False, sizes: tuple[int, ...] | None = None) -> dict[str, Any]:
    chosen = sizes or (SMOKE_SIZES if smoke else FULL_SIZES)
    rounds = SMOKE_HORIZON_ROUNDS if smoke else FULL_HORIZON_ROUNDS
    latency_iters = SMOKE_LATENCY_ITERS if smoke else FULL_LATENCY_ITERS
    started = datetime.now(timezone.utc)
    rows = []
    with tempfile.TemporaryDirectory(prefix="lethe-scale-") as tmp:
        work = Path(tmp)
        for n in chosen:
            rows.append(await run_size(n, rounds=rounds, latency_iters=latency_iters, work=work))
    finished = datetime.now(timezone.utc)
    ok = all(
        row["retrieval_precision"] == 1.0
        and row["retrieval_recall"] == 1.0
        and row["stale_eviction_accuracy"] == 1.0
        for row in rows
    )
    return {
        "mode": "MOCK=1",
        "offline": True,
        "seed": SEED,
        "smoke": smoke,
        "sizes": list(chosen),
        "horizon_rounds": rounds,
        "latency_iterations": latency_iters,
        "hardware": hardware_info(),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round((finished - started).total_seconds(), 3),
        "rows": rows,
        "ok": ok,
    }


def write_results(summary: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"scaling_benchmark_{stamp}.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return path


def render_table(summary: dict[str, Any]) -> str:
    lines = [
        "| store size | retrieval precision | retrieval recall | stale-fact eviction accuracy | query p50 ms | query p95 ms |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['store_size']} | {row['retrieval_precision']:.3f} | {row['retrieval_recall']:.3f} | "
            f"{row['stale_eviction_accuracy']:.3f} | {row['query_p50_ms']:.3f} | {row['query_p95_ms']:.3f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline memory scaling benchmark")
    parser.add_argument("--smoke", action="store_true", help="small sizes for CI")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sizes", type=int, nargs="+", help="override store sizes")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    sizes = tuple(args.sizes) if args.sizes else None
    summary = asyncio.run(run_benchmark(smoke=args.smoke, sizes=sizes))
    print(f"MOCK=1 scaling benchmark seed={SEED} smoke={args.smoke}")
    print(render_table(summary))
    print(f"ok: {summary['ok']}")
    if not args.no_write:
        path = write_results(summary, args.out_dir)
        print(f"wrote {path}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
