"""Reproducible offline evaluation and latency benchmark suite.

Runs with MOCK=1. No external API keys are required.

    MOCK=1 python evals/run_eval.py
    MOCK=1 python evals/run_eval.py --ci
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["MOCK"] = "1"

import lethe.agents.chief as chief_mod
import lethe.memory.context as context_mod
import lethe.memory.librarian as librarian_mod
import lethe.models as models_mod
import lethe.store.local as local_mod
from lethe.config import Settings, settings as global_settings
from lethe.llm.mock import MockLLM
from lethe.memory.context import assemble_context
from lethe.memory.librarian import Librarian
from lethe.models import AuditVerdict, Fact, FindingCard, Ledger, Listing, UnitState, iso, now
from lethe.runtime.events import EventLog
from lethe.runtime.loop import Runtime
from lethe.store.local import LocalStore
from lethe.tools.nimble import MockNimble

CYCLES = 4
NAIVE_STEPS = 24
UNITS_LIMIT = 4
TOKEN_BUDGET = 6000
FACT_COUNTS = (100, 1000, 5000)
FROZEN_START = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
RESULTS_DIR = ROOT / "evals" / "results"

FACT_EVENT_TYPES = (
    "fact_created",
    "fact_promoted",
    "fact_superseded",
    "fact_contradicted",
    "fact_evicted",
    "fact_expired",
)


class _Clock:
    def __init__(self, start: datetime):
        self.current = start
        self._uuid_n = 0

    def now(self) -> datetime:
        return self.current

    def uuid4(self) -> uuid.UUID:
        self._uuid_n += 1
        return uuid.UUID(int=self._uuid_n)

    def reset(self) -> None:
        self.current = FROZEN_START
        self._uuid_n = 0

    def advance(self, **kwargs: Any) -> None:
        self.current = self.current + timedelta(**kwargs)


CLOCK = _Clock(FROZEN_START)
_ORIGINALS: dict[str, Any] = {}


def install_determinism() -> None:
    """Freeze wall clock and UUID generation so MOCK=1 token counts repeat."""
    if _ORIGINALS:
        CLOCK.reset()
        models_mod.now = CLOCK.now
        chief_mod.now = CLOCK.now
        context_mod.now = CLOCK.now
        librarian_mod.now = CLOCK.now
        local_mod.now = CLOCK.now
        models_mod.uuid.uuid4 = CLOCK.uuid4
        return
    _ORIGINALS["models.now"] = models_mod.now
    _ORIGINALS["chief.now"] = chief_mod.now
    _ORIGINALS["context.now"] = context_mod.now
    _ORIGINALS["librarian.now"] = librarian_mod.now
    _ORIGINALS["local.now"] = local_mod.now
    _ORIGINALS["uuid4"] = models_mod.uuid.uuid4
    models_mod.now = CLOCK.now
    chief_mod.now = CLOCK.now
    context_mod.now = CLOCK.now
    librarian_mod.now = CLOCK.now
    local_mod.now = CLOCK.now
    models_mod.uuid.uuid4 = CLOCK.uuid4
    CLOCK.reset()


def restore_determinism() -> None:
    """Put wall clock and UUID generation back after an eval run."""
    if not _ORIGINALS:
        return
    models_mod.now = _ORIGINALS["models.now"]
    chief_mod.now = _ORIGINALS["chief.now"]
    context_mod.now = _ORIGINALS["context.now"]
    librarian_mod.now = _ORIGINALS["librarian.now"]
    local_mod.now = _ORIGINALS["local.now"]
    models_mod.uuid.uuid4 = _ORIGINALS["uuid4"]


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


def token_stats(tokens: list[int], budget: int) -> dict[str, Any]:
    if not tokens:
        return {
            "calls": 0,
            "first": 0,
            "final": 0,
            "p50": 0,
            "p95": 0,
            "max": 0,
            "within_budget": 0,
            "over_budget": 0,
            "budget_compliance": False,
        }
    over = sum(1 for t in tokens if t > budget)
    return {
        "calls": len(tokens),
        "first": tokens[0],
        "final": tokens[-1],
        "p50": _clean_number(percentile([float(t) for t in tokens], 50)),
        "p95": _clean_number(percentile([float(t) for t in tokens], 95)),
        "max": max(tokens),
        "within_budget": len(tokens) - over,
        "over_budget": over,
        "budget_compliance": over == 0,
        "tokens": tokens,
    }


def _clean_number(value: float) -> int | float:
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return round(value, 3)


def _fmt_ms(value: float) -> str:
    return f"{value:.3f}"


def _quiet_stdio():
    return contextlib.redirect_stdout(io.StringIO())


def _new_settings(run_id: str, state_dir: Path) -> Settings:
    cfg = Settings()
    cfg.mock = True
    cfg.run_id = run_id
    cfg.state_dir = state_dir
    cfg.units_limit = UNITS_LIMIT
    cfg.token_budget = TOKEN_BUDGET
    cfg.max_concurrent_scouts = 1
    return cfg


def _mark_units_due(runtime: Runtime) -> None:
    if runtime.ledger is None:
        return
    for unit in runtime.ledger.units:
        if unit.last_checked:
            unit.last_checked = "2020-01-01 00:00:00.000"


def _count_fact_events(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(r["event_type"] for r in rows)
    return {name: int(counts.get(name, 0)) for name in FACT_EVENT_TYPES}


async def run_lethe_workload(state_dir: Path, cycles: int = CYCLES) -> dict[str, Any]:
    install_determinism()
    CLOCK.reset()
    MockNimble.set_cycle(0)
    cfg = _new_settings("eval-lethe", state_dir)
    runtime = Runtime(cfg, quiet=True)
    with _quiet_stdio():
        await runtime.boot()
        for i in range(cycles):
            if i:
                CLOCK.advance(seconds=1)
                _mark_units_due(runtime)
            await runtime.cycle()
    rows = runtime.store._events(cfg.run_id)
    tokens = [int(r["input_tokens"]) for r in rows if r["event_type"] == "llm_call"]
    facts = await runtime.store.active_facts(cfg.run_id)
    result = {
        "cycles": cycles,
        "units_limit": UNITS_LIMIT,
        "token_budget": TOKEN_BUDGET,
        "tokens": token_stats(tokens, TOKEN_BUDGET),
        "facts": _count_fact_events(rows),
        "facts_active": len(facts),
        "llm_calls": len(tokens),
    }
    await runtime.close()
    return result


async def run_naive_workload(state_dir: Path, steps: int = NAIVE_STEPS) -> dict[str, Any]:
    install_determinism()
    CLOCK.reset()
    MockNimble.set_cycle(0)
    from baseline.naive_agent import main as naive_main

    saved = {
        "mock": global_settings.mock,
        "run_id": global_settings.run_id,
        "state_dir": global_settings.state_dir,
        "units_limit": global_settings.units_limit,
        "token_budget": global_settings.token_budget,
    }
    global_settings.mock = True
    global_settings.run_id = "eval-naive"
    global_settings.state_dir = state_dir
    global_settings.units_limit = UNITS_LIMIT
    global_settings.token_budget = TOKEN_BUDGET
    try:
        with _quiet_stdio():
            await naive_main(steps, 120_000)
    finally:
        for key, value in saved.items():
            setattr(global_settings, key, value)
    store = LocalStore(state_dir)
    rows = store._events("naive-eval-naive")
    tokens = [int(r["input_tokens"]) for r in rows if r["event_type"] == "llm_call"]
    return {
        "steps": steps,
        "units_limit": UNITS_LIMIT,
        "token_budget": TOKEN_BUDGET,
        "tokens": token_stats(tokens, TOKEN_BUDGET),
        "llm_calls": len(tokens),
    }


def _librarian_rt(tmp: Path, run_id: str = "eval-mem"):
    store = LocalStore(tmp / "state")
    log = EventLog(store, run_id, quiet=True)
    lib = Librarian(MockLLM("mock", TOKEN_BUDGET), store, log, run_id,
                    {"price_ttl_seconds": 7200, "existence_ttl_seconds": 21600})
    return store, log, lib


def _card(price=109995.0, status="for_sale", url="https://www.rvtrader.com/listing/1",
          src="rvtrader.com", at=None, listing_id="rvtrader-1"):
    return FindingCard(
        unit_id="U01", strategy="broad", query="q", created_at=at or iso(),
        comps=[Listing(listing_id=listing_id, title="2022 Winnebago Solis 59P", year=2022,
                       make="Winnebago", model="Solis", price=price, mileage=20000,
                       location="Reno, NV", url=url, source=src, status=status)],
    )


async def _events(store: LocalStore, run_id: str, kind: str) -> list[dict[str, Any]]:
    return [r for r in store._events(run_id) if r["event_type"] == kind]


async def check_price_supersede(tmp: Path) -> dict[str, Any]:
    store, _, lib = _librarian_rt(tmp, "supersede")
    await lib.ingest(_card(price=109995), [])
    facts = await store.active_facts("supersede")
    await lib.ingest(_card(price=106995), facts)
    facts = await store.active_facts("supersede")
    prices = [f for f in facts if f.predicate == "asking_price"]
    superseded = await _events(store, "supersede", "fact_superseded")
    passed = len(prices) == 1 and prices[0].value == "106995" and len(superseded) == 1
    return {
        "name": "price_supersede",
        "passed": passed,
        "detail": f"active asking_price={prices[0].value if prices else None}, superseded_events={len(superseded)}",
    }


async def check_sold_contradiction_cascade(tmp: Path) -> dict[str, Any]:
    store, _, lib = _librarian_rt(tmp, "sold")
    await lib.ingest(_card(price=109995), [])
    facts = await store.active_facts("sold")
    await lib.ingest(_card(price=106995), facts)
    facts = await store.active_facts("sold")
    await lib.ingest(_card(price=None, status="sold"), facts)
    facts = await store.active_facts("sold")
    contradicted = await _events(store, "sold", "fact_contradicted")
    passed = facts == [] and len(contradicted) >= 3
    return {
        "name": "sold_listing_contradiction_cascade",
        "passed": passed,
        "detail": f"active_facts={len(facts)}, contradicted_events={len(contradicted)}",
    }


async def check_canon_promotion(tmp: Path) -> dict[str, Any]:
    store, _, lib = _librarian_rt(tmp, "canon")
    t0 = CLOCK.now()
    await lib.ingest(_card(at=iso(t0)), [])
    facts = await store.active_facts("canon")
    await lib.ingest(_card(at=iso(t0 + timedelta(minutes=1))), facts)
    facts = await store.active_facts("canon")
    stayed_working = all(f.generation == "working" for f in facts)
    await lib.ingest(_card(at=iso(t0 + timedelta(minutes=20))), facts)
    facts = await store.active_facts("canon")
    promoted = await _events(store, "canon", "fact_promoted")
    passed = stayed_working and facts and all(f.generation == "canon" for f in facts) and len(promoted) == 3
    return {
        "name": "canon_promotion",
        "passed": passed,
        "detail": f"promoted_events={len(promoted)}, generations={[f.generation for f in facts]}",
    }


async def check_ttl_expiry(tmp: Path) -> dict[str, Any]:
    store, _, lib = _librarian_rt(tmp, "ttl")
    await lib.ingest(_card(), [])
    facts = await store.active_facts("ttl")
    stats = await lib.gc_sweep(facts, at=CLOCK.now() + timedelta(hours=3))
    still = await store.active_facts("ttl")
    expired = await _events(store, "ttl", "fact_expired")
    passed = stats["expired"] == 2 and stats["active"] == 1 and {f.predicate for f in still} == {"specs"} and len(expired) == 2
    return {
        "name": "ttl_expiry",
        "passed": passed,
        "detail": f"expired={stats['expired']}, active={stats['active']}, remaining={[f.predicate for f in still]}",
    }


async def check_low_confidence_eviction(tmp: Path) -> dict[str, Any]:
    store, log, lib = _librarian_rt(tmp, "evict")
    weak = Fact(
        fact_id=Fact.make_id("listing:weak", "asking_price"),
        run_id="evict", unit_id="U01", subject="listing:weak", predicate="asking_price",
        value="1000", confidence=0.2, ttl_seconds=7200, generation="working", status="active",
        observed_at=iso(),
    )
    strong = Fact(
        fact_id=Fact.make_id("listing:strong", "asking_price"),
        run_id="evict", unit_id="U01", subject="listing:strong", predicate="asking_price",
        value="2000", confidence=0.8, ttl_seconds=7200, generation="working", status="active",
        observed_at=iso(),
    )
    await store.append_facts([weak, strong])
    facts = await store.active_facts("evict")
    stats = await lib.gc_sweep(facts)
    still = await store.active_facts("evict")
    evicted = await _events(store, "evict", "fact_evicted")
    passed = stats["evicted"] == 1 and len(still) == 1 and still[0].subject == "listing:strong" and len(evicted) == 1
    await log.emit("gc", "eval_eviction_check", payload={"passed": passed})
    return {
        "name": "low_confidence_eviction",
        "passed": passed,
        "detail": f"evicted={stats['evicted']}, remaining={[f.subject for f in still]}",
    }


async def check_crash_resume(tmp: Path) -> dict[str, Any]:
    install_determinism()
    CLOCK.reset()
    MockNimble.set_cycle(0)
    cfg = _new_settings("eval-resume", tmp / "resume-state")
    with _quiet_stdio():
        rt1 = Runtime(cfg, quiet=True)
        await rt1.boot()
        ledger1 = await rt1.cycle()
        await rt1.close()
        del rt1

        rt2 = Runtime(cfg, quiet=True)
        ledger2 = await rt2.boot()
        resumed = [r for r in rt2.store._events(cfg.run_id) if r["event_type"] == "resumed"]
        same_units = [u.model_dump() for u in ledger2.units] == [u.model_dump() for u in ledger1.units]
        same_cycle = ledger2.kpis.cycles == ledger1.kpis.cycles == 1
        CLOCK.advance(seconds=1)
        _mark_units_due(rt2)
        ledger3 = await rt2.cycle()
        continued = ledger3.kpis.cycles == 2
        await rt2.close()
    passed = len(resumed) == 1 and same_units and same_cycle and continued
    return {
        "name": "crash_resume_recovery",
        "passed": passed,
        "detail": f"resumed_events={len(resumed)}, cycles_after_resume={ledger3.kpis.cycles}, units_match={same_units}",
    }


MEMORY_CHECKS: list[tuple[str, Callable]] = [
    ("price_supersede", check_price_supersede),
    ("sold_listing_contradiction_cascade", check_sold_contradiction_cascade),
    ("canon_promotion", check_canon_promotion),
    ("ttl_expiry", check_ttl_expiry),
    ("low_confidence_eviction", check_low_confidence_eviction),
    ("crash_resume_recovery", check_crash_resume),
]


async def run_memory_checks(base_dir: Path | None = None) -> dict[str, Any]:
    install_determinism()
    CLOCK.reset()
    owns_tmp = base_dir is None
    tmp_root = Path(tempfile.mkdtemp(prefix="lethe-eval-mem-")) if owns_tmp else Path(base_dir)
    results = []
    try:
        for name, fn in MEMORY_CHECKS:
            CLOCK.reset()
            case_dir = tmp_root / name
            case_dir.mkdir(parents=True, exist_ok=True)
            try:
                result = await fn(case_dir)
            except Exception as exc:
                result = {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
            results.append(result)
    finally:
        restore_determinism()
    passed = sum(1 for r in results if r["passed"])
    return {
        "checks": results,
        "passed": passed,
        "total": len(results),
        "pass_rate": passed / len(results) if results else 0.0,
    }


def _make_facts(n: int, run_id: str) -> list[Fact]:
    facts = []
    observed = iso(CLOCK.now())
    for i in range(n):
        facts.append(Fact(
            fact_id=f"f{i:06d}",
            run_id=run_id,
            unit_id=f"U{(i % 4) + 1:02d}",
            subject=f"listing:{i}",
            predicate="asking_price",
            value=str(10000 + i),
            source_url=f"https://example.com/{i}",
            observed_at=observed,
            confidence=0.55 + (i % 5) / 10,
            ttl_seconds=7200,
            generation="canon" if i % 5 == 0 else "working",
            status="active",
        ))
    return facts


def _ledger() -> Ledger:
    return Ledger(
        mission_id="eval",
        goal="price inventory",
        units=[UnitState(unit_id=f"U{i:02d}", label=f"unit {i}", our_price=1000.0 * i) for i in range(1, 5)],
    )


async def measure_latency_at(n_facts: int, iterations: int, state_dir: Path) -> dict[str, Any]:
    store = LocalStore(state_dir)
    run_id = f"lat-{n_facts}"
    await store.append_facts(_make_facts(n_facts, run_id))
    ledger = _ledger()
    facts = await store.active_facts(run_id)
    assemble_context(ledger, facts, unit_ids=["U01", "U02"], budget_tokens=TOKEN_BUDGET, at=CLOCK.now())

    lookup_ms: list[float] = []
    assemble_ms: list[float] = []
    combined_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        facts = await store.active_facts(run_id)
        t1 = time.perf_counter()
        assemble_context(ledger, facts, unit_ids=["U01", "U02"], budget_tokens=TOKEN_BUDGET, at=CLOCK.now())
        t2 = time.perf_counter()
        lookup_ms.append((t1 - t0) * 1000.0)
        assemble_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    def pack(samples: list[float]) -> dict[str, float]:
        return {
            "p50_ms": round(percentile(samples, 50), 3),
            "p95_ms": round(percentile(samples, 95), 3),
            "samples": len(samples),
        }

    return {
        "facts": n_facts,
        "active_facts": len(facts),
        "lookup": pack(lookup_ms),
        "assemble_context": pack(assemble_ms),
        "lookup_plus_assemble": pack(combined_ms),
    }


async def run_latency_benchmark(iterations: int, base_dir: Path) -> dict[str, Any]:
    install_determinism()
    CLOCK.reset()
    rows = []
    for n in FACT_COUNTS:
        rows.append(await measure_latency_at(n, iterations, base_dir / f"lat-{n}"))
    return {"iterations": iterations, "fact_counts": list(FACT_COUNTS), "rows": rows}


def render_markdown(summary: dict[str, Any]) -> str:
    lethe = summary["token_comparison"]["lethe"]
    naive = summary["token_comparison"]["naive"]
    lt = lethe["tokens"]
    nt = naive["tokens"]
    facts = lethe["facts"]
    mem = summary["memory_checks"]
    lat = summary["latency"]
    lines = [
        "# Offline eval summary",
        "",
        "Numbers below come from the offline `MOCK=1` suite. Token counts are prompt estimates from the mock provider. Latency is wall-clock time on the machine that wrote this file.",
        "",
        f"Reproduce with: `MOCK=1 python evals/run_eval.py`",
        "",
        "## Workload",
        "",
        f"- Lethe cycles: {lethe['cycles']}",
        f"- Naive steps: {naive['steps']}",
        f"- Units: {UNITS_LIMIT}",
        f"- TOKEN_BUDGET: {TOKEN_BUDGET}",
        f"- Mode: MOCK=1",
        "- Cycles 2-4 mark units due so fixture price drops and sold listings are observed without waiting for the refresh interval.",
        "- Clock and generated IDs are frozen so token counts repeat across runs.",
        "",
        "## Lethe vs naive input tokens",
        "",
        "| series | calls | first | final | p50 | p95 | max | calls <= budget | budget compliance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| Lethe | {lt['calls']} | {lt['first']} | {lt['final']} | {lt['p50']} | {lt['p95']} | {lt['max']} | {lt['within_budget']} | {'yes' if lt['budget_compliance'] else 'no'} |",
        f"| Naive | {nt['calls']} | {nt['first']} | {nt['final']} | {nt['p50']} | {nt['p95']} | {nt['max']} | {nt['within_budget']} | {'yes' if nt['budget_compliance'] else 'no'} |",
        "",
        "## Lethe fact lifecycle",
        "",
        "| created | promoted | superseded | contradicted | evicted | expired | active at end |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {facts['fact_created']} | {facts['fact_promoted']} | {facts['fact_superseded']} | {facts['fact_contradicted']} | {facts['fact_evicted']} | {facts['fact_expired']} | {lethe['facts_active']} |",
        "",
        "## Memory, contradiction, and recovery checks",
        "",
        f"Pass rate: {mem['passed']}/{mem['total']}",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for check in mem["checks"]:
        lines.append(f"| {check['name']} | {'pass' if check['passed'] else 'fail'} | {check['detail']} |")
    lines += [
        "",
        "## Memory lookup and context assembly latency",
        "",
        f"Iterations per fact count: {lat['iterations']}",
        "",
        "| stored facts | lookup p50 ms | lookup p95 ms | assemble p50 ms | assemble p95 ms | lookup+assemble p50 ms | lookup+assemble p95 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in lat["rows"]:
        lines.append(
            f"| {row['facts']} | {_fmt_ms(row['lookup']['p50_ms'])} | {_fmt_ms(row['lookup']['p95_ms'])} | "
            f"{_fmt_ms(row['assemble_context']['p50_ms'])} | {_fmt_ms(row['assemble_context']['p95_ms'])} | "
            f"{_fmt_ms(row['lookup_plus_assemble']['p50_ms'])} | {_fmt_ms(row['lookup_plus_assemble']['p95_ms'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_results(summary: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_summary.json"
    md_path = out_dir / "eval_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    md_path.write_text(render_markdown(summary))
    return json_path, md_path


async def run_suite(*, ci: bool = False, out_dir: Path | None = None, write: bool = True) -> dict[str, Any]:
    install_determinism()
    iterations = 25 if ci else 50
    work = Path(tempfile.mkdtemp(prefix="lethe-eval-"))
    try:
        lethe = await run_lethe_workload(work / "lethe")
        naive = await run_naive_workload(work / "naive")
        memory = await run_memory_checks(work / "memory")
        latency = await run_latency_benchmark(iterations, work / "latency")
    finally:
        restore_determinism()
    summary = {
        "mode": "MOCK=1",
        "deterministic_token_counts": True,
        "token_budget": TOKEN_BUDGET,
        "units_limit": UNITS_LIMIT,
        "token_comparison": {"lethe": lethe, "naive": naive},
        "memory_checks": memory,
        "latency": latency,
        "ok": bool(
            lethe["tokens"]["budget_compliance"]
            and memory["passed"] == memory["total"]
            and lethe["llm_calls"] > 0
            and naive["llm_calls"] == NAIVE_STEPS
            and all(row["active_facts"] == row["facts"] for row in latency["rows"])
        ),
    }
    if write:
        write_results(summary, out_dir or RESULTS_DIR)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Lethe evaluation and latency suite")
    parser.add_argument("--ci", action="store_true", help="fast deterministic run; do not rewrite committed results")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--write", action="store_true", help="write results even in --ci mode")
    args = parser.parse_args(argv)
    write = (not args.ci) or args.write
    summary = asyncio.run(run_suite(ci=args.ci, out_dir=args.out_dir, write=write))
    lethe = summary["token_comparison"]["lethe"]["tokens"]
    naive = summary["token_comparison"]["naive"]["tokens"]
    mem = summary["memory_checks"]
    print(f"MOCK=1 eval: lethe max tokens {lethe['max']} / {TOKEN_BUDGET}, naive max tokens {naive['max']}")
    print(f"memory checks: {mem['passed']}/{mem['total']}")
    print(f"ok: {summary['ok']}")
    if write:
        print(f"wrote {args.out_dir / 'eval_summary.json'}")
        print(f"wrote {args.out_dir / 'eval_summary.md'}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
