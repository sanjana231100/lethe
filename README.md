# Lethe

Lethe is a Python runtime for long-running LLM jobs. It keeps a small, explicit working state, expires observations that are no longer useful, and rebuilds every prompt from that state instead of replaying a growing transcript.

The included mission prices a dealership's used RV and truck inventory against live web listings. The runtime itself is mission-agnostic: the goal, comparability rules, refresh intervals, and search strategies live in a YAML file.

Default mode is fully offline (`MOCK=1`): recorded listing fixtures, a rule-based mock LLM, and a local JSONL store. Live mode can call Nimble for web search, a pluggable chat model for planning and extraction, Liquid LFM2.5 for memory scoring, and RawTree for durable state.

## The problem

A long-running agent that appends every observation, tool result, and model reply eventually spends most of its context on stale history. Calls get larger, cheaper facts get harder to find, and a process crash usually means replaying the whole transcript.

Lethe addresses that with three constraints that are enforced in code:

| Constraint | Implementation |
|---|---|
| Working state stays small and explicit | A `Ledger` object is rewritten each cycle and stored as the latest `ledger_snapshot` event. No component keeps a message list. |
| Each LLM call sees only what the current step needs | `memory/context.py` ranks and budgets the ledger, canon facts, working facts, and recent lessons. The provider layer refuses any call whose estimated input exceeds `TOKEN_BUDGET` (default 6,000). |
| Observations have a lifetime | Facts move through scratch, working, and canon generations. Prices default to a 2 hour TTL, listing existence to 6 hours. A sold or removed listing contradicts every fact about it. |

## Architecture

```mermaid
flowchart TB
  subgraph runtime ["runtime/loop.py"]
    Boot["Boot or resume from store"]
    Plan["Chief plans due units"]
    Scout["Scouts run in parallel"]
    Lib["Librarian writes fact versions"]
    Audit["Auditor applies comparability rules"]
    Retry["One retry with a different strategy"]
    Update["Chief rewrites recommendations"]
    GC["GC sweep: expire and evict"]
    Snap["ledger_snapshot + flush"]
  end

  YAML["missions/rv_pricing.yaml<br/>data/inventory.csv"] --> Boot
  Boot --> Plan
  Plan --> Scout
  Scout --> Nimble["tools/nimble.py<br/>live API or fixtures"]
  Scout --> Cards["Finding Card, 200 token cap"]
  Cards --> Lib
  Lib --> Audit
  Audit -->|failed| Retry
  Retry --> Lib
  Audit -->|passed| Update
  Update --> GC
  GC --> Snap
  Snap --> Store["store: RawTree or local JSONL"]
  Store --> Boot
  Store --> Dash["dashboard FastAPI + static UI"]
  Naive["baseline/naive_agent.py"] --> Store
```

One cycle, as implemented in `lethe/runtime/loop.py`:

1. **Boot or resume.** Load the latest ledger and active facts from the store. A fresh run writes a `started` event. A resumed run writes `resumed`.
2. **Chief plans.** Units that were never checked, marked stale, below the confidence threshold, or past the refresh interval are due. The Chief may dispatch scouts through tools. If the model call fails, a deterministic fallback still schedules the due units.
3. **Scouts run in parallel**, capped by `MAX_CONCURRENT_SCOUTS`. Each scout searches, reads up to 3 pages, runs one extraction call, and returns a Finding Card. Raw page text stays inside the scout. Events keep a URL and SHA-1 pointer.
4. **Librarian** turns each card into fact versions (`asking_price`, `specs`, `status`) and applies GC rules.
5. **Auditor** checks year, model, trim, mileage band, listing status, and region. A failed card writes a lesson and retries once with a different strategy. A later pass is logged as `self_correction`.
6. **Chief updates** recommendations from audited comps. Deterministic price stats suggest a number. Code clamps any recommendation to +/- `max_change_pct` of the unit's current price (12% in the sample mission).
7. **GC sweep** expires TTL'd facts and evicts facts below confidence 0.3.
8. The ledger is snapshotted, the store is flushed, and the loop sleeps `CYCLE_INTERVAL_SECONDS` (default 120, minimum 5).

Process memory is treated as disposable. The ledger and facts are re-read from the store, so a killed process can resume from the last snapshot without replaying a transcript.

## Components

### Mission Ledger (`lethe/models.py`)

The ledger holds the mission goal, constraints, per-unit status, a short plan, recent decisions, recent lessons, and KPIs. `trim()` keeps the last 12 decisions and 15 lessons. History lives in the event stream, not in the prompt.

The Chief edits the ledger only through tools: `update_plan`, `record_decision`, `add_lesson`, `request_scout`, `request_audit`, `set_recommendation`, `mark_stale`. Invalid tool calls are logged as `tool_error` and do not stop the cycle. `request_audit` is accepted and ignored because every card is audited in the loop.

### Generational memory (`lethe/memory/librarian.py`)

| Generation | What it holds | Lifetime |
|---|---|---|
| scratch | Raw pages inside a scout | Discarded when the scout finishes |
| working | Facts extracted from a Finding Card | TTL from the mission file, or from the librarian model in live mode |
| canon | Facts confirmed by a second independent observation, or accepted by an audit with a second source | Until contradicted, evicted, or expired. Canon TTLs are doubled on promotion. |

Two observations count as independent when they come from different URLs, or from the same URL at least 10 minutes apart.

Every transition is an event: `fact_created`, `fact_superseded`, `fact_promoted`, `fact_contradicted`, `fact_evicted`, `fact_expired`. A new price supersedes the old value. The previous version remains in events only.

In live mode the librarian calls Liquid LFM2.5 (Ollama by default) to assign TTL and confidence. The model cannot delete a live listing on its own: a contradiction is applied only when the observation itself says the listing is sold or removed. If the librarian call fails, mission defaults are used so the observation is not dropped.

### Context assembly (`lethe/memory/context.py`)

Each Chief call gets a ranked slice:

1. Compact ledger (always). If the ledger is too large, units outside the current task are dropped.
2. Canon facts for the units in the current task.
3. Working facts, top-K by relevance x recency x confidence (default K = 40).
4. The last 6 lessons.

Anything over budget is dropped by that priority. A `context_assembled` event records what was included and what was dropped. Token counts use `tiktoken` (`cl100k_base`), with a character-length fallback if tiktoken is unavailable.

### Agents

- **Chief** (`lethe/agents/chief.py`): planner and orchestrator. It never receives raw page text.
- **Scout** (`lethe/agents/scout.py`): disposable worker with a fresh context. Page text is cleaned and capped at 650 tokens per page before extraction. Finding Cards are trimmed until the compact wire form is at most 200 tokens.
- **Auditor** (`lethe/agents/auditor.py`): comparability rules are code. The LLM only rewrites the reasoning and lesson text. Pass requires at least `min(min_comps_for_verified, 2)` accepted comps. The sample mission sets `min_comps_for_verified` to 3, so 2 accepted comps can still pass.

### LLM providers (`lethe/llm/`)

`LLM_PROVIDER` selects the Chief, Scout, and Auditor model when `MOCK=0`:

| Value | Default model | Notes |
|---|---|---|
| `openai` | `gpt-4.1-mini` | OpenAI Chat Completions |
| `groq` | Chief `openai/gpt-oss-120b`, scout `qwen/qwen3.8-27b`, auditor `openai/gpt-oss-20b` | Roles can use separate models and rate-limit buckets |
| `openrouter` | `openai/gpt-4.1-mini` | OpenAI-compatible |
| `anthropic` | `claude-sonnet-5` | Messages API |
| `liquid` | `LIQUID_MODEL` | Same path as the librarian |
| `mock` | rule-based | Used automatically when `MOCK=1` |

Override the shared model with `LLM_MODEL`. On Groq, `LLM_SCOUT_MODEL` and `LLM_AUDITOR_MODEL` override the per-role defaults. The OpenAI-compatible client waits on `x-ratelimit-remaining-tokens` before a call that would not fit.

The librarian uses `LIQUID_BASE_URL` and `LIQUID_MODEL`. A localhost URL on port 11434 talks to Ollama. Any other base URL uses the OpenAI-compatible client and `LIQUID_API_KEY`.

### Tools and store

- **Nimble** (`lethe/tools/nimble.py`, `nimble_api.py`): `POST https://sdk.nimbleway.com/v2/search` and `/extract`. Without `NIMBLE_API_KEY`, or when `MOCK=1`, scouts replay `fixtures/nimble/listings.json`. The fixture market changes by cycle: new comps appear, some prices drop, some listings sell, and `facebook.com` / `craigslist.org` always return 403.
- **RawTree** (`lethe/store/rawtree.py`, `rawtree_sql.py`): append-only tables `lethe_events` and `lethe_facts`. Tables are created on first insert. Reads are ClickHouse-style SQL through `POST /v1/query`. See `rawtree/README.md`.
- **Local JSONL** (`lethe/store/local.py`): mock stand-in that writes `.lethe_state/events.jsonl` and `facts.jsonl` and reimplements the same queries in Python.
- **FLUX** (`lethe/tools/flux.py`): a client for Black Forest Labs image generation, plus a mock SVG writer. The pricing loop does not call it.

### Dashboard and baseline

`dashboard/app.py` is a FastAPI app that serves `dashboard/static/index.html` and proxies store queries. The page polls every 5 seconds and shows run stats, a unit board, input tokens per LLM call (Lethe vs the naive baseline), fact lifecycle counts, a memory feed, and lessons.

`baseline/naive_agent.py` runs the same mission with an append-only history. It logs token counts under `agent="naive"` and run id `naive-<RUN_ID>` so the dashboard can plot both series. It stops at `--steps` (default 24) or when a prompt would exceed `--max-tokens` (default 120,000). Page text is truncated to `NAIVE_PAGE_TOKENS` (default 350).

## Setup

Python 3.12 was used to verify the commands below. The repo does not pin a Python version.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

`.env.example` sets `MOCK=1`, so a first run needs no API keys. Settings are loaded from the environment and from `.env` at the repository root.

### Environment variables

Names only. Do not commit real values.

| Variable | Role |
|---|---|
| `MOCK` | `1` (default) runs offline. `0` enables live providers. |
| `RUN_ID` | Isolates one run in the store. Default `dev`. |
| `CYCLE_INTERVAL_SECONDS` | Sleep between cycles. Default `120`. |
| `TOKEN_BUDGET` | Max estimated input tokens per LLM call. Default `6000`. |
| `MAX_CONCURRENT_SCOUTS` | Parallel scout cap. Default `3`. |
| `UNITS_LIMIT` | How many inventory rows to load. Default `4`. The CSV has 10 units. |
| `MISSION_FILE` | Mission YAML path relative to the repo root. Default `missions/rv_pricing.yaml`. |
| `STATE_DIR` | Local JSONL directory. Default `.lethe_state`. |
| `LLM_PROVIDER` | `openai`, `groq`, `anthropic`, `openrouter`, `liquid`, or `mock`. |
| `LLM_MODEL` | Optional model override for Chief / Scout / Auditor. |
| `LLM_SCOUT_MODEL` | Optional Groq scout model. |
| `LLM_AUDITOR_MODEL` | Optional Groq auditor model. |
| `OPENAI_API_KEY` | Required for live `openai`. |
| `GROQ_API_KEY` | Required for live `groq`. |
| `ANTHROPIC_API_KEY` | Required for live `anthropic`. |
| `OPENROUTER_API_KEY` | Required for live `openrouter`. |
| `LIQUID_BASE_URL` | Librarian endpoint. Default `http://localhost:11434`. |
| `LIQUID_MODEL` | Default `hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF`. |
| `LIQUID_API_KEY` | Used when the librarian is not on local Ollama. |
| `NIMBLE_API_KEY` | Live web search and extract. Missing key falls back to fixtures. |
| `RAWTREE_API_KEY` | Live state store. Missing key falls back to local JSONL. |
| `RAWTREE_API_URL` | Default `https://api.rawtree.com`. |
| `TINYBIRD_TOKEN` | Accepted as a fallback if `RAWTREE_API_KEY` is empty. |
| `BFL_API_KEY` | Used only by the unused FLUX client. |
| `NAIVE_PAGE_TOKENS` | Page slice size for the naive baseline. Default `350`. |
| `INVENTORY_FILE` | Present in settings, unused. Inventory path comes from the mission YAML. |

When `MOCK=0`, Nimble and RawTree still fall back to their offline stand-ins if the matching key is empty. The Chief / Scout / Auditor provider does **not** fall back: a live provider with a missing key will fail the call.

### Run

From the repository root:

```bash
.venv/bin/python -m lethe.runtime.main once       # one cycle, prints the ledger
.venv/bin/python -m lethe.runtime.main run        # loop until Ctrl-C or SIGTERM
.venv/bin/python -m lethe.runtime.main resume     # same as run: boots from the store
.venv/bin/python -m lethe.runtime.main status     # config, run_stats, current ledger
.venv/bin/python -m lethe.runtime.main reset      # delete the local JSONL directory
.venv/bin/python -m baseline.naive_agent --steps 24
.venv/bin/uvicorn dashboard.app:app --port 8000   # http://localhost:8000
.venv/bin/python -m pytest -q
MOCK=1 .venv/bin/python evals/run_eval.py
MOCK=1 .venv/bin/python eval/scaling_benchmark.py
MOCK=1 .venv/bin/python scripts/profile.py
```

`once`, `run`, `resume`, and `status` accept `--quiet` to hide per-event console lines.

To resume after a hard kill:

```bash
RUN_ID=demo .venv/bin/python -m lethe.runtime.main run
# in another terminal:
kill -9 $(pgrep -f "lethe.runtime.main run")
RUN_ID=demo .venv/bin/python -m lethe.runtime.main resume
```

Look for a `resumed` event. Resume restores the last completed `ledger_snapshot`. Work from an in-flight cycle is not replayed.

### Live mode

1. Set `MOCK=0`.
2. Set `LLM_PROVIDER` and the matching API key.
3. Optionally set `NIMBLE_API_KEY` for live listings.
4. Optionally set `RAWTREE_API_KEY` for RawTree. Otherwise state stays in local JSONL.
5. For the librarian, run Ollama and pull the model in `LIQUID_MODEL`, or point `LIQUID_BASE_URL` at a hosted OpenAI-compatible endpoint and set `LIQUID_API_KEY`.

```bash
MOCK=0 RUN_ID=demo LLM_PROVIDER=groq .venv/bin/python -m lethe.runtime.main run
```

Use a new `RUN_ID` when you want a clean RawTree history. RawTree writes are append-only.

## Run with Docker

Run the offline runtime and dashboard with one command. No API keys are needed.

```bash
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). The health check is at [http://localhost:8000/health](http://localhost:8000/health). Use `LETHE_PORT=8001 docker compose up --build` if port 8000 is taken.

`docker compose down` stops the containers and keeps the runtime state in a Docker volume. `docker compose down -v` also deletes that state.

## Project layout

Commands in this README are run from the repository root. That is the tree the root tests, dashboard, and `python -m lethe.runtime.main` import.

```
.
├── README.md
├── requirements.txt
├── .env.example
├── baseline/naive_agent.py      append-everything baseline
├── dashboard/                   FastAPI app and static UI
├── data/inventory.csv           seed units (U01 to U10)
├── fixtures/nimble/listings.json
├── missions/rv_pricing.yaml     sample mission
├── rawtree/README.md            table layout and example SQL
├── tests/                       GC rules, context budget, resume, eval checks
├── evals/                       offline eval and latency suite
├── eval/                        scaling benchmark and timestamped results
├── scripts/profile.py           cProfile run for store and GC paths
├── .github/workflows/ci.yml     pytest, MOCK=1 eval, and scaling smoke on push and pull request
└── lethe/                       importable package
    ├── config.py
    ├── models.py
    ├── agents/                  chief, scout, auditor
    ├── llm/                     provider interface, mock, OpenAI-compat, Anthropic, Ollama
    ├── memory/                  librarian, context assembly, price stats
    ├── runtime/                 CLI, cycle loop, events, mission loading
    ├── store/                   RawTree client, SQL, local JSONL
    └── tools/                   Nimble client and unused FLUX client
```

The repository also contains a nested snapshot under `lethe/` (`lethe/lethe/`, `lethe/tests/`, `lethe/dashboard/`, and related files). `pytest` from the root collects both `tests/` and `lethe/tests/`. Prefer the root tree when running or reading the current code: several root modules have later fixes that the nested copy does not.

## Evaluation

The offline suite is `evals/run_eval.py`. It runs with `MOCK=1` and needs no API keys. Token counts are prompt estimates from the mock provider. Latency figures are wall-clock measurements from the run that wrote `evals/results/eval_summary.md`.

Reproduce the committed numbers with:

```bash
MOCK=1 python evals/run_eval.py
```

Workload: 4 Lethe cycles, 24 naive steps, 4 units, `TOKEN_BUDGET=6000`.

| series | calls | first | final | p50 | p95 | max | calls <= budget | budget compliance |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Lethe | 57 | 883 | 3245 | 583 | 3224.2 | 3304 | 57 | yes |
| Naive | 24 | 532 | 10045 | 5287 | 9477.3 | 10045 | 13 | no |

Lethe fact lifecycle over those 4 cycles: created 36, promoted 30, superseded 4, contradicted 8, evicted 0, expired 0, active at end 30.

Memory, contradiction, and recovery checks: pass rate 6/6.

| stored facts | lookup p50 ms | lookup p95 ms | assemble p50 ms | assemble p95 ms | lookup+assemble p50 ms | lookup+assemble p95 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1.201 | 1.235 | 2.114 | 2.161 | 3.312 | 3.382 |
| 1000 | 12.173 | 13.068 | 13.093 | 13.253 | 25.292 | 26.301 |
| 5000 | 61.072 | 74.768 | 59.313 | 62.448 | 120.628 | 134.289 |

The same tables are in `evals/results/eval_summary.md`. Machine-readable output is in `evals/results/eval_summary.json`.

## Scaling benchmark

`eval/scaling_benchmark.py` measures the local JSONL store on CPU with `MOCK=1`. It needs no API keys. A fixed seed (`42`) builds synthetic facts, then a long horizon of price updates, sold-listing contradictions, TTL expiry, and low-confidence eviction. After that horizon the script scores retrieval precision and recall against the seeded gold facts, scores stale-fact eviction accuracy, and records p50 and p95 `active_facts` query latency.

```bash
MOCK=1 python eval/scaling_benchmark.py
MOCK=1 python eval/scaling_benchmark.py --smoke
MOCK=1 python scripts/profile.py
```

`--smoke` uses store sizes 20 and 40 and is the CI path. The full run uses 100, 1,000, and 10,000 seeded entries. Each full run writes a timestamped JSON file under `eval/results/`.

The table below is from the offline `MOCK=1` run that wrote `eval/results/scaling_benchmark_20261230T191410Z.json`. Hardware: Linux x86_64, Intel Xeon Processor, 4 CPUs, Python 3.12.3. Query latency is wall-clock time for `LocalStore.active_facts` after the horizon, 40 iterations per size. All three sizes finished.

| store size | retrieval precision | retrieval recall | stale-fact eviction accuracy | query p50 ms | query p95 ms |
|---:|---:|---:|---:|---:|---:|
| 100 | 1.000 | 1.000 | 1.000 | 0.344 | 0.411 |
| 1000 | 1.000 | 1.000 | 1.000 | 1.977 | 2.320 |
| 10000 | 1.000 | 1.000 | 1.000 | 26.923 | 28.080 |

`scripts/profile.py` runs cProfile over store lookups, librarian updates, contradiction, GC sweep, and audit eviction. That profile showed `LocalStore.active_facts` rebuilding every fact from `facts.jsonl` on each query, with most of the time in JSON decoding and timestamp parsing. The store now keeps the latest fact map until `facts.jsonl` changes, builds `Fact` objects only for the latest row of each id, and compares parsed timestamps when choosing that row. Timestamp parsing uses `datetime.fromisoformat` before falling back to the previous parser. Query results are unchanged.

The full benchmark was run before the lookup cache (`eval/results/scaling_benchmark_20261230T190358Z.json`) and again after the timestamp comparison fix. Measured query p95:

| store size | p95 ms before | p95 ms after |
|---:|---:|---:|
| 100 | 6.868 | 0.411 |
| 1000 | 110.443 | 2.320 |
| 10000 | 1116.412 | 28.080 |

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite forces `MOCK=1`. `python -m pytest -q` currently reports 33 passed. It covers:

- fact create, supersede, promote, contradict-and-cascade, audit eviction, and TTL expiry
- conflicting price updates, sold-listing cascade after a price change, and low-confidence eviction
- context staying under budget, ranking task units first, and truncating a huge ledger
- resume after a process drop, Finding Card size, and the per-call token budget
- the offline eval check functions and `evals/run_eval.py --ci`
- the scaling benchmark smoke path
- local store latest-row selection, mixed timestamps, and cache invalidation

GitHub Actions workflow `.github/workflows/ci.yml` runs on push to `main` and on pull request. It installs `requirements.txt` on Python 3.12, runs `python -m pytest -q`, then `MOCK=1 python evals/run_eval.py --ci`, then `MOCK=1 python eval/scaling_benchmark.py --smoke`. Live Nimble, Groq, Ollama, RawTree, and FLUX paths are not covered by these tests.

## Limitations

- The sample mission is used-vehicle pricing. Other jobs need a new YAML file, inventory, fixtures or live sources, and auditor rules that match that domain.
- `MOCK=1` uses a rule-based LLM. Token counts are estimates of the prompt that would have been sent. They are useful for comparing Lethe with the naive baseline. They are not live-provider usage numbers.
- Live extraction quality depends on the chosen model and on Nimble page content. The auditor can reject comps with missing year, price, or a bad model match.
- Region checks use a state adjacency list, not a mile radius. The sample mission sets `region_strict: false`, so out-of-region comps can still be accepted.
- `radius_miles` is stored on the mission and copied into ledger constraints. The auditor does not compute distance from it.
- The dashboard cost figure is an estimate: `$0.40` per million input tokens and `$1.60` per million output tokens. It is not a bill from any provider.
- `reset` deletes the local JSONL directory. It does not clear RawTree. The live-mode guard in `reset` also references a settings field that does not exist, so use a new `RUN_ID` for RawTree instead of relying on `reset`.
- FLUX image generation is implemented as a client and is not part of the pricing cycle.
- This repository has no license file.

A sample live-cycle event log is checked in at `lethe/.lethe_state_live/`. It is a recorded run. The checked-in benchmark suite is `evals/`.
