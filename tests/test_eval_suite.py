"""The offline eval suite check functions run cleanly under MOCK=1."""
from __future__ import annotations

import asyncio
from pathlib import Path

from evals.run_eval import main, percentile, restore_determinism, run_memory_checks, token_stats


def test_percentile_and_token_stats():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    stats = token_stats([100, 200, 300], budget=250)
    assert stats["first"] == 100
    assert stats["final"] == 300
    assert stats["max"] == 300
    assert stats["over_budget"] == 1
    assert stats["budget_compliance"] is False


def test_memory_checks_pass(tmp_path):
    try:
        report = asyncio.run(run_memory_checks(tmp_path))
    finally:
        restore_determinism()
    failed = [c for c in report["checks"] if not c["passed"]]
    assert failed == [], failed
    assert report["passed"] == report["total"] == 6


def test_eval_cli_ci_exits_zero(tmp_path):
    out = tmp_path / "results"
    try:
        code = main(["--ci", "--write", "--out-dir", str(out)])
    finally:
        restore_determinism()
    assert code == 0
    assert (out / "eval_summary.json").exists()
    assert (out / "eval_summary.md").exists()
    text = Path(out / "eval_summary.md").read_text()
    assert "MOCK=1" in text
    assert "Lethe vs naive input tokens" in text
