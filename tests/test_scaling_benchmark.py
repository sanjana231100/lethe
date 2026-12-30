"""Smoke coverage for the offline scaling benchmark."""
from __future__ import annotations

from pathlib import Path

from eval.scaling_benchmark import main, percentile


def test_percentile_matches_median():
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0


def test_scaling_benchmark_smoke_exits_zero(tmp_path):
    out = tmp_path / "results"
    code = main(["--smoke", "--out-dir", str(out), "--sizes", "12"])
    assert code == 0
    written = list(Path(out).glob("scaling_benchmark_*.json"))
    assert len(written) == 1
    text = written[0].read_text()
    assert "MOCK=1" in text
    assert '"seed": 42' in text
