"""Unit tests for nnlc_tools.extract_lateral_data."""

import subprocess
import sys

import pytest
from nnlc_tools.extract_lateral_data import resolve_jobs


class TestResolveJobs:
    def test_zero_uses_all_cpu_cores(self, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 8)
        assert resolve_jobs(0) == 8

    def test_positive_value_returned_unchanged(self):
        assert resolve_jobs(4) == 4
        assert resolve_jobs(1) == 1

    def test_negative_value_raises(self):
        with pytest.raises(ValueError, match="--jobs must be >= 0"):
            resolve_jobs(-1)


def test_cli_rejects_negative_jobs(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "nnlc_tools.extract_lateral_data", str(tmp_path), "-j", "-1"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "--jobs must be >= 0" in result.stderr
