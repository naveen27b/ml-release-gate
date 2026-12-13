"""End-to-end tests for ReleaseGateRunner, multi-site demo, and CLI commands."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from ml_release_gate import GateStatus, LineageLedger
from examples.multi_site_benchmark_demo import run_demo


def test_end_to_end_multisite_demo_pass_and_block_decisions(tmp_path: Path) -> None:
    ledger_path = tmp_path / "lineage.db"
    out_dir = tmp_path / "cards"
    decisions = run_demo(ledger_path, out_dir)

    assert len(decisions) == 3
    by_ver = {d.manifest.asset_version: d for d in decisions}

    # Candidate 1: clean harmonized -> PASS
    assert by_ver["v1.0-harmonized-clean"].decision == GateStatus.PASS
    assert by_ver["v1.0-harmonized-clean"].exit_code == 0

    # Candidate 2: shortcut leaker -> BLOCK on schema_and_leakage + split_integrity
    c2 = by_ver["v1.1-shortcut-leaker"]
    assert c2.decision == GateStatus.BLOCK
    assert c2.exit_code == 1
    c2_gates = {g.gate_name: g.status for g in c2.gate_results}
    assert c2_gates["schema_and_leakage"] == GateStatus.BLOCK
    assert c2_gates["split_integrity"] == GateStatus.BLOCK

    # Candidate 3: drifting regressor + noisy deferral -> BLOCK on drift, slice regression, deferral
    c3 = by_ver["v1.2-drifting-regressor"]
    assert c3.decision == GateStatus.BLOCK
    c3_gates = {g.gate_name: g.status for g in c3.gate_results}
    assert c3_gates["covariate_drift"] == GateStatus.BLOCK
    assert c3_gates["slice_non_regression"] == GateStatus.BLOCK
    assert c3_gates["calibration_and_deferral"] == GateStatus.BLOCK

    # Audit cards written and hash-chained SQLite ledger verified
    assert (out_dir / "multisite_response_model_v1.0-harmonized-clean_audit.md").exists()
    assert (out_dir / "multisite_response_model_v1.1-shortcut-leaker_audit.json").exists()
    ok, count, _ = LineageLedger(ledger_path).verify_chain()
    assert ok is True
    assert count == 3


def test_cli_demo_history_and_verify_ledger(tmp_path: Path) -> None:
    ledger_path = tmp_path / "cli_lineage.db"
    out_dir = tmp_path / "cli_cards"
    repo_root = Path(__file__).resolve().parents[1]
    env = {"PYTHONPATH": f"{repo_root / 'src'}:{repo_root}"}

    r_demo = subprocess.run(
        [sys.executable, "-m", "ml_release_gate.cli", "demo", "--ledger-path", str(ledger_path), "--out-dir", str(out_dir)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_demo.returncode == 0, r_demo.stderr
    assert "[PASS]" in r_demo.stdout
    assert "[BLOCK]" in r_demo.stdout

    r_hist = subprocess.run(
        [sys.executable, "-m", "ml_release_gate.cli", "history", "--ledger-path", str(ledger_path)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_hist.returncode == 0
    assert "v1.0-harmonized-clean" in r_hist.stdout

    r_ver = subprocess.run(
        [sys.executable, "-m", "ml_release_gate.cli", "verify-ledger", "--ledger-path", str(ledger_path)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_ver.returncode == 0
    assert "[OK]" in r_ver.stdout
