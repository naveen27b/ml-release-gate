"""Tests for immutable contracts, deterministic hashing, and tamper-evident SQLite lineage ledger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from ml_release_gate import (
    AssetManifest,
    GateResult,
    GateStatus,
    LineageLedger,
    ReleaseDecision,
    canonical_json_hash,
    hash_dataframe,
    hash_file,
)


def _sample_decision(run_id: str, version: str, status: GateStatus = GateStatus.PASS) -> ReleaseDecision:
    manifest = AssetManifest(
        asset_name="test_model",
        asset_version=version,
        dataset_name="test_ds",
        dataset_fingerprint="a" * 64,
        model_fingerprint="b" * 64,
        config_fingerprint="c" * 64,
        git_commit="abc1234",
    )
    return ReleaseDecision(
        run_id=run_id,
        timestamp_utc="2026-12-13T12:00:00Z",
        manifest=manifest,
        decision=status,
        gate_results=(GateResult("dummy_gate", status, "all good", {"x": 1}),),
        duration_ms=4.2,
    )


def test_canonical_json_and_dataframe_hashing_are_deterministic(tmp_path: Path) -> None:
    h1 = canonical_json_hash({"b": 2, "a": [1, 3]})
    h2 = canonical_json_hash({"a": [1, 3], "b": 2})
    assert h1 == h2

    df1 = pd.DataFrame({"x": [1.0, 2.0, 3.0], "g": ["A", "B", "A"]}, index=[10, 20, 30])
    df2 = pd.DataFrame({"x": [1.0, 2.0, 3.0], "g": ["A", "B", "A"]}, index=[0, 1, 2])
    df3 = pd.DataFrame({"x": [1.0, 2.0, 3.5], "g": ["A", "B", "A"]})
    assert hash_dataframe(df1) == hash_dataframe(df2)
    assert hash_dataframe(df1) != hash_dataframe(df3)

    fp = tmp_path / "artifact.bin"
    fp.write_bytes(b"hello-ml-asset" * 1000)
    assert len(hash_file(fp, chunk_size=128)) == 64
    assert hash_file(fp, chunk_size=128) == hash_file(fp, chunk_size=4096)


def test_ledger_append_query_and_tamper_detection(tmp_path: Path) -> None:
    db = tmp_path / "lineage.db"
    ledger = LineageLedger(db)

    ledger.record(_sample_decision("run-1", "v1.0", GateStatus.PASS))
    ledger.record(_sample_decision("run-2", "v1.1", GateStatus.BLOCK))

    runs = ledger.list_runs()
    assert len(runs) == 2
    assert runs[0]["run_id"] == "run-2"
    assert runs[1]["run_id"] == "run-1"

    rec = ledger.get_run("run-1")
    assert rec is not None
    assert rec["decision"] == "PASS"

    ok, count, _ = ledger.verify_chain()
    assert ok is True
    assert count == 2

    # Tamper directly with stored payload in SQLite: verify_chain MUST catch it
    with sqlite3.connect(str(db)) as con:
        con.execute("UPDATE release_runs SET payload_json = replace(payload_json, 'BLOCK', 'PASS') WHERE run_id = 'run-2'")

    ok2, _, msg = ledger.verify_chain()
    assert ok2 is False
    assert "tamper" in msg.lower()


def test_frozen_contracts_prevent_mutation() -> None:
    dec = _sample_decision("run-immut", "v1.0")
    with pytest.raises(Exception):
        dec.decision = GateStatus.BLOCK  # type: ignore[misc]
    assert dec.exit_code == 0
    md = dec.to_markdown()
    assert "ML Release Gate Audit Card" in md
    assert "`PASS`" in md
