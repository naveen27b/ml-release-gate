"""Content-addressed fingerprinting and tamper-evident SQLite lineage ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
from typing import Any, Mapping

import pandas as pd

from ml_release_gate.contracts import ReleaseDecision


def canonical_json_hash(payload: Mapping[str, Any] | list[Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for any JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream-hash a file in fixed-size chunks (O(1) memory for large artifacts)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """Compute a deterministic content fingerprint independent of row index identity."""
    h = hashlib.sha256()
    col_spec = [(str(c), str(df[c].dtype)) for c in df.columns]
    h.update(json.dumps(col_spec, separators=(",", ":")).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    h.update(row_hashes.tobytes())
    return h.hexdigest()


def detect_git_commit(repo_dir: Path | None = None) -> str:
    """Best-effort short Git commit SHA for provenance metadata."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir) if repo_dir is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class LineageLedger:
    """Append-only SQLite ledger with hash-chained audit records for ML release runs."""

    GENESIS_HASH = "0" * 64

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA foreign_keys=ON;")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS release_runs (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT UNIQUE NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    asset_name TEXT NOT NULL,
                    asset_version TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    model_fingerprint TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    git_commit TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_entry_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_asset ON release_runs (asset_name, seq_id DESC)"
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_decision ON release_runs (decision, seq_id DESC)"
            )

    @staticmethod
    def _compute_entry_hash(prev_entry_hash: str, payload_json: str) -> str:
        raw = f"{prev_entry_hash}:{payload_json}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def record(self, decision: ReleaseDecision) -> str:
        """Append a ReleaseDecision to the hash-chained ledger and return its entry_hash."""
        payload_json = json.dumps(decision.to_dict(), sort_keys=True, separators=(",", ":"))
        with self._connect() as con:
            row = con.execute(
                "SELECT entry_hash FROM release_runs ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row["entry_hash"]) if row is not None else self.GENESIS_HASH
            entry_hash = self._compute_entry_hash(prev_hash, payload_json)
            m = decision.manifest
            con.execute(
                """
                INSERT INTO release_runs (
                    run_id, timestamp_utc, asset_name, asset_version, dataset_name,
                    dataset_fingerprint, model_fingerprint, config_fingerprint,
                    git_commit, decision, duration_ms, payload_json, prev_entry_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.run_id,
                    decision.timestamp_utc,
                    m.asset_name,
                    m.asset_version,
                    m.dataset_name,
                    m.dataset_fingerprint,
                    m.model_fingerprint,
                    m.config_fingerprint,
                    m.git_commit,
                    decision.decision.value,
                    float(decision.duration_ms),
                    payload_json,
                    prev_hash,
                    entry_hash,
                ),
            )
        return entry_hash

    def list_runs(self, asset_name: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent release runs ordered newest first."""
        with self._connect() as con:
            if asset_name is not None:
                rows = con.execute(
                    """
                    SELECT seq_id, run_id, timestamp_utc, asset_name, asset_version,
                           dataset_name, decision, duration_ms, git_commit, entry_hash
                    FROM release_runs
                    WHERE asset_name = ?
                    ORDER BY seq_id DESC
                    LIMIT ?
                    """,
                    (asset_name, int(limit)),
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT seq_id, run_id, timestamp_utc, asset_name, asset_version,
                           dataset_name, decision, duration_ms, git_commit, entry_hash
                    FROM release_runs
                    ORDER BY seq_id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch the complete deserialized audit payload for a run_id."""
        with self._connect() as con:
            row = con.execute(
                "SELECT payload_json, prev_entry_hash, entry_hash FROM release_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["payload_json"])
        data["prev_entry_hash"] = row["prev_entry_hash"]
        data["entry_hash"] = row["entry_hash"]
        return data

    def verify_chain(self) -> tuple[bool, int, str]:
        """Verify cryptographic hash-chain integrity across all recorded runs in O(N)."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT seq_id, run_id, payload_json, prev_entry_hash, entry_hash "
                "FROM release_runs ORDER BY seq_id ASC"
            ).fetchall()

        expected_prev = self.GENESIS_HASH
        for row in rows:
            if row["prev_entry_hash"] != expected_prev:
                return (
                    False,
                    len(rows),
                    f"Broken chain link at seq_id={row['seq_id']} (run_id={row['run_id']})",
                )
            recomputed = self._compute_entry_hash(expected_prev, row["payload_json"])
            if recomputed != row["entry_hash"]:
                return (
                    False,
                    len(rows),
                    f"Payload tamper detected at seq_id={row['seq_id']} (run_id={row['run_id']})",
                )
            expected_prev = row["entry_hash"]

        return True, len(rows), f"Verified {len(rows)} hash-chained ledger entries cleanly."
