"""Orchestrator for running ordered release gates, recording lineage, and writing audit cards."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

from ml_release_gate.contracts import (
    AssetManifest,
    GateResult,
    GateStatus,
    ReleaseDecision,
    ReleaseGate,
)
from ml_release_gate.lineage import LineageLedger


class ReleaseGateRunner:
    """Runs an ordered pipeline of ReleaseGates and persists traceable audit records."""

    def __init__(
        self,
        gates: Sequence[ReleaseGate],
        ledger: LineageLedger | None = None,
        strict_warnings: bool = False,
    ) -> None:
        self.gates = tuple(gates)
        self.ledger = ledger
        self.strict_warnings = bool(strict_warnings)

    def _aggregate_status(self, results: Sequence[GateResult]) -> GateStatus:
        statuses = {r.status for r in results}
        if GateStatus.BLOCK in statuses:
            return GateStatus.BLOCK
        if GateStatus.WARN in statuses:
            return GateStatus.BLOCK if self.strict_warnings else GateStatus.WARN
        return GateStatus.PASS

    def run(
        self,
        manifest: AssetManifest,
        context: Mapping[str, Any],
        out_dir: Path | None = None,
    ) -> ReleaseDecision:
        t0 = time.perf_counter()
        results: list[GateResult] = [gate.evaluate(context) for gate in self.gates]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        decision = ReleaseDecision(
            run_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            manifest=manifest,
            decision=self._aggregate_status(results),
            gate_results=tuple(results),
            duration_ms=elapsed_ms,
        )

        if self.ledger is not None:
            self.ledger.record(decision)

        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            stem = f"{manifest.asset_name}_{manifest.asset_version}".replace("/", "_")
            (out_path / f"{stem}_audit.json").write_text(
                json.dumps(decision.to_dict(), indent=2), encoding="utf-8"
            )
            (out_path / f"{stem}_audit.md").write_text(
                decision.to_markdown(), encoding="utf-8"
            )

        return decision
