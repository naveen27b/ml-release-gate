"""Core immutable contracts and protocols for ml-release-gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol


class GateStatus(str, Enum):
    """Outcome of a single release gate or an aggregate release decision."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class GateFinding:
    """One structured diagnostic finding emitted by a gate."""

    code: str
    severity: GateStatus
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class GateResult:
    """Structured result returned by a ReleaseGate implementation."""

    gate_name: str
    status: GateStatus
    summary: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    findings: tuple[GateFinding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_name": self.gate_name,
            "status": self.status.value,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class AssetManifest:
    """Immutable metadata describing the ML asset under evaluation."""

    asset_name: str
    asset_version: str
    dataset_name: str
    dataset_fingerprint: str
    model_fingerprint: str
    config_fingerprint: str
    git_commit: str = "unknown"
    tags: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = dict(self.tags)
        return d


@dataclass(frozen=True)
class ReleaseDecision:
    """Final aggregated release-gate decision with full per-gate audit trail."""

    run_id: str
    timestamp_utc: str
    manifest: AssetManifest
    decision: GateStatus
    gate_results: tuple[GateResult, ...]
    duration_ms: float

    @property
    def exit_code(self) -> int:
        return 0 if self.decision == GateStatus.PASS else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp_utc": self.timestamp_utc,
            "manifest": self.manifest.to_dict(),
            "decision": self.decision.value,
            "duration_ms": round(float(self.duration_ms), 2),
            "gate_results": [g.to_dict() for g in self.gate_results],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# ML Release Gate Audit Card: `{self.manifest.asset_name}` ({self.manifest.asset_version})",
            "",
            f"- **Decision:** `{self.decision.value}`",
            f"- **Run ID:** `{self.run_id}`",
            f"- **Timestamp (UTC):** `{self.timestamp_utc}`",
            f"- **Dataset:** `{self.manifest.dataset_name}` (`{self.manifest.dataset_fingerprint[:16]}...`)",
            f"- **Model Fingerprint:** `{self.manifest.model_fingerprint[:16]}...`",
            f"- **Config Fingerprint:** `{self.manifest.config_fingerprint[:16]}...`",
            f"- **Git Commit:** `{self.manifest.git_commit}`",
            f"- **Duration:** `{self.duration_ms:.1f} ms`",
            "",
            "## Gate Results",
            "",
            "| Gate | Status | Summary |",
            "| :--- | :--- | :--- |",
        ]
        for g in self.gate_results:
            lines.append(f"| `{g.gate_name}` | **{g.status.value}** | {g.summary} |")

        findings_all = [(g.gate_name, f) for g in self.gate_results for f in g.findings]
        if findings_all:
            lines.extend(["", "## Detailed Findings", ""])
            for gname, f in findings_all:
                lines.append(f"- **[{f.severity.value}] `{gname}` / `{f.code}`:** {f.message}")
        return "\n".join(lines) + "\n"


class ReleaseGate(Protocol):
    """Protocol implemented by all pluggable release gates."""

    name: str

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        """Evaluate the gate against a shared read-only evaluation context."""
        ...
