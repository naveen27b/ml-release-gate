"""ml-release-gate: Automated ML asset lineage, leakage, drift, slice-regression, and deferral gating."""

from ml_release_gate.contracts import (
    AssetManifest,
    GateFinding,
    GateResult,
    GateStatus,
    ReleaseDecision,
    ReleaseGate,
)
from ml_release_gate.gates import (
    CalibrationAndDeferralGate,
    CovariateDriftGate,
    SchemaAndLeakageGate,
    SliceNonRegressionGate,
    SplitIntegrityGate,
)
from ml_release_gate.lineage import (
    LineageLedger,
    canonical_json_hash,
    detect_git_commit,
    hash_dataframe,
    hash_file,
)
from ml_release_gate.runner import ReleaseGateRunner

__all__ = [
    "AssetManifest",
    "CalibrationAndDeferralGate",
    "CovariateDriftGate",
    "GateFinding",
    "GateResult",
    "GateStatus",
    "LineageLedger",
    "ReleaseDecision",
    "ReleaseGate",
    "ReleaseGateRunner",
    "SchemaAndLeakageGate",
    "SliceNonRegressionGate",
    "SplitIntegrityGate",
    "canonical_json_hash",
    "detect_git_commit",
    "hash_dataframe",
    "hash_file",
]
