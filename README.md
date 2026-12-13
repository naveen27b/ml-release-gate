# `ml-release-gate`

A lightweight, pure-Python library and CLI for **automated ML asset traceability, leakage auditing, cross-site drift detection, slice non-regression, and selective-deferral release gating** before promoting models or datasets.

Designed to turn recurring real-world ML failure modes (post-outcome column leakage, cohort-confounded block missingness, pooled-CV vs. unseen-site LOCO collapse, covariate drift, hidden subgroup regressions, and uncalibrated uncertainty deferral) into deterministic, testable, audit-logged release gates with zero heavy serving or orchestration dependencies.

## Architecture

```text
AssetManifest + Evaluation Context (dataset, folds, predictions, slices, uncertainty)
        │
        ▼
ReleaseGateRunner (ordered pluggable ReleaseGate protocol)
  ├── 1. SchemaAndLeakageGate      -> Allowlists, forbidden columns, cohort block-missingness
  ├── 2. SplitIntegrityGate        -> Zero entity overlap, duplicate-row check, pooled vs LOCO drop
  ├── 3. CovariateDriftGate        -> Per-feature cross-group PSI & two-sample KS shift
  ├── 4. SliceNonRegressionGate    -> Blocks hidden subgroup drops vs baseline
  └── 5. CalibrationAndDeferralGate-> Brier/BSS, ECE, paired bootstrap CI/p-value, deferral gain
        │
        ├──▶ Append-only hash-chained SQLite LineageLedger (verify-ledger in O(N))
        └──▶ Machine-readable JSON + Markdown Release Audit Card (POSIX exit code 0 / 1)
```

## Quickstart

```bash
pip install -e ".[dev]"

# Run the 3-candidate multi-site release-gate demo (creates SQLite ledger + audit cards)
ml-release-gate demo

# Inspect release history and verify tamper-evident hash chain
ml-release-gate history
ml-release-gate verify-ledger

# Run the full test suite
pytest -v
```

## Example Benchmark Output (`ml-release-gate demo`)

On a self-contained 1,200-entity, 4-site benchmark (`SITE_A` through `SITE_D`) with domain-stable signals, block-missing site proxies, post-outcome leaks, and site-drifting sensor features:

| Release Candidate | Decision | Key Gates Triggered |
| :--- | :--- | :--- |
| `v1.0-harmonized-clean` | **PASS** | All 5 gates pass (`AUROC 0.740`, `BSS +0.157`, `ECE 0.043`, max `PSI 0.100`, 60% deferral BAcc gain `+0.034`). |
| `v1.1-shortcut-leaker` | **BLOCK** | `schema_and_leakage` (1 forbidden column, 1 block-missing shortcut with `1.00` spread), `split_integrity` (pooled-to-LOCO drop `+0.140`), `slice_non_regression` (`SITE_C -0.090`), `calibration_and_deferral`. |
| `v1.2-drifting-regressor` | **BLOCK** | `covariate_drift` (`max PSI 2.465` on `sensor_peri`, `33.3% >= 0.25`), `slice_non_regression` (`SITE_D -0.277`), `calibration_and_deferral`. |

## Programmatic Usage

```python
from pathlib import Path
from ml_release_gate import (
    AssetManifest,
    CalibrationAndDeferralGate,
    CovariateDriftGate,
    LineageLedger,
    ReleaseGateRunner,
    SchemaAndLeakageGate,
    SliceNonRegressionGate,
    SplitIntegrityGate,
    canonical_json_hash,
    hash_dataframe,
)

runner = ReleaseGateRunner(
    gates=[
        SchemaAndLeakageGate(features, forbidden_columns=("post_outcome",), group_col="site"),
        SplitIntegrityGate(entity_col="entity_id", feature_columns=features),
        CovariateDriftGate(features, group_col="site", reference_group="SITE_A"),
        SliceNonRegressionGate(slice_col="site", max_slice_regression=0.025),
        CalibrationAndDeferralGate(min_bss=0.0, max_ece=0.10, min_deferral_bacc_gain=0.01),
    ],
    ledger=LineageLedger(Path("lineage.db")),
)
decision = runner.run(manifest, context, out_dir=Path("audit_cards"))
raise SystemExit(decision.exit_code)
```

## Design Principles
- **Immutable contracts:** All manifests, findings, gate results, and decisions are frozen dataclasses implementing a clean `ReleaseGate` protocol.
- **Tamper-evident SQLite lineage ledger:** Uses WAL mode, indexed parametrized queries, content-addressed dataset/config/artifact hashes, and an append-only hash chain verified in `O(N)` via `verify-ledger`.
- **Zero hidden leakage:** Split overlap, exact feature-row duplicates, block-missingness shortcuts, and pooled-vs-LOCO collapses are checked explicitly rather than assumed away.
- **Tested end-to-end:** Covered by 13 unit and CLI integration tests (`pytest -v`) running in GitHub Actions CI.
