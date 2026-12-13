"""Tests for SchemaAndLeakageGate and SplitIntegrityGate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_release_gate import GateStatus, SchemaAndLeakageGate, SplitIntegrityGate


def test_schema_gate_blocks_forbidden_and_cohort_block_missingness() -> None:
    df = pd.DataFrame({
        "entity_id": [f"E{i}" for i in range(40)],
        "site": ["A"] * 20 + ["B"] * 20,
        "clean_feat": np.linspace(0, 1, 40),
        "block_missing_feat": [1.0] * 20 + [np.nan] * 20,
        "post_outcome": [0, 1] * 20,
    })
    gate = SchemaAndLeakageGate(
        feature_columns=("clean_feat", "block_missing_feat", "post_outcome"),
        forbidden_columns=("post_outcome",),
        required_columns=("entity_id", "site"),
        group_col="site",
    )
    res = gate.evaluate({"dataset": df})
    assert res.status == GateStatus.BLOCK
    codes = {f.code for f in res.findings}
    assert "FORBIDDEN_COLUMN_IN_FEATURES" in codes
    assert "COHORT_BLOCK_MISSINGNESS" in codes


def test_schema_gate_passes_clean_allowlist() -> None:
    df = pd.DataFrame({
        "entity_id": [f"E{i}" for i in range(40)],
        "site": ["A"] * 20 + ["B"] * 20,
        "clean_feat": np.linspace(0, 1, 40),
    })
    gate = SchemaAndLeakageGate(
        feature_columns=("clean_feat",),
        forbidden_columns=("post_outcome",),
        required_columns=("entity_id", "site"),
        group_col="site",
    )
    res = gate.evaluate({"dataset": df})
    assert res.status == GateStatus.PASS
    assert len(res.findings) == 0


def test_split_gate_catches_entity_overlap_duplicates_and_loco_collapse() -> None:
    df = pd.DataFrame({
        "entity_id": ["E0", "E1", "E2", "E3", "E4", "E5"],
        "f1": [1.0, 2.0, 3.0, 1.0, 5.0, 6.0],  # E3 duplicates E0
        "f2": [10.0, 20.0, 30.0, 10.0, 50.0, 60.0],
    })
    folds = [{"fold": "f0", "train_ids": ["E0", "E1", "E2"], "test_ids": ["E2", "E3", "E4"]}]
    gate = SplitIntegrityGate(entity_col="entity_id", feature_columns=("f1", "f2"), max_group_holdout_drop=0.08)
    res = gate.evaluate({
        "dataset": df,
        "folds": folds,
        "pooled_auroc": 0.72,
        "group_holdout_auroc": 0.55,
    })
    assert res.status == GateStatus.BLOCK
    codes = {f.code for f in res.findings}
    assert "ENTITY_LEAKAGE" in codes
    assert "DUPLICATE_FEATURE_ROW_LEAKAGE" in codes
    assert "GROUP_HOLDOUT_COLLAPSE" in codes
