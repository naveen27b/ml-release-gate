"""Tests for CovariateDriftGate and SliceNonRegressionGate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_release_gate import CovariateDriftGate, GateStatus, SliceNonRegressionGate
from ml_release_gate.gates import compute_psi_ks


def test_psi_ks_identifies_stable_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=500)
    same = rng.normal(0.0, 1.0, size=500)
    shifted = rng.normal(2.5, 1.0, size=500)

    d_same = compute_psi_ks(ref, same)
    d_shift = compute_psi_ks(ref, shifted)
    assert d_same["psi"] < 0.10
    assert d_shift["psi"] > 1.50
    assert d_shift["ks_stat"] > 0.60


def test_covariate_drift_gate_blocks_major_shift() -> None:
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "site": ["REF"] * 300 + ["SHIFT"] * 300,
        "stable_f": np.concatenate([rng.normal(0, 1, 300), rng.normal(0.05, 1, 300)]),
        "drifting_f": np.concatenate([rng.normal(0, 1, 300), rng.normal(3.0, 1, 300)]),
    })
    gate = CovariateDriftGate(
        numeric_features=("stable_f", "drifting_f"),
        group_col="site",
        reference_group="REF",
        max_major_drift_frac_block=0.40,
    )
    res = gate.evaluate({"dataset": df})
    assert res.status == GateStatus.BLOCK
    assert res.metrics["worst_feature"] == "drifting_f"


def test_slice_non_regression_blocks_hidden_subgroup_drop() -> None:
    rng = np.random.default_rng(21)
    n_a, n_b = 200, 100
    y_a = rng.binomial(1, 0.5, size=n_a)
    y_b = rng.binomial(1, 0.5, size=n_b)
    y_true = np.concatenate([y_a, y_b])
    slices = np.array(["SLICE_A"] * n_a + ["SLICE_B"] * n_b)

    # Baseline decent on both slices
    p_base = np.clip(0.3 + 0.4 * y_true + rng.normal(0, 0.22, len(y_true)), 0.01, 0.99)
    # Candidate improves SLICE_A strongly, but regresses SLICE_B to noise
    p_cand_a = np.clip(0.2 + 0.6 * y_a + rng.normal(0, 0.12, n_a), 0.01, 0.99)
    p_cand_b = rng.uniform(0.2, 0.8, size=n_b)
    p_cand = np.concatenate([p_cand_a, p_cand_b])

    gate = SliceNonRegressionGate(slice_col="site", max_slice_regression=0.05, min_slice_size=20)
    res = gate.evaluate({
        "y_true": y_true,
        "y_prob_baseline": p_base,
        "y_prob_candidate": p_cand,
        "slice_values": slices,
    })
    assert res.status == GateStatus.BLOCK
    assert res.metrics["worst_slice"] == "SLICE_B"
    assert any(f.code == "SLICE_REGRESSION" for f in res.findings)
