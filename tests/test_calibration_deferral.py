"""Tests for CalibrationAndDeferralGate, ECE, BSS, paired bootstrap, and selective deferral."""

from __future__ import annotations

import numpy as np

from ml_release_gate import CalibrationAndDeferralGate, GateStatus
from ml_release_gate.gates import (
    compute_brier_skill_score,
    compute_ece,
    compute_selective_deferral_curve,
    paired_stratified_bootstrap_auroc,
)


def test_calibration_and_bootstrap_metrics() -> None:
    rng = np.random.default_rng(101)
    n = 600
    x = rng.normal(0, 1.5, size=n)
    p_true = 1.0 / (1.0 + np.exp(-x))
    y = rng.binomial(1, p_true)

    brier, bss = compute_brier_skill_score(y, p_true)
    ece = compute_ece(y, p_true)
    assert brier < 0.20
    assert bss > 0.20
    assert ece < 0.06

    noisy_p = np.clip(0.5 + rng.normal(0, 0.1, size=n), 0.05, 0.95)
    boot = paired_stratified_bootstrap_auroc(y, p_true, noisy_p, n_boot=300, seed=42)
    assert boot["delta_auroc"] < -0.15
    assert boot["p_value"] < 0.01


def test_selective_deferral_distinguishes_good_margin_vs_bad_proxy() -> None:
    rng = np.random.default_rng(77)
    n = 500
    x = rng.normal(0, 1.2, size=n)
    p = 1.0 / (1.0 + np.exp(-x))
    y = rng.binomial(1, p)

    good_unc = -np.abs(p - 0.5)
    curve_good = compute_selective_deferral_curve(y, p, good_unc, threshold=0.5)
    assert curve_good[-1]["accepted_bacc"] > curve_good[0]["accepted_bacc"] + 0.05

    # Inverted uncertainty: defers the most confident predictions first -> degrades accuracy
    bad_unc = np.abs(p - 0.5)
    gate = CalibrationAndDeferralGate(min_bss=0.05, max_ece=0.10, min_deferral_bacc_gain=0.01, n_boot=200)
    res_good = gate.evaluate({"y_true": y, "y_prob_candidate": p, "decision_threshold": 0.5, "uncertainty_score": good_unc})
    res_bad = gate.evaluate({"y_true": y, "y_prob_candidate": p, "decision_threshold": 0.5, "uncertainty_score": bad_unc})
    assert res_good.status == GateStatus.PASS
    assert res_bad.status == GateStatus.BLOCK
    assert any(f.code == "NON_MONOTONIC_DEFERRAL" for f in res_bad.findings)
