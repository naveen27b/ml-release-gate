"""Gate 4: Calibration, paired stratified bootstrap significance, and selective deferral."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from ml_release_gate.contracts import GateFinding, GateResult, GateStatus


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(yt), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return float(ece)


def compute_brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Return (brier_score, brier_skill_score) relative to climatology base-rate predictor."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp))
    p_bar = float(np.mean(yt))
    brier_ref = p_bar * (1.0 - p_bar)
    bss = 1.0 - (brier / brier_ref) if brier_ref > 1e-12 else 0.0
    return brier, float(bss)


def paired_stratified_bootstrap_auroc(
    y_true: np.ndarray,
    prob_baseline: np.ndarray,
    prob_candidate: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired stratified bootstrap for Delta AUROC = AUROC(candidate) - AUROC(baseline)."""
    yt = np.asarray(y_true, dtype=int)
    pb = np.asarray(prob_baseline, dtype=np.float64)
    pc = np.asarray(prob_candidate, dtype=np.float64)
    auc_b = float(roc_auc_score(yt, pb))
    auc_c = float(roc_auc_score(yt, pc))
    obs = auc_c - auc_b

    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs[b] = float(roc_auc_score(yt[idx], pc[idx]) - roc_auc_score(yt[idx], pb[idx]))

    p_two = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return {
        "auroc_baseline": round(auc_b, 4),
        "auroc_candidate": round(auc_c, 4),
        "delta_auroc": round(obs, 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_value": round(p_two, 4),
    }


def compute_selective_deferral_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty_score: np.ndarray,
    threshold: float = 0.5,
    coverages: tuple[float, ...] = (1.0, 0.8, 0.6),
) -> list[dict[str, float]]:
    """Defer the highest-uncertainty cases and measure accepted BAcc, AUROC, and class defer gap."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    unc = np.asarray(uncertainty_score, dtype=np.float64)
    order = np.argsort(unc, kind="mergesort")  # ascending uncertainty = most confident first

    pos_total = max(int(np.sum(yt == 1)), 1)
    neg_total = max(int(np.sum(yt == 0)), 1)
    rows: list[dict[str, float]] = []
    for cov in coverages:
        k = max(2, int(round(cov * len(yt))))
        acc_idx = order[:k]
        def_idx = order[k:]
        yt_a = yt[acc_idx]
        yp_a = yp[acc_idx]
        pred_a = (yp_a >= threshold).astype(int)
        bacc = float(balanced_accuracy_score(yt_a, pred_a)) if len(np.unique(yt_a)) == 2 else 0.5
        auc = float(roc_auc_score(yt_a, yp_a)) if len(np.unique(yt_a)) == 2 else 0.5
        def_pos = float(np.sum(yt[def_idx] == 1) / pos_total) if len(def_idx) else 0.0
        def_neg = float(np.sum(yt[def_idx] == 0) / neg_total) if len(def_idx) else 0.0
        rows.append({
            "coverage": float(cov),
            "n_accepted": int(k),
            "accepted_bacc": round(bacc, 4),
            "accepted_auroc": round(auc, 4),
            "defer_gap_pos_minus_neg": round(def_pos - def_neg, 4),
        })
    return rows


class CalibrationAndDeferralGate:
    """Checks probability calibration (BSS, ECE), paired bootstrap non-degradation, and deferral gain."""

    name = "calibration_and_deferral"

    def __init__(
        self,
        min_bss: float = 0.0,
        max_ece: float = 0.10,
        min_deferral_bacc_gain: float = 0.0,
        max_defer_gap: float = 0.25,
        n_boot: int = 1000,
        seed: int = 42,
    ) -> None:
        self.min_bss = float(min_bss)
        self.max_ece = float(max_ece)
        self.min_deferral_bacc_gain = float(min_deferral_bacc_gain)
        self.max_defer_gap = float(max_defer_gap)
        self.n_boot = int(n_boot)
        self.seed = int(seed)

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        yt = np.asarray(context["y_true"], dtype=int)
        yp = np.asarray(context["y_prob_candidate"], dtype=np.float64)
        threshold = float(context.get("decision_threshold", 0.5))

        brier, bss = compute_brier_skill_score(yt, yp)
        ece = compute_ece(yt, yp)
        auroc = float(roc_auc_score(yt, yp))
        bacc = float(balanced_accuracy_score(yt, (yp >= threshold).astype(int)))

        status = GateStatus.PASS
        findings: list[GateFinding] = []
        if bss < self.min_bss:
            status = GateStatus.BLOCK
            findings.append(
                GateFinding(
                    code="NEGATIVE_BRIER_SKILL",
                    severity=GateStatus.BLOCK,
                    message=f"Brier Skill Score ({bss:.4f}) is below minimum threshold ({self.min_bss:.2f}).",
                    details={"brier": round(brier, 4), "bss": round(bss, 4)},
                )
            )
        if ece > self.max_ece:
            status = GateStatus.BLOCK
            findings.append(
                GateFinding(
                    code="HIGH_CALIBRATION_ERROR",
                    severity=GateStatus.BLOCK,
                    message=f"Expected Calibration Error ({ece:.4f}) exceeds maximum ({self.max_ece:.2f}).",
                    details={"ece": round(ece, 4), "max_ece": self.max_ece},
                )
            )

        boot_res: dict[str, float] | None = None
        if context.get("y_prob_baseline") is not None:
            boot_res = paired_stratified_bootstrap_auroc(
                yt, context["y_prob_baseline"], yp, n_boot=self.n_boot, seed=self.seed
            )
            if boot_res["delta_auroc"] < 0.0 and boot_res["p_value"] < 0.05:
                status = GateStatus.BLOCK
                findings.append(
                    GateFinding(
                        code="STATISTICALLY_SIGNIFICANT_DEGRADATION",
                        severity=GateStatus.BLOCK,
                        message=(
                            f"Candidate significantly degrades baseline AUROC: "
                            f"Delta={boot_res['delta_auroc']:+.4f} "
                            f"(95% CI [{boot_res['ci_low']:+.4f}, {boot_res['ci_high']:+.4f}], "
                            f"p={boot_res['p_value']:.4f})."
                        ),
                        details=boot_res,
                    )
                )

        deferral_curve = None
        defer_gain = None
        if context.get("uncertainty_score") is not None:
            deferral_curve = compute_selective_deferral_curve(
                yt, yp, context["uncertainty_score"], threshold=threshold, coverages=(1.0, 0.8, 0.6)
            )
            defer_gain = deferral_curve[-1]["accepted_bacc"] - deferral_curve[0]["accepted_bacc"]
            defer_gap = abs(deferral_curve[-1]["defer_gap_pos_minus_neg"])
            if defer_gain < self.min_deferral_bacc_gain:
                status = GateStatus.BLOCK
                findings.append(
                    GateFinding(
                        code="NON_MONOTONIC_DEFERRAL",
                        severity=GateStatus.BLOCK,
                        message=(
                            f"Deferring 40% highest-uncertainty cases degraded balanced accuracy "
                            f"({deferral_curve[0]['accepted_bacc']:.4f} -> {deferral_curve[-1]['accepted_bacc']:.4f}, "
                            f"gain={defer_gain:+.4f})."
                        ),
                        details={"deferral_curve": deferral_curve},
                    )
                )
            elif defer_gap > self.max_defer_gap and status == GateStatus.PASS:
                status = GateStatus.WARN
                findings.append(
                    GateFinding(
                        code="CLASS_SKEWED_DEFERRAL",
                        severity=GateStatus.WARN,
                        message=f"60% coverage deferral gap |pos - neg|={defer_gap:.3f} exceeds {self.max_defer_gap:.2f}.",
                        details={"defer_gap": round(defer_gap, 4)},
                    )
                )

        metrics: dict[str, Any] = {
            "auroc": round(auroc, 4),
            "bacc": round(bacc, 4),
            "brier": round(brier, 4),
            "bss": round(bss, 4),
            "ece": round(ece, 4),
        }
        if boot_res is not None:
            metrics["paired_bootstrap"] = boot_res
        if defer_gain is not None:
            metrics["deferral_bacc_gain_at_60pct"] = round(defer_gain, 4)

        summary = (
            f"AUROC={auroc:.4f}, BAcc={bacc:.4f}, Brier={brier:.4f} (BSS={bss:+.4f}), ECE={ece:.4f}"
            + (f", 60% deferral BAcc gain={defer_gain:+.4f}." if defer_gain is not None else ".")
        )
        return GateResult(
            gate_name=self.name,
            status=status,
            summary=summary,
            metrics=metrics,
            findings=tuple(findings),
        )
