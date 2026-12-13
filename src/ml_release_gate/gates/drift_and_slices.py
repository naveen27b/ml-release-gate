"""Gate 3: Cross-group PSI/KS covariate drift and slice-level non-regression gates."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from ml_release_gate.contracts import GateFinding, GateResult, GateStatus


def compute_psi_ks(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute Population Stability Index (PSI) and two-sample KS statistic on finite values."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 5 or len(c) < 5:
        return {"psi": 0.0, "ks_stat": 0.0, "ks_pvalue": 1.0}

    ks_res = ks_2samp(r, c)
    edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return {"psi": 0.0, "ks_stat": float(ks_res.statistic), "ks_pvalue": float(ks_res.pvalue)}

    edges[0] = -np.inf
    edges[-1] = np.inf
    r_cnt, _ = np.histogram(r, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)

    eps = 1e-6
    r_pct = np.clip(r_cnt / max(len(r), 1), eps, 1.0)
    c_pct = np.clip(c_cnt / max(len(c), 1), eps, 1.0)
    psi = float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))
    return {
        "psi": max(0.0, psi),
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
    }


class CovariateDriftGate:
    """Audits cross-group PSI/KS covariate shift relative to a reference group."""

    name = "covariate_drift"

    def __init__(
        self,
        numeric_features: Iterable[str],
        group_col: str,
        reference_group: str,
        major_psi_threshold: float = 0.25,
        max_major_drift_frac_warn: float = 0.25,
        max_major_drift_frac_block: float = 0.50,
        max_single_psi_block: float = 2.0,
    ) -> None:
        self.numeric_features = tuple(numeric_features)
        self.group_col = group_col
        self.reference_group = reference_group
        self.major_psi_threshold = float(major_psi_threshold)
        self.max_major_drift_frac_warn = float(max_major_drift_frac_warn)
        self.max_major_drift_frac_block = float(max_major_drift_frac_block)
        self.max_single_psi_block = float(max_single_psi_block)

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        df: pd.DataFrame = context["dataset"]
        ref_df = df[df[self.group_col] == self.reference_group]
        target_groups = sorted(g for g in df[self.group_col].dropna().unique() if g != self.reference_group)

        records: list[dict[str, Any]] = []
        for grp in target_groups:
            cur_df = df[df[self.group_col] == grp]
            for col in self.numeric_features:
                if col not in df.columns:
                    continue
                d = compute_psi_ks(ref_df[col].to_numpy(), cur_df[col].to_numpy())
                records.append({"group": str(grp), "feature": col, **d})

        if not records:
            return GateResult(
                gate_name=self.name,
                status=GateStatus.WARN,
                summary="No cross-group numeric comparisons available.",
                metrics={"n_comparisons": 0},
            )

        psis = np.array([r["psi"] for r in records], dtype=np.float64)
        frac_major = float(np.mean(psis >= self.major_psi_threshold))
        max_rec = max(records, key=lambda r: r["psi"])
        max_psi = float(max_rec["psi"])
        med_psi = float(np.median(psis))

        status = GateStatus.PASS
        findings: list[GateFinding] = []
        if frac_major >= self.max_major_drift_frac_block or max_psi >= self.max_single_psi_block:
            status = GateStatus.BLOCK
            findings.append(
                GateFinding(
                    code="SEVERE_COVARIATE_DRIFT",
                    severity=GateStatus.BLOCK,
                    message=(
                        f"{frac_major:.1%} of feature-group comparisons exceed PSI>={self.major_psi_threshold:.2f}; "
                        f"worst feature '{max_rec['feature']}' in '{max_rec['group']}' (PSI={max_psi:.3f}, "
                        f"KS={max_rec['ks_stat']:.3f})."
                    ),
                    details={
                        "worst_feature": max_rec["feature"],
                        "worst_group": max_rec["group"],
                        "max_psi": round(max_psi, 4),
                        "frac_major_drift": round(frac_major, 4),
                    },
                )
            )
        elif frac_major >= self.max_major_drift_frac_warn:
            status = GateStatus.WARN
            findings.append(
                GateFinding(
                    code="MODERATE_COVARIATE_DRIFT",
                    severity=GateStatus.WARN,
                    message=(
                        f"{frac_major:.1%} of comparisons exceed PSI>={self.major_psi_threshold:.2f} "
                        f"(median PSI={med_psi:.3f}, max={max_psi:.3f})."
                    ),
                    details={"frac_major_drift": round(frac_major, 4), "max_psi": round(max_psi, 4)},
                )
            )

        metrics = {
            "n_comparisons": len(records),
            "median_psi": round(med_psi, 4),
            "max_psi": round(max_psi, 4),
            "frac_major_drift": round(frac_major, 4),
            "worst_feature": max_rec["feature"],
            "worst_group": max_rec["group"],
        }
        summary = (
            f"Audited {len(records)} feature-group pairs vs '{self.reference_group}': "
            f"median PSI={med_psi:.3f}, max PSI={max_psi:.3f} ('{max_rec['feature']}' in '{max_rec['group']}'), "
            f"{frac_major:.1%} >= {self.major_psi_threshold:.2f}."
        )
        return GateResult(
            gate_name=self.name,
            status=status,
            summary=summary,
            metrics=metrics,
            findings=tuple(findings),
        )


class SliceNonRegressionGate:
    """Blocks release if candidate regresses any protected slice beyond tolerance vs baseline."""

    name = "slice_non_regression"

    def __init__(
        self,
        slice_col: str,
        max_slice_regression: float = 0.025,
        min_slice_size: int = 20,
    ) -> None:
        self.slice_col = slice_col
        self.max_slice_regression = float(max_slice_regression)
        self.min_slice_size = int(min_slice_size)

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        y_true = np.asarray(context["y_true"], dtype=int)
        p_cand = np.asarray(context["y_prob_candidate"], dtype=np.float64)
        p_base = context.get("y_prob_baseline")
        slices = np.asarray(context["slice_values"])

        if p_base is None:
            return GateResult(
                gate_name=self.name,
                status=GateStatus.PASS,
                summary="No baseline predictions provided; slice non-regression skipped.",
                metrics={"n_slices_checked": 0},
            )

        p_base_arr = np.asarray(p_base, dtype=np.float64)
        overall_base = float(roc_auc_score(y_true, p_base_arr))
        overall_cand = float(roc_auc_score(y_true, p_cand))

        status = GateStatus.PASS
        findings: list[GateFinding] = []
        slice_deltas: dict[str, float] = {}
        worst_delta = 0.0
        worst_slice = "none"

        for s_val in sorted(set(slices.tolist())):
            m = slices == s_val
            yt_s = y_true[m]
            if len(yt_s) < self.min_slice_size or len(np.unique(yt_s)) < 2:
                continue
            b_auc = float(roc_auc_score(yt_s, p_base_arr[m]))
            c_auc = float(roc_auc_score(yt_s, p_cand[m]))
            delta = c_auc - b_auc
            slice_deltas[str(s_val)] = round(delta, 4)
            if delta < worst_delta:
                worst_delta = delta
                worst_slice = str(s_val)
            if delta < -self.max_slice_regression:
                status = GateStatus.BLOCK
                findings.append(
                    GateFinding(
                        code="SLICE_REGRESSION",
                        severity=GateStatus.BLOCK,
                        message=(
                            f"Slice '{self.slice_col}={s_val}' (n={len(yt_s)}) regressed by {delta:+.4f} AUROC "
                            f"({b_auc:.4f} -> {c_auc:.4f}), exceeding tolerance -{self.max_slice_regression:.3f}."
                        ),
                        details={
                            "slice": str(s_val),
                            "n": int(len(yt_s)),
                            "baseline_auroc": round(b_auc, 4),
                            "candidate_auroc": round(c_auc, 4),
                            "delta_auroc": round(delta, 4),
                        },
                    )
                )

        metrics = {
            "n_slices_checked": len(slice_deltas),
            "overall_delta_auroc": round(overall_cand - overall_base, 4),
            "worst_slice": worst_slice,
            "worst_slice_delta_auroc": round(worst_delta, 4),
            "per_slice_delta_auroc": slice_deltas,
        }
        summary = (
            f"Checked {len(slice_deltas)} slices on '{self.slice_col}': overall Delta AUROC="
            f"{overall_cand - overall_base:+.4f}, worst slice '{worst_slice}' ({worst_delta:+.4f})."
        )
        return GateResult(
            gate_name=self.name,
            status=status,
            summary=summary,
            metrics=metrics,
            findings=tuple(findings),
        )
