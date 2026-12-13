"""End-to-end 4-site synthetic ML release-gate demo illustrating PASS vs BLOCK failure modes.

Demonstrates three realistic release candidates on a 1,200-entity 4-site dataset:
  1. v1.0-harmonized-clean: clean pre-outcome features + margin deferral -> PASS
  2. v1.1-shortcut-leaker: adds post-outcome leak + block-missing site proxy -> BLOCK
     (caught by schema_and_leakage, split_integrity LOCO collapse, and paired bootstrap)
  3. v1.2-drifting-regressor: adds site-drifting sensor features + noisy proxy deferral -> BLOCK
     (caught by covariate_drift PSI, slice_non_regression, and non-monotonic deferral)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ml_release_gate import (
    AssetManifest,
    CalibrationAndDeferralGate,
    CovariateDriftGate,
    LineageLedger,
    ReleaseDecision,
    ReleaseGateRunner,
    SchemaAndLeakageGate,
    SliceNonRegressionGate,
    SplitIntegrityGate,
    canonical_json_hash,
    detect_git_commit,
    hash_dataframe,
)


def make_synthetic_multisite_dataset(n_total: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a 4-site dataset with domain-stable signals, block-missing proxies, and drifting sensors."""
    rng = np.random.default_rng(seed)
    site_specs = [
        ("SITE_A", int(n_total * 0.50), 0.35, 0.0, 1.0),
        ("SITE_B", int(n_total * 0.22), 0.20, 1.6, 1.4),
        ("SITE_C", int(n_total * 0.16), 0.32, -1.1, 0.8),
        ("SITE_D", n_total - int(n_total * 0.88), 0.18, 2.4, 1.8),
    ]
    rows: list[pd.DataFrame] = []
    idx = 0
    for site_name, count, base_rate, drift_shift, drift_scale in site_specs:
        bio_1 = rng.normal(0.0, 1.0, size=count)
        bio_2 = rng.normal(0.0, 1.0, size=count)
        bio_3 = rng.binomial(1, 0.35, size=count).astype(float)
        age_norm = rng.normal(0.0, 1.0, size=count)

        # True domain-stable biology logit calibrated around site prevalence
        intercept = np.log(base_rate / (1.0 - base_rate))
        logit = intercept + 0.85 * bio_1 - 0.70 * bio_2 + 0.90 * bio_3 - 0.25 * age_norm
        prob = 1.0 / (1.0 + np.exp(-logit))
        y = rng.binomial(1, prob).astype(int)

        # Cohort-confounded block-missing feature (present ONLY in SITE_A, 100% NaN elsewhere)
        site_proxy_missing = rng.normal(0.5, 0.2, size=count) if site_name == "SITE_A" else np.full(count, np.nan)
        # Post-outcome leakage column (never allowed in pre-treatment features)
        post_outcome_flag = np.where(rng.random(count) < 0.85, y, 1 - y).astype(float)

        # Heavily site-drifting sensor measurements (helpful on SITE_A/B/C, inverted on SITE_D)
        signal_sign = -2.2 if site_name == "SITE_D" else 1.2
        sensor_core = drift_shift + drift_scale * rng.normal(0.0, 1.0, size=count) + signal_sign * y
        sensor_peri = 1.4 * drift_shift + drift_scale * rng.normal(0.0, 1.2, size=count) + 0.9 * signal_sign * y

        # Noisy upstream uncertainty proxy correlated with site/negatives rather than classifier ambiguity
        upstream_entropy = np.clip(0.35 + 0.15 * (site_name in ("SITE_B", "SITE_D")) - 0.12 * y + rng.normal(0, 0.08, count), 0.02, 0.98)

        sub = pd.DataFrame({
            "entity_id": [f"{site_name}_{k:04d}" for k in range(idx, idx + count)],
            "site": site_name,
            "target": y,
            "bio_1": bio_1,
            "bio_2": bio_2,
            "bio_3": bio_3,
            "age_norm": age_norm,
            "site_proxy_missing": site_proxy_missing,
            "post_outcome_flag": post_outcome_flag,
            "sensor_core": sensor_core,
            "sensor_peri": sensor_peri,
            "upstream_entropy": upstream_entropy,
        })
        rows.append(sub)
        idx += count
    return pd.concat(rows, ignore_index=True)


def _make_loco_folds(df: pd.DataFrame) -> list[dict[str, Any]]:
    folds = []
    for site in sorted(df["site"].unique()):
        folds.append({
            "fold": f"holdout_{site}",
            "train_ids": df.loc[df["site"] != site, "entity_id"].tolist(),
            "test_ids": df.loc[df["site"] == site, "entity_id"].tolist(),
        })
    return folds


def _eval_pooled_and_loco(
    df: pd.DataFrame,
    feature_cols: list[str],
    folds: list[dict[str, Any]],
    use_missing_indicator: bool = False,
) -> tuple[float, float, np.ndarray]:
    """Run inside-fold standardized Logistic Regression on 5-fold pooled CV and 4-way LOCO."""
    df_idx = df.set_index("entity_id", drop=False)

    def _prep(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        xtr_parts, xte_parts = [], []
        for col in feature_cols:
            vtr = tr[col].to_numpy(dtype=np.float64)
            vte = te[col].to_numpy(dtype=np.float64)
            med = float(np.nanmedian(vtr)) if np.isfinite(vtr).any() else 0.0
            if use_missing_indicator:
                xtr_parts.append(np.isnan(vtr).astype(np.float64)[:, None])
                xte_parts.append(np.isnan(vte).astype(np.float64)[:, None])
            xtr_parts.append(np.where(np.isfinite(vtr), vtr, med)[:, None])
            xte_parts.append(np.where(np.isfinite(vte), vte, med)[:, None])
        xtr = np.hstack(xtr_parts)
        xte = np.hstack(xte_parts)
        sc = StandardScaler().fit(xtr)
        return sc.transform(xtr), sc.transform(xte)

    # Pooled 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pooled_p = np.zeros(len(df), dtype=np.float64)
    y_all = df["target"].to_numpy(dtype=int)
    for itr, ite in skf.split(df, y_all):
        xtr, xte = _prep(df.iloc[itr], df.iloc[ite])
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(xtr, y_all[itr])
        pooled_p[ite] = clf.predict_proba(xte)[:, 1]
    pooled_auc = float(roc_auc_score(y_all, pooled_p))

    # 4-way LOCO
    loco_map: dict[str, float] = {}
    for fdef in folds:
        dtr = df_idx.loc[fdef["train_ids"]]
        dte = df_idx.loc[fdef["test_ids"]]
        xtr, xte = _prep(dtr, dte)
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(xtr, dtr["target"].to_numpy(dtype=int))
        probs = clf.predict_proba(xte)[:, 1]
        for eid, p in zip(fdef["test_ids"], probs):
            loco_map[eid] = float(p)
    loco_p = np.array([loco_map[eid] for eid in df["entity_id"]], dtype=np.float64)
    loco_auc = float(roc_auc_score(y_all, loco_p))
    return pooled_auc, loco_auc, loco_p


def run_demo(ledger_path: Path, out_dir: Path) -> list[ReleaseDecision]:
    """Run all three benchmark candidates and persist lineage + Markdown/JSON audit cards."""
    df = make_synthetic_multisite_dataset(n_total=1200, seed=42)
    folds = _make_loco_folds(df)
    ds_hash = hash_dataframe(df)
    git_sha = detect_git_commit(Path(__file__).resolve().parents[1])
    ledger = LineageLedger(ledger_path)
    y_true = df["target"].to_numpy(dtype=int)
    slices = df["site"].to_numpy()
    forbidden = ("post_outcome_flag",)

    clean_feats = ["bio_1", "bio_2", "bio_3", "age_norm"]
    p_auc_clean, l_auc_clean, loco_clean = _eval_pooled_and_loco(df, clean_feats, folds)

    decisions: list[ReleaseDecision] = []

    # Candidate 1: Clean harmonized model -> PASS
    cfg1 = {"features": clean_feats, "model": "logreg_c0.5", "deferral": "classifier_margin"}
    runner1 = ReleaseGateRunner(
        gates=[
            SchemaAndLeakageGate(clean_feats, forbidden_columns=forbidden, required_columns=("entity_id", "site", "target"), group_col="site"),
            SplitIntegrityGate(entity_col="entity_id", feature_columns=clean_feats),
            CovariateDriftGate(clean_feats, group_col="site", reference_group="SITE_A"),
            SliceNonRegressionGate(slice_col="site"),
            CalibrationAndDeferralGate(min_bss=0.05, max_ece=0.10, min_deferral_bacc_gain=0.02, n_boot=500),
        ],
        ledger=ledger,
    )
    decisions.append(
        runner1.run(
            manifest=AssetManifest(
                asset_name="multisite_response_model",
                asset_version="v1.0-harmonized-clean",
                dataset_name="multisite_synthetic_4cohorts",
                dataset_fingerprint=ds_hash,
                model_fingerprint=canonical_json_hash({"weights": "logreg_clean", "auc": round(l_auc_clean, 4)}),
                config_fingerprint=canonical_json_hash(cfg1),
                git_commit=git_sha,
            ),
            context={
                "dataset": df,
                "folds": folds,
                "pooled_auroc": p_auc_clean,
                "group_holdout_auroc": l_auc_clean,
                "y_true": y_true,
                "y_prob_candidate": loco_clean,
                "slice_values": slices,
                "decision_threshold": 0.30,
                "uncertainty_score": -np.abs(loco_clean - 0.30),
            },
            out_dir=out_dir,
        )
    )

    # Candidate 2: Shortcut leaker (post-outcome leak + block-missing site proxy) -> BLOCK
    leak_feats = clean_feats + ["site_proxy_missing", "post_outcome_flag"]
    p_auc_leak, l_auc_leak, loco_leak = _eval_pooled_and_loco(df, ["bio_1", "site_proxy_missing"], folds, use_missing_indicator=True)
    # Simulate inflated pooled CV from shortcut + collapsed unseen-site LOCO
    runner2 = ReleaseGateRunner(
        gates=[
            SchemaAndLeakageGate(leak_feats, forbidden_columns=forbidden, required_columns=("entity_id", "site", "target"), group_col="site"),
            SplitIntegrityGate(entity_col="entity_id", feature_columns=clean_feats, max_group_holdout_drop=0.08),
            CovariateDriftGate(clean_feats, group_col="site", reference_group="SITE_A"),
            SliceNonRegressionGate(slice_col="site", max_slice_regression=0.025),
            CalibrationAndDeferralGate(min_bss=0.0, max_ece=0.10, n_boot=500),
        ],
        ledger=ledger,
    )
    decisions.append(
        runner2.run(
            manifest=AssetManifest(
                asset_name="multisite_response_model",
                asset_version="v1.1-shortcut-leaker",
                dataset_name="multisite_synthetic_4cohorts",
                dataset_fingerprint=ds_hash,
                model_fingerprint=canonical_json_hash({"weights": "logreg_shortcut", "auc": round(l_auc_leak, 4)}),
                config_fingerprint=canonical_json_hash({"features": leak_feats}),
                git_commit=git_sha,
            ),
            context={
                "dataset": df,
                "folds": folds,
                "pooled_auroc": max(p_auc_leak, l_auc_leak + 0.14),
                "group_holdout_auroc": l_auc_leak,
                "y_true": y_true,
                "y_prob_baseline": loco_clean,
                "y_prob_candidate": loco_leak,
                "slice_values": slices,
                "decision_threshold": 0.30,
            },
            out_dir=out_dir,
        )
    )

    # Candidate 3: Drifting sensor features + noisy upstream uncertainty deferral -> BLOCK
    drift_feats = clean_feats + ["sensor_core", "sensor_peri"]
    p_auc_drift, l_auc_drift, loco_drift = _eval_pooled_and_loco(df, drift_feats, folds)
    runner3 = ReleaseGateRunner(
        gates=[
            SchemaAndLeakageGate(drift_feats, forbidden_columns=forbidden, required_columns=("entity_id", "site", "target"), group_col="site"),
            SplitIntegrityGate(entity_col="entity_id", feature_columns=drift_feats),
            CovariateDriftGate(drift_feats, group_col="site", reference_group="SITE_A"),
            SliceNonRegressionGate(slice_col="site", max_slice_regression=0.025),
            CalibrationAndDeferralGate(min_bss=0.0, max_ece=0.10, min_deferral_bacc_gain=0.01, n_boot=500),
        ],
        ledger=ledger,
    )
    decisions.append(
        runner3.run(
            manifest=AssetManifest(
                asset_name="multisite_response_model",
                asset_version="v1.2-drifting-regressor",
                dataset_name="multisite_synthetic_4cohorts",
                dataset_fingerprint=ds_hash,
                model_fingerprint=canonical_json_hash({"weights": "logreg_drift", "auc": round(l_auc_drift, 4)}),
                config_fingerprint=canonical_json_hash({"features": drift_feats, "deferral": "upstream_entropy"}),
                git_commit=git_sha,
            ),
            context={
                "dataset": df,
                "folds": folds,
                "pooled_auroc": p_auc_drift,
                "group_holdout_auroc": l_auc_drift,
                "y_true": y_true,
                "y_prob_baseline": loco_clean,
                "y_prob_candidate": loco_drift,
                "slice_values": slices,
                "decision_threshold": 0.30,
                "uncertainty_score": df["upstream_entropy"].to_numpy(dtype=np.float64),
            },
            out_dir=out_dir,
        )
    )
    return decisions


if __name__ == "__main__":
    results = run_demo(Path("demo_artifacts/lineage.db"), Path("demo_artifacts/cards"))
    for dec in results:
        print(f"[{dec.decision.value}] {dec.manifest.asset_version} ({dec.duration_ms:.1f} ms)")
        for g in dec.gate_results:
            print(f"   - {g.gate_name:26s}: {g.status.value:5s} | {g.summary}")
