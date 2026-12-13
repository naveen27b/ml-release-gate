"""Gate 2: Entity split-integrity, duplicate-row leakage, and pooled-vs-group-holdout collapse."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from ml_release_gate.contracts import GateFinding, GateResult, GateStatus


class SplitIntegrityGate:
    """Enforces zero entity/row leakage across train-test folds and flags LOCO collapse."""

    name = "split_integrity"

    def __init__(
        self,
        entity_col: str = "entity_id",
        feature_columns: Iterable[str] = (),
        max_duplicate_test_frac: float = 0.01,
        max_group_holdout_drop: float = 0.08,
    ) -> None:
        self.entity_col = entity_col
        self.feature_columns = tuple(feature_columns)
        self.max_duplicate_test_frac = float(max_duplicate_test_frac)
        self.max_group_holdout_drop = float(max_group_holdout_drop)

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        df: pd.DataFrame = context["dataset"]
        folds: list[Mapping[str, Any]] = list(context.get("folds", ()))
        findings: list[GateFinding] = []
        status = GateStatus.PASS

        total_overlap_entities = 0
        total_dup_rows = 0
        total_test_rows = 0

        df_idx = df.set_index(self.entity_col, drop=False) if self.entity_col in df.columns else None
        feat_cols = [c for c in self.feature_columns if c in df.columns]

        for fdef in folds:
            fname = str(fdef.get("fold", "unnamed"))
            tr_ids = set(fdef.get("train_ids", ()))
            te_ids = set(fdef.get("test_ids", ()))
            overlap = sorted(tr_ids.intersection(te_ids))
            if overlap:
                total_overlap_entities += len(overlap)
                status = GateStatus.BLOCK
                findings.append(
                    GateFinding(
                        code="ENTITY_LEAKAGE",
                        severity=GateStatus.BLOCK,
                        message=f"Fold '{fname}' shares {len(overlap)} overlapping entities between train and test.",
                        details={"fold": fname, "n_overlap": len(overlap), "sample_ids": overlap[:5]},
                    )
                )

            if df_idx is not None and feat_cols:
                tr_present = [eid for eid in tr_ids if eid in df_idx.index]
                te_present = [eid for eid in te_ids if eid in df_idx.index]
                if tr_present and te_present:
                    tr_hashes = set(
                        pd.util.hash_pandas_object(df_idx.loc[tr_present, feat_cols], index=False).tolist()
                    )
                    te_hashes = pd.util.hash_pandas_object(df_idx.loc[te_present, feat_cols], index=False).tolist()
                    n_dups = sum(1 for h in te_hashes if h in tr_hashes)
                    total_dup_rows += n_dups
                    total_test_rows += len(te_hashes)
                    dup_frac = n_dups / max(len(te_hashes), 1)
                    if dup_frac > self.max_duplicate_test_frac:
                        status = GateStatus.BLOCK
                        findings.append(
                            GateFinding(
                                code="DUPLICATE_FEATURE_ROW_LEAKAGE",
                                severity=GateStatus.BLOCK,
                                message=(
                                    f"Fold '{fname}' has {n_dups}/{len(te_hashes)} ({dup_frac:.1%}) "
                                    f"exact feature duplicates between train and test."
                                ),
                                details={"fold": fname, "n_duplicates": n_dups, "dup_frac": round(dup_frac, 4)},
                            )
                        )

        pooled_score = context.get("pooled_auroc")
        loco_score = context.get("group_holdout_auroc")
        loco_drop = None
        if pooled_score is not None and loco_score is not None:
            loco_drop = float(pooled_score) - float(loco_score)
            if loco_drop >= self.max_group_holdout_drop:
                status = GateStatus.BLOCK
                findings.append(
                    GateFinding(
                        code="GROUP_HOLDOUT_COLLAPSE",
                        severity=GateStatus.BLOCK,
                        message=(
                            f"Severe pooled-CV to unseen-group LOCO collapse detected: "
                            f"pooled={pooled_score:.4f} vs group_holdout={loco_score:.4f} "
                            f"(drop={loco_drop:.4f} >= {self.max_group_holdout_drop:.2f})."
                        ),
                        details={
                            "pooled_auroc": round(float(pooled_score), 4),
                            "group_holdout_auroc": round(float(loco_score), 4),
                            "drop": round(loco_drop, 4),
                        },
                    )
                )

        dup_rate = total_dup_rows / max(total_test_rows, 1)
        metrics: dict[str, Any] = {
            "n_folds_checked": len(folds),
            "total_overlap_entities": int(total_overlap_entities),
            "duplicate_test_row_frac": round(dup_rate, 4),
        }
        if loco_drop is not None:
            metrics["pooled_minus_group_holdout_auroc"] = round(loco_drop, 4)

        summary = (
            f"Checked {len(folds)} folds: {total_overlap_entities} overlapping entities, "
            f"{dup_rate:.1%} duplicate test rows"
            + (f", pooled-to-LOCO drop={loco_drop:+.4f}." if loco_drop is not None else ".")
        )
        return GateResult(
            gate_name=self.name,
            status=status,
            summary=summary,
            metrics=metrics,
            findings=tuple(findings),
        )
