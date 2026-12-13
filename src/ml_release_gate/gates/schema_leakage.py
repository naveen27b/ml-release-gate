"""Gate 1: Pre-outcome schema allowlist and cohort-confounded block-missingness detector."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from ml_release_gate.contracts import GateFinding, GateResult, GateStatus


class SchemaAndLeakageGate:
    """Validates feature allowlists, blocks forbidden columns, and flags block-missingness shortcuts."""

    name = "schema_and_leakage"

    def __init__(
        self,
        feature_columns: Iterable[str],
        forbidden_columns: Iterable[str] = (),
        required_columns: Iterable[str] = (),
        group_col: str | None = None,
        block_missing_warn_spread: float = 0.25,
        block_missing_block_spread: float = 0.50,
    ) -> None:
        self.feature_columns = tuple(feature_columns)
        self.forbidden_columns = frozenset(forbidden_columns)
        self.required_columns = tuple(required_columns)
        self.group_col = group_col
        self.block_missing_warn_spread = float(block_missing_warn_spread)
        self.block_missing_block_spread = float(block_missing_block_spread)

    def evaluate(self, context: Mapping[str, Any]) -> GateResult:
        df: pd.DataFrame = context["dataset"]
        findings: list[GateFinding] = []
        status = GateStatus.PASS

        # 1. Check required columns exist in dataset
        missing_req = sorted(set(self.required_columns).difference(df.columns))
        if missing_req:
            status = GateStatus.BLOCK
            findings.append(
                GateFinding(
                    code="MISSING_REQUIRED_COLUMNS",
                    severity=GateStatus.BLOCK,
                    message=f"Dataset is missing required columns: {missing_req}",
                    details={"missing_columns": missing_req},
                )
            )

        # 2. Check no forbidden / post-outcome column entered the active feature allowlist
        leaked_cols = sorted(set(self.feature_columns).intersection(self.forbidden_columns))
        if leaked_cols:
            status = GateStatus.BLOCK
            findings.append(
                GateFinding(
                    code="FORBIDDEN_COLUMN_IN_FEATURES",
                    severity=GateStatus.BLOCK,
                    message=f"Forbidden post-outcome or proxy columns present in feature list: {leaked_cols}",
                    details={"leaked_columns": leaked_cols},
                )
            )

        # 3. Check cohort-confounded block missingness across groups (e.g., hospitals / processes)
        spread_by_col: dict[str, float] = {}
        block_missing_cols: list[str] = []
        warn_missing_cols: list[str] = []
        if self.group_col and self.group_col in df.columns:
            groups = df[self.group_col].dropna().unique()
            if len(groups) >= 2:
                for col in self.feature_columns:
                    if col not in df.columns:
                        continue
                    rates = df.groupby(self.group_col, dropna=True)[col].apply(lambda s: float(s.isna().mean()))
                    spread = float(rates.max() - rates.min())
                    spread_by_col[col] = round(spread, 4)
                    if spread >= self.block_missing_block_spread:
                        block_missing_cols.append(col)
                        status = GateStatus.BLOCK
                        findings.append(
                            GateFinding(
                                code="COHORT_BLOCK_MISSINGNESS",
                                severity=GateStatus.BLOCK,
                                message=(
                                    f"Feature '{col}' has cohort-confounded block missingness "
                                    f"(spread={spread:.2f} across '{self.group_col}')."
                                ),
                                details={
                                    "feature": col,
                                    "missing_spread": round(spread, 4),
                                    "per_group_missing_rate": {str(k): round(float(v), 4) for k, v in rates.items()},
                                },
                            )
                        )
                    elif spread >= self.block_missing_warn_spread:
                        warn_missing_cols.append(col)
                        if status == GateStatus.PASS:
                            status = GateStatus.WARN
                        findings.append(
                            GateFinding(
                                code="MODERATE_GROUP_MISSINGNESS_SKEW",
                                severity=GateStatus.WARN,
                                message=(
                                    f"Feature '{col}' has moderate missingness skew "
                                    f"(spread={spread:.2f} across '{self.group_col}')."
                                ),
                                details={
                                    "feature": col,
                                    "missing_spread": round(spread, 4),
                                    "per_group_missing_rate": {str(k): round(float(v), 4) for k, v in rates.items()},
                                },
                            )
                        )

        max_spread = max(spread_by_col.values()) if spread_by_col else 0.0
        metrics = {
            "n_rows": int(len(df)),
            "n_features_checked": int(len(self.feature_columns)),
            "n_forbidden_leaks": int(len(leaked_cols)),
            "n_block_missing_features": int(len(block_missing_cols)),
            "max_group_missing_spread": round(max_spread, 4),
        }
        summary = (
            f"Checked {len(self.feature_columns)} features on {len(df)} rows: "
            f"{len(leaked_cols)} forbidden leaks, {len(block_missing_cols)} block-missing shortcuts "
            f"(max group missingness spread={max_spread:.2f})."
        )
        return GateResult(
            gate_name=self.name,
            status=status,
            summary=summary,
            metrics=metrics,
            findings=tuple(findings),
        )
