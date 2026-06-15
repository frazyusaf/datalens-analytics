"""
preprocessor.py — Data Cleaning & Preprocessing
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Handles:
  - Duplicate detection & removal
  - Missing value analysis & imputation strategies
  - Outlier detection (IQR + Z-score)
  - Type coercion
  - Preprocessing report generation
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from modules.loader import DatasetProfile


# ── Report structure ──────────────────────────────────────────────────────────
@dataclass
class PreprocessingReport:
    original_shape:    tuple
    final_shape:       tuple
    duplicates_removed:int   = 0
    columns_dropped:   list  = field(default_factory=list)
    missing_summary:   dict  = field(default_factory=dict)   # col → {count, pct, strategy}
    outlier_summary:   dict  = field(default_factory=dict)   # col → {count, lower, upper}
    type_conversions:  list  = field(default_factory=list)


# ── Missing value strategies ──────────────────────────────────────────────────
def _impute_strategy(series: pd.Series, role: str) -> tuple[str, callable]:
    """Choose imputation strategy based on role and distribution."""
    null_pct = series.isna().mean()

    # High missingness → drop column
    if null_pct > 0.6:
        return "drop_column", None

    if role == "numeric":
        skew = abs(series.skew()) if series.notna().sum() > 10 else 0
        if skew > 1.0:
            val = series.median()
            return f"fill_median ({val:.2f})", lambda s: s.fillna(val)
        else:
            val = series.mean()
            return f"fill_mean ({val:.2f})", lambda s: s.fillna(val)

    elif role in ("categorical", "boolean", "text"):
        val = series.mode().iloc[0] if not series.mode().empty else "unknown"
        return f"fill_mode ('{val}')", lambda s: s.fillna(val)

    elif role == "datetime":
        return "fill_forward", lambda s: s.fillna(method="ffill").fillna(method="bfill")

    return "fill_unknown", lambda s: s.fillna("unknown")


# ── Outlier detection ─────────────────────────────────────────────────────────
def _detect_outliers_iqr(series: pd.Series) -> tuple[float, float, int]:
    """Returns (lower_fence, upper_fence, outlier_count)."""
    Q1  = series.quantile(0.25)
    Q3  = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    count = int(((series < lower) | (series > upper)).sum())
    return float(lower), float(upper), count


# ── Main preprocessing function ───────────────────────────────────────────────
def preprocess(df: pd.DataFrame, profile: DatasetProfile,
               remove_duplicates: bool = True,
               handle_missing: bool = True,
               handle_outliers: bool = False,   # flag outliers, don't remove by default
               drop_high_null_cols: bool = True) -> tuple[pd.DataFrame, PreprocessingReport]:
    """
    Clean and preprocess a DataFrame.
    Returns (cleaned_df, report).
    Does NOT modify the original — works on a copy.
    """
    df   = df.copy()
    rpt  = PreprocessingReport(original_shape=df.shape, final_shape=df.shape)

    # ── 1. Drop ID-only columns from analysis (keep in df for reference) ──────
    # We don't drop them — just track them in profile.id_cols

    # ── 2. Duplicates ─────────────────────────────────────────────────────────
    if remove_duplicates:
        before  = len(df)
        df.drop_duplicates(inplace=True)
        rpt.duplicates_removed = before - len(df)

    # ── 3. Drop columns with >60% missing ────────────────────────────────────
    if drop_high_null_cols:
        to_drop = [c for c in df.columns if df[c].isna().mean() > 0.6]
        if to_drop:
            df.drop(columns=to_drop, inplace=True)
            rpt.columns_dropped = to_drop
            # Update profile lists
            for lst in [profile.numeric_cols, profile.categorical_cols,
                        profile.datetime_cols, profile.text_cols,
                        profile.id_cols, profile.boolean_cols]:
                for c in to_drop:
                    if c in lst:
                        lst.remove(c)

    # ── 4. Missing value handling ─────────────────────────────────────────────
    role_map = {}
    for role, cols in [("numeric",     profile.numeric_cols),
                       ("categorical", profile.categorical_cols),
                       ("datetime",    profile.datetime_cols),
                       ("text",        profile.text_cols),
                       ("boolean",     profile.boolean_cols)]:
        for c in cols:
            role_map[c] = role

    for col in df.columns:
        null_count = int(df[col].isna().sum())
        if null_count == 0:
            continue
        null_pct = df[col].isna().mean()
        role     = role_map.get(col, "categorical")

        strategy_name, strategy_fn = _impute_strategy(df[col], role)
        rpt.missing_summary[col] = {
            "count":    null_count,
            "pct":      round(null_pct * 100, 1),
            "strategy": strategy_name,
        }

        if handle_missing and strategy_fn is not None:
            try:
                df[col] = strategy_fn(df[col])
            except Exception:
                df[col] = df[col].fillna("unknown")

    # ── 5. Outlier detection (flag only) ──────────────────────────────────────
    for col in profile.numeric_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if len(series) < 20:
            continue
        lower, upper, count = _detect_outliers_iqr(series)
        if count > 0:
            rpt.outlier_summary[col] = {
                "count": count,
                "pct":   round(count / len(series) * 100, 1),
                "lower": round(lower, 2),
                "upper": round(upper, 2),
            }

    # ── 6. Type coercions ─────────────────────────────────────────────────────
    for col in profile.datetime_cols:
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            try:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                rpt.type_conversions.append(f"{col} → datetime")
            except Exception:
                pass

    for col in profile.boolean_cols:
        if col in df.columns:
            mapping = {"true": True, "false": False, "yes": True, "no": False,
                       "1": True, "0": False}
            df[col] = df[col].astype(str).str.lower().map(mapping).fillna(df[col])

    rpt.final_shape = df.shape
    return df, rpt


# ── Report as DataFrame ───────────────────────────────────────────────────────
def missing_report_df(rpt: PreprocessingReport) -> pd.DataFrame:
    """Return missing value summary as a styled DataFrame."""
    if not rpt.missing_summary:
        return pd.DataFrame(columns=["Column", "Missing Count", "Missing %", "Strategy"])
    rows = [
        {
            "Column":        col,
            "Missing Count": v["count"],
            "Missing %":     f"{v['pct']}%",
            "Strategy":      v["strategy"],
        }
        for col, v in sorted(rpt.missing_summary.items(), key=lambda x: -x[1]["count"])
    ]
    return pd.DataFrame(rows)


def outlier_report_df(rpt: PreprocessingReport) -> pd.DataFrame:
    """Return outlier summary as a DataFrame."""
    if not rpt.outlier_summary:
        return pd.DataFrame(columns=["Column", "Outlier Count", "Outlier %", "Lower Fence", "Upper Fence"])
    rows = [
        {
            "Column":        col,
            "Outlier Count": v["count"],
            "Outlier %":     f"{v['pct']}%",
            "Lower Fence":   v["lower"],
            "Upper Fence":   v["upper"],
        }
        for col, v in sorted(rpt.outlier_summary.items(), key=lambda x: -x[1]["count"])
    ]
    return pd.DataFrame(rows)
