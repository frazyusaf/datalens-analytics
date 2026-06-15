"""
eda.py — Exploratory Data Analysis Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Handles:
  - Descriptive statistics
  - Correlation matrix computation
  - Skewness / kurtosis analysis
  - Categorical frequency tables
  - EDA narrative generation (rule-based)
"""

import pandas as pd
import numpy as np
from modules.loader import DatasetProfile


# ── Descriptive statistics ────────────────────────────────────────────────────
def numeric_summary(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Extended describe for numeric columns."""
    if not numeric_cols:
        return pd.DataFrame()
    cols = [c for c in numeric_cols if c in df.columns]
    if not cols:
        return pd.DataFrame()

    desc = df[cols].describe(percentiles=[.05, .25, .5, .75, .95]).T
    desc["skewness"]  = df[cols].skew().round(3)
    desc["kurtosis"]  = df[cols].kurt().round(3)
    desc["null_%"]    = (df[cols].isna().mean() * 100).round(1)
    desc["cv_%"]      = (df[cols].std() / df[cols].mean().replace(0, np.nan) * 100).round(1)
    desc = desc.round(3)
    return desc


def categorical_summary(df: pd.DataFrame, cat_cols: list[str],
                         top_n: int = 10) -> dict[str, pd.DataFrame]:
    """Frequency tables for categorical columns."""
    result = {}
    for col in cat_cols:
        if col not in df.columns:
            continue
        vc = df[col].value_counts(dropna=False).head(top_n).reset_index()
        vc.columns = ["Value", "Count"]
        vc["Percent %"] = (vc["Count"] / len(df) * 100).round(1)
        result[col] = vc
    return result


# ── Correlation ───────────────────────────────────────────────────────────────
def correlation_matrix(df: pd.DataFrame, numeric_cols: list[str],
                        method: str = "pearson") -> pd.DataFrame:
    cols = [c for c in numeric_cols if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr(method=method).round(3)


def top_correlations(corr_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N correlated pairs (excluding self-correlations)."""
    if corr_df.empty:
        return pd.DataFrame()
    mask  = np.triu(np.ones(corr_df.shape), k=1).astype(bool)
    pairs = corr_df.where(mask).stack().reset_index()
    pairs.columns = ["Feature A", "Feature B", "Correlation"]
    pairs["Abs Corr"] = pairs["Correlation"].abs()
    return pairs.sort_values("Abs Corr", ascending=False).head(top_n).drop(columns="Abs Corr")


# ── Distribution shape analysis ───────────────────────────────────────────────
def distribution_flags(df: pd.DataFrame,
                        numeric_cols: list[str]) -> pd.DataFrame:
    """Flag each numeric column's distribution shape."""
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if len(s) < 5:
            continue
        skew = s.skew()
        kurt = s.kurt()
        rows.append({
            "Column":   col,
            "Skewness": round(skew, 3),
            "Shape":    "Right-skewed" if skew > 1 else "Left-skewed" if skew < -1 else "Symmetric",
            "Kurtosis": round(kurt, 3),
            "Tail":     "Heavy-tailed" if kurt > 3 else "Light-tailed" if kurt < -1 else "Normal",
            "Outlier Risk": "High" if abs(skew) > 2 else "Medium" if abs(skew) > 1 else "Low",
        })
    return pd.DataFrame(rows)


# ── Quick dataset narrative ───────────────────────────────────────────────────
def generate_eda_narrative(df: pd.DataFrame, profile: DatasetProfile) -> list[str]:
    """
    Generate a list of plain-English observations about the dataset.
    Rule-based — no API required.
    """
    points = []
    n_rows, n_cols = df.shape

    points.append(f"The dataset contains **{n_rows:,} rows** and **{n_cols} columns**.")

    if profile.numeric_cols:
        points.append(f"**{len(profile.numeric_cols)} numeric columns** were detected, "
                      f"suitable for statistical analysis and correlation.")

    if profile.categorical_cols:
        high_card = [c for c in profile.categorical_cols
                     if c in df.columns and df[c].nunique() > 20]
        points.append(f"**{len(profile.categorical_cols)} categorical columns** found"
                      + (f"; {len(high_card)} have high cardinality (>20 categories)." if high_card else "."))

    if profile.datetime_cols:
        for col in profile.datetime_cols:
            if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
                mn = df[col].min()
                mx = df[col].max()
                span = (mx - mn).days
                points.append(f"Time column **{col}** spans **{span:,} days** "
                               f"({mn.date()} → {mx.date()}).")

    if profile.has_geospatial:
        points.append(f"Geographic coordinates detected in columns "
                      f"**{profile.geo_lat_col}** / **{profile.geo_lng_col}** — "
                      "geospatial map will be generated.")

    if profile.has_text:
        points.append(f"**{len(profile.text_cols)} free-text column(s)** found — "
                      "word cloud analysis will be generated.")

    # Missing data
    total_cells   = df.size
    missing_cells = int(df.isna().sum().sum())
    if missing_cells > 0:
        pct = missing_cells / total_cells * 100
        points.append(f"**{missing_cells:,} missing values** detected "
                      f"({pct:.1f}% of all cells) — handled during preprocessing.")
    else:
        points.append("No missing values detected — dataset is complete.")

    # Duplicate rows
    dupes = int(df.duplicated().sum())
    if dupes:
        points.append(f"**{dupes:,} duplicate rows** were found and removed.")

    # Skewness alert
    if profile.numeric_cols:
        for col in profile.numeric_cols[:5]:
            if col in df.columns:
                skew = df[col].skew()
                if abs(skew) > 2:
                    points.append(f"Column **{col}** is highly skewed (skew={skew:.2f}) — "
                                  "consider log-transformation for modelling.")

    return points


# ── Dataset health score ──────────────────────────────────────────────────────
def health_score(df: pd.DataFrame, profile: DatasetProfile) -> dict:
    """
    Return a 0–100 quality score with component breakdown.
    """
    scores = {}

    # Completeness (0–25)
    completeness = (1 - df.isna().mean().mean()) * 25
    scores["Completeness"] = round(completeness, 1)

    # Uniqueness (0–25)
    dup_pct = df.duplicated().mean()
    scores["Uniqueness"] = round((1 - dup_pct) * 25, 1)

    # Column richness (0–25): having at least numeric + categorical + 1 datetime
    richness = 0
    if profile.numeric_cols:    richness += 10
    if profile.categorical_cols: richness += 8
    if profile.datetime_cols:   richness += 7
    scores["Richness"] = richness

    # Volume (0–25): enough rows
    n = len(df)
    vol = min(n / 1000, 1.0) * 25
    scores["Volume"] = round(vol, 1)

    total = sum(scores.values())
    scores["Total"] = round(total, 1)
    scores["Grade"] = (
        "Excellent" if total >= 85 else
        "Good"      if total >= 65 else
        "Fair"      if total >= 45 else
        "Poor"
    )
    return scores
