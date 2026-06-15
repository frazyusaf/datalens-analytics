"""
feature_engineer.py — Automatic Feature Engineering
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import pandas as pd
import numpy as np
from modules.loader import DatasetProfile

_DT_PARTS = {
    "year":       lambda s: s.dt.year,
    "month":      lambda s: s.dt.month,
    "month_name": lambda s: s.dt.strftime("%b"),
    "day":        lambda s: s.dt.day,
    "hour":       lambda s: s.dt.hour,
    "dow":        lambda s: s.dt.day_name(),
    "dow_num":    lambda s: s.dt.dayofweek,
    "quarter":    lambda s: s.dt.quarter,
    "week":       lambda s: s.dt.isocalendar().week.astype(int),
    "is_weekend": lambda s: (s.dt.dayofweek >= 5).astype(int),
}

def extract_datetime_features(df, datetime_cols):
    new_cols = []
    for col in datetime_cols:
        if col not in df.columns:
            continue
        series = pd.to_datetime(df[col], errors="coerce")
        if series.isna().all():
            continue
        for part, extractor in _DT_PARTS.items():
            new_name = f"{col}__{part}"
            try:
                df[new_name] = extractor(series)
                new_cols.append(new_name)
            except Exception:
                pass
    return df, new_cols

def bin_numeric_columns(df, numeric_cols, n_bins=4):
    new_cols = []
    labels = [f"Q{i+1}" for i in range(n_bins)]
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.nunique() < n_bins:
            continue
        bin_col = f"{col}__bin"
        try:
            df[bin_col] = pd.qcut(df[col], q=n_bins, labels=labels, duplicates="drop")
            new_cols.append(bin_col)
        except Exception:
            pass
    return df, new_cols

def create_ratio_features(df, numeric_cols, max_pairs=3):
    new_cols = []
    # Only keep columns that exist and are numeric
    valid_cols = [c for c in numeric_cols
                  if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(valid_cols) < 2:
        return df, new_cols
    try:
        # np.array() always creates a brand-new writable array
        corr_arr = np.array(df[valid_cols].corr(), dtype=float)
        np.fill_diagonal(corr_arr, 0)
    except Exception:
        return df, new_cols

    pairs_done = 0
    n = len(valid_cols)
    for i in range(n):
        if pairs_done >= max_pairs:
            break
        for j in range(i + 1, n):
            if pairs_done >= max_pairs:
                break
            try:
                if abs(corr_arr[i, j]) > 0.5:
                    col_a = valid_cols[i]
                    col_b = valid_cols[j]
                    denom = df[col_b].replace(0, np.nan)
                    ratio_col = f"{col_a}__div__{col_b}"
                    df[ratio_col] = df[col_a] / denom
                    new_cols.append(ratio_col)
                    pairs_done += 1
            except Exception:
                pass
    return df, new_cols

def encode_cyclic(df, new_dt_cols):
    new_cols = []
    cycles = {"__hour": 24, "__dow_num": 7, "__month": 12}
    for col in new_dt_cols:
        for suffix, period in cycles.items():
            if col.endswith(suffix) and col in df.columns:
                try:
                    df[f"{col}__sin"] = np.sin(2 * np.pi * df[col] / period)
                    df[f"{col}__cos"] = np.cos(2 * np.pi * df[col] / period)
                    new_cols.extend([f"{col}__sin", f"{col}__cos"])
                except Exception:
                    pass
    return df, new_cols

def engineer_features(df, profile):
    log = {"datetime_features": [], "bin_features": [],
           "ratio_features": [], "cyclic_features": []}

    df, dt_cols = extract_datetime_features(df, profile.datetime_cols)
    log["datetime_features"] = dt_cols

    for c in dt_cols:
        if c.endswith(("__month_name", "__dow", "__quarter")):
            if c not in profile.categorical_cols:
                profile.categorical_cols.append(c)
        elif c.endswith(("__year", "__month", "__day", "__hour",
                          "__dow_num", "__week", "__is_weekend")):
            if c not in profile.numeric_cols:
                profile.numeric_cols.append(c)

    df, cyc_cols = encode_cyclic(df, dt_cols)
    log["cyclic_features"] = cyc_cols
    profile.numeric_cols.extend(cyc_cols)

    df, bin_cols = bin_numeric_columns(df, profile.numeric_cols[:10])
    log["bin_features"] = bin_cols
    profile.categorical_cols.extend(bin_cols)

    df, ratio_cols = create_ratio_features(df, profile.numeric_cols[:8])
    log["ratio_features"] = ratio_cols
    profile.numeric_cols.extend(ratio_cols)

    return df, log, profile

def feature_log_df(log):
    rows = []
    labels = {"datetime_features": "⏱ Datetime", "bin_features": "📦 Bin",
              "ratio_features": "➗ Ratio", "cyclic_features": "🔄 Cyclic"}
    for key, cols in log.items():
        for c in cols:
            rows.append({"Type": labels.get(key, key), "New Feature": c})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Type", "New Feature"])
