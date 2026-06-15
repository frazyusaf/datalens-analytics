"""
timeseries.py — Time Series Analysis Module
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Features:
  - Auto-frequency detection (D/W/M/Q)
  - Rolling statistics (mean, std, min, max)
  - Trend line (linear regression)
  - Simple seasonal decomposition
  - Anomaly detection (Z-score + IQR methods)
  - Year-over-year / period comparison
  - Forecast (linear extrapolation)
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
BG       = "#FAFAF8"
SLATE    = "#4A4A4A"
GRID     = "#E8E0D0"
RED      = "#C0392B"
GREEN    = "#27AE60"
LAYOUT   = dict(template="plotly_white",
                font=dict(family="Georgia, serif", color=SLATE),
                title_font=dict(family="Georgia, serif", size=15, color=CHARCOAL),
                paper_bgcolor=BG, plot_bgcolor=BG,
                margin=dict(t=55, b=45, l=55, r=25))


# ── Frequency detection ───────────────────────────────────────────────────────
def detect_frequency(series: pd.Series) -> str:
    """Infer the best resampling frequency from a datetime series."""
    if len(series) < 2:
        return "D"
    delta = (series.max() - series.min()).days
    n     = len(series)
    avg   = delta / max(n - 1, 1)
    if avg < 1.5:  return "D"
    if avg < 10:   return "W"
    if avg < 45:   return "M"
    return "Q"


# ── Build time series ─────────────────────────────────────────────────────────
def build_timeseries(df: pd.DataFrame,
                      dt_col: str, value_col: str,
                      agg: str = "sum",
                      freq: str | None = None) -> pd.DataFrame:
    ts = df[[dt_col, value_col]].dropna().copy()
    ts[dt_col] = pd.to_datetime(ts[dt_col], errors="coerce")
    ts = ts.dropna(subset=[dt_col])
    ts = ts.set_index(dt_col)[value_col]

    if freq is None:
        freq = detect_frequency(ts.index.to_series())

    ts_agg = getattr(ts.resample(freq), agg)().reset_index()
    ts_agg.columns = ["date", "value"]
    ts_agg = ts_agg.dropna()
    return ts_agg, freq


# ── Rolling statistics ────────────────────────────────────────────────────────
def add_rolling(ts_df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    ts = ts_df.copy()
    ts["rolling_mean"] = ts["value"].rolling(window, min_periods=1).mean()
    ts["rolling_std"]  = ts["value"].rolling(window, min_periods=1).std()
    ts["rolling_min"]  = ts["value"].rolling(window, min_periods=1).min()
    ts["rolling_max"]  = ts["value"].rolling(window, min_periods=1).max()
    return ts


# ── Trend line (linear regression) ───────────────────────────────────────────
def add_trend(ts_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ts = ts_df.copy()
    x  = np.arange(len(ts))
    y  = ts["value"].values
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return ts, {}
    slope, intercept, r, p, se = scipy_stats.linregress(x[mask], y[mask])
    ts["trend"] = slope * x + intercept
    direction = "📈 Upward" if slope > 0 else "📉 Downward"
    pct_change = ((ts["trend"].iloc[-1] - ts["trend"].iloc[0]) /
                  abs(ts["trend"].iloc[0]) * 100) if ts["trend"].iloc[0] != 0 else 0
    return ts, {
        "slope":     round(slope, 4),
        "r_squared": round(r**2, 4),
        "p_value":   round(p, 6),
        "direction": direction,
        "pct_change":round(pct_change, 1),
    }


# ── Anomaly detection ─────────────────────────────────────────────────────────
def detect_anomalies(ts_df: pd.DataFrame,
                      method: str = "zscore",
                      threshold: float = 2.5) -> pd.DataFrame:
    ts = ts_df.copy()
    v  = ts["value"]
    if method == "zscore":
        z = (v - v.mean()) / v.std()
        ts["is_anomaly"] = z.abs() > threshold
        ts["anomaly_score"] = z.abs().round(3)
    else:  # IQR
        Q1, Q3 = v.quantile(0.25), v.quantile(0.75)
        IQR = Q3 - Q1
        ts["is_anomaly"] = (v < Q1 - 1.5*IQR) | (v > Q3 + 1.5*IQR)
        ts["anomaly_score"] = ((v - v.median()) / (IQR + 1e-9)).abs().round(3)
    return ts


# ── Simple seasonal decomposition ─────────────────────────────────────────────
def seasonal_decompose_simple(ts_df: pd.DataFrame,
                               period: int | None = None) -> dict:
    """
    Manual additive decomposition: trend (rolling mean) + seasonal + residual.
    Returns dict of component series.
    """
    n = len(ts_df)
    if n < 8:
        return {}
    p = period or max(2, min(12, n // 4))
    trend     = ts_df["value"].rolling(p, center=True, min_periods=1).mean()
    detrended = ts_df["value"] - trend
    # Seasonal: mean per period position
    ts_df2    = ts_df.copy()
    ts_df2["pos"] = np.arange(n) % p
    seasonal_avg  = detrended.groupby(ts_df2["pos"]).mean()
    seasonal      = ts_df2["pos"].map(seasonal_avg)
    residual      = ts_df["value"] - trend - seasonal
    return {
        "observed": ts_df["value"],
        "trend":    trend,
        "seasonal": seasonal,
        "residual": residual,
        "dates":    ts_df["date"],
    }


# ── Simple forecast (linear extrapolation) ────────────────────────────────────
def forecast_linear(ts_df: pd.DataFrame, periods: int = 6,
                     freq: str = "M") -> pd.DataFrame:
    ts  = ts_df.copy()
    x   = np.arange(len(ts))
    y   = ts["value"].values
    mask = ~np.isnan(y)
    if mask.sum() < 4:
        return pd.DataFrame()
    slope, intercept, _, _, se = scipy_stats.linregress(x[mask], y[mask])

    last_date = pd.to_datetime(ts["date"].iloc[-1])
    future_dates = pd.date_range(last_date, periods=periods+1, freq=freq)[1:]
    future_x     = np.arange(len(ts), len(ts) + periods)
    forecast_vals = slope * future_x + intercept
    ci = 1.96 * se * np.sqrt(1 + 1/len(x) + (future_x - x.mean())**2 / ((x - x.mean())**2).sum())

    return pd.DataFrame({
        "date":     future_dates,
        "forecast": forecast_vals,
        "ci_lower": forecast_vals - ci,
        "ci_upper": forecast_vals + ci,
    })


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_timeseries_full(ts_df: pd.DataFrame,
                          value_col: str,
                          trend_info: dict,
                          forecast_df: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()

    # Bars
    fig.add_trace(go.Bar(x=ts_df["date"], y=ts_df["value"],
                          name=value_col,
                          marker_color=GOLD, opacity=0.55))
    # Rolling mean
    if "rolling_mean" in ts_df.columns:
        fig.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["rolling_mean"],
                                  mode="lines", name="Rolling Avg",
                                  line=dict(color=CHARCOAL, width=2.5)))
    # Trend
    if "trend" in ts_df.columns:
        fig.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["trend"],
                                  mode="lines", name="Trend",
                                  line=dict(color=RED, width=1.5, dash="dash")))
    # Anomalies
    if "is_anomaly" in ts_df.columns:
        anom = ts_df[ts_df["is_anomaly"]]
        if not anom.empty:
            fig.add_trace(go.Scatter(x=anom["date"], y=anom["value"],
                                      mode="markers", name="Anomaly",
                                      marker=dict(color=RED, size=9, symbol="x")))
    # Forecast
    if forecast_df is not None and not forecast_df.empty:
        fig.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["forecast"],
                                  mode="lines+markers", name="Forecast",
                                  line=dict(color=GREEN, width=2, dash="dot")))
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
            y=pd.concat([forecast_df["ci_upper"], forecast_df["ci_lower"][::-1]]),
            fill="toself", fillcolor="rgba(39,174,96,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% CI", showlegend=True,
        ))

    title_dir = trend_info.get("direction", "")
    title_r2  = trend_info.get("r_squared", "")
    fig.update_layout(
        title=f"Time Series — {value_col}  |  {title_dir}  (R²={title_r2})",
        barmode="overlay",
        **LAYOUT
    )
    return fig


def plot_decomposition(components: dict) -> go.Figure | None:
    if not components:
        return None
    fig = make_subplots(rows=4, cols=1,
                        subplot_titles=("Observed","Trend","Seasonal","Residual"),
                        shared_xaxes=True, vertical_spacing=0.06)
    dates = components["dates"]
    for i, (key, color) in enumerate([("observed", GOLD), ("trend", CHARCOAL),
                                       ("seasonal", "#7D9B76"), ("residual", RED)], 1):
        fig.add_trace(go.Scatter(x=dates, y=components[key],
                                  mode="lines", line=dict(color=color, width=1.8),
                                  name=key.capitalize(), showlegend=False),
                      row=i, col=1)
    fig.update_layout(title="Seasonal Decomposition", height=650, **LAYOUT)
    return fig


def plot_anomalies_table(ts_df: pd.DataFrame) -> pd.DataFrame:
    if "is_anomaly" not in ts_df.columns:
        return pd.DataFrame()
    anom = ts_df[ts_df["is_anomaly"]][["date","value","anomaly_score"]].copy()
    anom.columns = ["Date", "Value", "Anomaly Score"]
    anom["Date"] = anom["Date"].dt.strftime("%Y-%m-%d")
    return anom.reset_index(drop=True)
