"""
stats_tests.py — Statistical Analysis Module
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Automatic statistical testing:
  - Normality: Shapiro-Wilk, Q-Q plots
  - Association: Chi-Square (cat × cat)
  - Group comparison: T-test, ANOVA (num × cat)
  - Distribution fitting: Normal, Log-normal
  - Descriptive probability plots
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import (shapiro, chi2_contingency, ttest_ind,
                          f_oneway, norm, lognorm, expon)
from dataclasses import dataclass, field

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
BG       = "#FAFAF8"
SLATE    = "#4A4A4A"
GRID     = "#E8E0D0"
PALETTE  = ["#B8963E","#4A4A4A","#7D9B76","#C17B4E","#6B7FA3"]
LAYOUT   = dict(template="plotly_white",
                font=dict(family="Georgia, serif", color=SLATE),
                title_font=dict(family="Georgia, serif", size=15, color=CHARCOAL),
                paper_bgcolor=BG, plot_bgcolor=BG,
                margin=dict(t=55, b=45, l=55, r=25))

ALPHA = 0.05


# ── Result container ──────────────────────────────────────────────────────────
@dataclass
class TestResult:
    test_name:   str
    columns:     list[str]
    statistic:   float
    p_value:     float
    significant: bool
    interpretation: str
    detail:      str = ""


# ── Normality tests ───────────────────────────────────────────────────────────
def test_normality(df: pd.DataFrame, numeric_cols: list[str],
                   sample_size: int = 1000) -> list[TestResult]:
    results = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if len(series) < 8:
            continue
        sample = series.sample(min(sample_size, len(series)), random_state=42)
        try:
            stat, p = shapiro(sample)
            sig = p < ALPHA
            results.append(TestResult(
                test_name   = "Shapiro-Wilk Normality",
                columns     = [col],
                statistic   = round(float(stat), 4),
                p_value     = round(float(p), 6),
                significant = sig,
                interpretation = (
                    f"`{col}` is **NOT normally distributed** (p={p:.4f} < {ALPHA}) — "
                    "use non-parametric tests or apply log-transformation."
                    if sig else
                    f"`{col}` appears **normally distributed** (p={p:.4f} ≥ {ALPHA})."
                ),
            ))
        except Exception:
            pass
    return results


def plot_qq(df: pd.DataFrame, numeric_cols: list[str],
            max_cols: int = 4) -> go.Figure | None:
    cols = [c for c in numeric_cols[:max_cols] if c in df.columns]
    if not cols:
        return None
    ncols = min(2, len(cols))
    nrows = (len(cols) + ncols - 1) // ncols
    fig   = make_subplots(rows=nrows, cols=ncols,
                          subplot_titles=[f"Q-Q: {c}" for c in cols])
    for i, col in enumerate(cols):
        r, c_ = divmod(i, ncols)
        sample = df[col].dropna().sample(min(1000, len(df[col].dropna())), random_state=42)
        (osm, osr), (slope, intercept, _) = stats.probplot(sample, dist="norm")
        fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers",
                                  marker=dict(color=GOLD, size=3, opacity=0.5),
                                  name=col, showlegend=False), row=r+1, col=c_+1)
        x_line = np.array([min(osm), max(osm)])
        fig.add_trace(go.Scatter(x=x_line, y=slope*x_line+intercept,
                                  mode="lines", line=dict(color=CHARCOAL, width=2),
                                  showlegend=False), row=r+1, col=c_+1)
    fig.update_layout(title="Q-Q Normality Plots", **LAYOUT)
    return fig


def plot_distribution_fit(df: pd.DataFrame, col: str) -> go.Figure | None:
    if col not in df.columns:
        return None
    series = df[col].dropna()
    series = series[series > 0]
    if len(series) < 20:
        return None

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=(f"{col} — Raw", f"{col} — Log-Transformed"))
    # Raw
    fig.add_trace(go.Histogram(x=series, nbinsx=50, histnorm="probability density",
                                marker_color=GOLD, opacity=0.6, name="Raw",
                                showlegend=False), row=1, col=1)
    x = np.linspace(series.min(), series.max(), 200)
    mu, sigma = norm.fit(series)
    fig.add_trace(go.Scatter(x=x, y=norm.pdf(x, mu, sigma),
                              mode="lines", line=dict(color=CHARCOAL, width=2.5),
                              name=f"Normal(μ={mu:.1f},σ={sigma:.1f})",
                              showlegend=False), row=1, col=1)
    # Log-transformed
    log_s = np.log1p(series)
    fig.add_trace(go.Histogram(x=log_s, nbinsx=50, histnorm="probability density",
                                marker_color="#7D9B76", opacity=0.6, name="Log",
                                showlegend=False), row=1, col=2)
    mu2, s2 = norm.fit(log_s)
    x2 = np.linspace(log_s.min(), log_s.max(), 200)
    fig.add_trace(go.Scatter(x=x2, y=norm.pdf(x2, mu2, s2),
                              mode="lines", line=dict(color=CHARCOAL, width=2.5),
                              showlegend=False), row=1, col=2)
    fig.update_layout(title=f"Distribution Fitting — {col}", **LAYOUT)
    return fig


# ── Chi-Square (cat × cat) ────────────────────────────────────────────────────
def test_chi_square(df: pd.DataFrame,
                     cat_cols: list[str],
                     max_pairs: int = 6) -> list[TestResult]:
    results = []
    done    = 0
    for i, c1 in enumerate(cat_cols):
        for c2 in cat_cols[i+1:]:
            if done >= max_pairs:
                break
            if c1 not in df.columns or c2 not in df.columns:
                continue
            # Skip high-cardinality
            if df[c1].nunique() > 20 or df[c2].nunique() > 20:
                continue
            try:
                ct = pd.crosstab(df[c1], df[c2])
                chi2, p, dof, _ = chi2_contingency(ct)
                sig = p < ALPHA
                results.append(TestResult(
                    test_name   = "Chi-Square Independence",
                    columns     = [c1, c2],
                    statistic   = round(float(chi2), 4),
                    p_value     = round(float(p), 6),
                    significant = sig,
                    interpretation = (
                        f"`{c1}` and `{c2}` are **significantly associated** (χ²={chi2:.2f}, p={p:.4f})."
                        if sig else
                        f"`{c1}` and `{c2}` appear **independent** (p={p:.4f} ≥ {ALPHA})."
                    ),
                    detail = f"Degrees of freedom: {dof}",
                ))
                done += 1
            except Exception:
                pass
    return results


# ── T-test / ANOVA (num × cat) ───────────────────────────────────────────────
def test_group_comparison(df: pd.DataFrame,
                           numeric_cols: list[str],
                           cat_cols: list[str],
                           max_tests: int = 6) -> list[TestResult]:
    results = []
    done    = 0
    for num_col in numeric_cols:
        for cat_col in cat_cols:
            if done >= max_tests:
                break
            if num_col not in df.columns or cat_col not in df.columns:
                continue
            n_groups = df[cat_col].nunique()
            if n_groups < 2 or n_groups > 10:
                continue
            groups = [grp[num_col].dropna().values
                      for _, grp in df.groupby(cat_col)
                      if len(grp[num_col].dropna()) >= 5]
            if len(groups) < 2:
                continue
            try:
                if len(groups) == 2:
                    stat, p = ttest_ind(*groups, equal_var=False)
                    test_name = "Welch T-Test"
                else:
                    stat, p = f_oneway(*groups)
                    test_name = "One-Way ANOVA"
                sig = p < ALPHA
                results.append(TestResult(
                    test_name   = test_name,
                    columns     = [num_col, cat_col],
                    statistic   = round(float(stat), 4),
                    p_value     = round(float(p), 6),
                    significant = sig,
                    interpretation = (
                        f"`{num_col}` differs **significantly** across `{cat_col}` groups "
                        f"({test_name}, p={p:.4f})."
                        if sig else
                        f"No significant difference in `{num_col}` across `{cat_col}` groups "
                        f"(p={p:.4f} ≥ {ALPHA})."
                    ),
                    detail = f"Groups tested: {n_groups}",
                ))
                done += 1
            except Exception:
                pass
    return results


# ── Summary table ─────────────────────────────────────────────────────────────
def results_to_df(results: list[TestResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    rows = [{
        "Test":        r.test_name,
        "Columns":     " × ".join(r.columns),
        "Statistic":   r.statistic,
        "p-value":     r.p_value,
        "Significant": "✅ Yes" if r.significant else "❌ No",
        "Interpretation": r.interpretation,
    } for r in results]
    return pd.DataFrame(rows)


# ── Correlation significance ──────────────────────────────────────────────────
def test_correlation_significance(df: pd.DataFrame,
                                   numeric_cols: list[str]) -> pd.DataFrame:
    """Return p-values for each pairwise Pearson correlation."""
    cols = [c for c in numeric_cols if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    n = len(cols)
    rows = []
    for i in range(n):
        for j in range(i+1, n):
            x = df[cols[i]].dropna()
            y = df[cols[j]].dropna()
            common = x.index.intersection(y.index)
            if len(common) < 5:
                continue
            r, p = stats.pearsonr(x.loc[common], y.loc[common])
            rows.append({
                "Feature A": cols[i],
                "Feature B": cols[j],
                "r":         round(r, 4),
                "p-value":   round(p, 6),
                "Significant": "✅ Yes" if p < ALPHA else "❌ No",
                "Strength": ("Strong" if abs(r) > 0.7
                              else "Moderate" if abs(r) > 0.4
                              else "Weak"),
            })
    return pd.DataFrame(rows).sort_values("p-value")


# ── Visualization helpers ─────────────────────────────────────────────────────
def plot_group_comparison(df: pd.DataFrame,
                           num_col: str, cat_col: str) -> go.Figure:
    top_cats = df[cat_col].value_counts().head(8).index
    sub = df[df[cat_col].isin(top_cats)]
    fig = px.box(sub, x=cat_col, y=num_col, color=cat_col,
                 color_discrete_sequence=PALETTE,
                 title=f"{num_col} by {cat_col} — Group Comparison")
    fig.update_layout(**LAYOUT, showlegend=False)
    return fig
