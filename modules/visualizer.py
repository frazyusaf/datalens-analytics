"""
visualizer.py — Automatic Chart Generation (Plotly)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Generates 15+ interactive Plotly charts based on dataset profile.
NOTE: trendline="lowess" used instead of "ols" to avoid statsmodels dependency.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io, base64
from modules.loader import DatasetProfile

try:
    from wordcloud import WordCloud
    _HAS_WORDCLOUD = True
except ImportError:
    _HAS_WORDCLOUD = False

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
SLATE    = "#4A4A4A"
BG       = "#FAFAF8"
GRID     = "#E8E0D0"
PALETTE  = ["#B8963E","#4A4A4A","#7D9B76","#C17B4E","#6B7FA3",
            "#A67C52","#8E7BB5","#5B8A6E","#D4956A","#3D6B5E"]
LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Georgia, Cambria, serif", color=SLATE),
    title_font=dict(family="Georgia, serif", size=16, color=CHARCOAL),
    paper_bgcolor=BG, plot_bgcolor=BG,
    margin=dict(t=60, b=50, l=60, r=30),
    colorway=PALETTE,
)

def _apply_theme(fig):
    fig.update_layout(**LAYOUT)
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID)
    return fig

def _meta(chart_id, chart_type, title, x_col, y_col, description):
    return {"id": chart_id, "type": chart_type, "title": title,
            "x_col": x_col, "y_col": y_col, "description": description}

def _safe_sample(df, n=3000):
    return df.sample(min(n, len(df)), random_state=42) if len(df) > n else df.copy()

# ── 1. Distribution histogram ─────────────────────────────────────────────────
def chart_distribution(df, col):
    try:
        fig = px.histogram(df, x=col, nbins=50, marginal="box",
                           color_discrete_sequence=[GOLD],
                           title=f"Distribution — {col}")
        fig.update_traces(marker_line_color=BG, marker_line_width=0.5)
        return _apply_theme(fig), _meta("dist", "Histogram + Box",
            f"Distribution of {col}", col, "count",
            f"Frequency distribution of {col} with box plot for quartiles.")
    except Exception:
        return None, None

# ── 2. Bar chart ──────────────────────────────────────────────────────────────
def chart_top_categories(df, cat_col, value_col=None, top_n=15):
    try:
        if value_col and value_col in df.columns:
            data = df.groupby(cat_col)[value_col].sum().nlargest(top_n).reset_index()
            y_col = value_col
        else:
            data = df[cat_col].value_counts().head(top_n).reset_index()
            data.columns = [cat_col, "count"]
            y_col = "count"
        fig = px.bar(data, x=cat_col, y=data.columns[1],
                     color=data.columns[1],
                     color_continuous_scale=[[0,"#D4C9B0"],[1,GOLD]],
                     title=f"Top {top_n} — {cat_col}")
        fig.update_layout(showlegend=False, coloraxis_showscale=False)
        return _apply_theme(fig), _meta("bar_cat", "Bar Chart",
            f"Top categories in {cat_col}", cat_col, y_col,
            f"Top {top_n} categories by value.")
    except Exception:
        return None, None

# ── 3. Correlation heatmap ────────────────────────────────────────────────────
def chart_correlation(corr_df):
    try:
        if corr_df is None or corr_df.empty:
            return None, None
        fig = go.Figure(go.Heatmap(
            z=corr_df.values, x=corr_df.columns.tolist(), y=corr_df.index.tolist(),
            colorscale=[[0,"#4A4A4A"],[0.5,"#FAFAF8"],[1,GOLD]],
            zmin=-1, zmax=1,
            text=corr_df.round(2).values, texttemplate="%{text}",
            textfont={"size": 9}, hoverongaps=False,
        ))
        fig.update_layout(title="Correlation Matrix", **LAYOUT)
        return fig, _meta("corr", "Heatmap", "Correlation Matrix",
            "features", "features", "Pairwise Pearson correlation between numeric features.")
    except Exception:
        return None, None

# ── 4. Scatter plot (lowess — no statsmodels needed) ─────────────────────────
def chart_scatter(df, x_col, y_col, color_col=None):
    try:
        sample = _safe_sample(df[[x_col, y_col] +
                               ([color_col] if color_col and color_col in df.columns else [])
                               ].dropna())
        fig = px.scatter(sample, x=x_col, y=y_col, color=color_col,
                         opacity=0.55, trendline="lowess",
                         color_discrete_sequence=PALETTE,
                         title=f"{x_col} vs {y_col}")
        return _apply_theme(fig), _meta("scatter", "Scatter + Trendline",
            f"{x_col} vs {y_col}", x_col, y_col,
            f"Relationship between {x_col} and {y_col} with LOWESS trendline.")
    except Exception:
        return None, None

# ── 5. Box plot ───────────────────────────────────────────────────────────────
def chart_box(df, num_col, cat_col=None):
    try:
        if cat_col and cat_col in df.columns and df[cat_col].nunique() <= 20:
            fig = px.box(df, x=cat_col, y=num_col, color=cat_col,
                         color_discrete_sequence=PALETTE,
                         title=f"{num_col} by {cat_col}")
        else:
            fig = px.box(df, y=num_col, color_discrete_sequence=[GOLD],
                         title=f"Box Plot — {num_col}")
        return _apply_theme(fig), _meta("box", "Box Plot",
            f"Distribution of {num_col}", cat_col or "", num_col,
            f"Quartiles, median and outliers of {num_col}.")
    except Exception:
        return None, None

# ── 6. Pie / donut chart ──────────────────────────────────────────────────────
def chart_pie(df, cat_col, top_n=8):
    try:
        vc = df[cat_col].value_counts().head(top_n)
        other = df[cat_col].value_counts().iloc[top_n:].sum()
        if other > 0:
            vc["Other"] = other
        fig = go.Figure(go.Pie(
            labels=vc.index, values=vc.values, hole=0.4,
            marker=dict(colors=PALETTE[:len(vc)], line=dict(color=BG, width=2)),
            textinfo="label+percent",
        ))
        fig.update_layout(title=f"Composition — {cat_col}", **LAYOUT)
        return fig, _meta("pie", "Donut Chart", f"Composition of {cat_col}",
            cat_col, "proportion", f"Share of each category in {cat_col}.")
    except Exception:
        return None, None

# ── 7. Time series line chart ─────────────────────────────────────────────────
def chart_timeseries(df, dt_col, value_col, freq="M"):
    try:
        ts = df.set_index(dt_col)[value_col].resample(freq).sum().reset_index()
        ts.columns = [dt_col, value_col]
        ts = ts.dropna()
        ts["rolling"] = ts[value_col].rolling(3, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ts[dt_col], y=ts[value_col], name=value_col,
                              marker_color=GOLD, opacity=0.6))
        fig.add_trace(go.Scatter(x=ts[dt_col], y=ts["rolling"], name="3-period avg",
                                  line=dict(color=CHARCOAL, width=2.5)))
        fig.update_layout(title=f"{value_col} over Time ({freq})", **LAYOUT)
        return fig, _meta("ts", "Line + Bar", f"Time series of {value_col}",
            dt_col, value_col, f"Aggregated {value_col} over time with rolling average.")
    except Exception:
        return None, None

# ── 8. Heatmap — time patterns ────────────────────────────────────────────────
def chart_time_heatmap(df, dt_col):
    try:
        s = pd.to_datetime(df[dt_col], errors="coerce").dropna()
        pivot = pd.crosstab(s.dt.day_name(), s.dt.hour)
        day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        pivot = pivot.reindex([d for d in day_order if d in pivot.index])
        fig = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
            colorscale=[[0,BG],[0.5,"#D4C9B0"],[1,GOLD]], hoverongaps=False,
        ))
        fig.update_layout(title=f"Activity Heatmap — {dt_col} (Day × Hour)", **LAYOUT)
        return fig, _meta("time_heat", "Heatmap", "Activity by Day & Hour",
            "Hour", "Day", "Frequency of events by day of week and hour of day.")
    except Exception:
        return None, None

# ── 9. Violin plot ────────────────────────────────────────────────────────────
def chart_violin(df, num_col, cat_col=None):
    try:
        if cat_col and cat_col in df.columns and df[cat_col].nunique() <= 12:
            fig = px.violin(df, x=cat_col, y=num_col, box=True, color=cat_col,
                            color_discrete_sequence=PALETTE,
                            title=f"{num_col} Distribution by {cat_col}")
        else:
            fig = px.violin(df, y=num_col, box=True,
                            color_discrete_sequence=[GOLD],
                            title=f"Violin — {num_col}")
        return _apply_theme(fig), _meta("violin", "Violin Plot",
            f"Distribution shape of {num_col}", cat_col or "", num_col,
            "Full distribution shape including density estimate.")
    except Exception:
        return None, None

# ── 10. Treemap ───────────────────────────────────────────────────────────────
def chart_treemap(df, cat_col, value_col=None, top_n=20):
    try:
        if value_col and value_col in df.columns:
            data = df.groupby(cat_col)[value_col].sum().nlargest(top_n).reset_index()
            v_col = value_col
        else:
            data = df[cat_col].value_counts().head(top_n).reset_index()
            data.columns = [cat_col, "count"]
            v_col = "count"
        fig = px.treemap(data, path=[cat_col], values=v_col,
                         color=v_col, color_continuous_scale=[[0,"#D4C9B0"],[1,GOLD]],
                         title=f"Treemap — {cat_col}")
        fig.update_layout(**LAYOUT, coloraxis_showscale=False)
        return fig, _meta("treemap", "Treemap", f"Proportional area by {cat_col}",
            cat_col, v_col, "Proportional representation of category sizes.")
    except Exception:
        return None, None

# ── 11. Pair plot ─────────────────────────────────────────────────────────────
def chart_pairplot(df, numeric_cols, max_cols=5):
    try:
        cols = [c for c in numeric_cols[:max_cols] if c in df.columns]
        if len(cols) < 2:
            return None, None
        sample = df[cols].dropna()
        sample = sample.sample(min(1500, len(sample)), random_state=42)
        fig = px.scatter_matrix(sample, dimensions=cols,
                                color_discrete_sequence=[GOLD],
                                title="Pair Plot — Numeric Features")
        fig.update_traces(diagonal_visible=True, showupperhalf=False,
                          marker=dict(size=3, opacity=0.4))
        return _apply_theme(fig), _meta("pair", "Scatter Matrix",
            "Pairwise relationships", "numeric features", "numeric features",
            "Pairwise scatter plots for all numeric column combinations.")
    except Exception:
        return None, None

# ── 12. Stacked bar ───────────────────────────────────────────────────────────
def chart_stacked_bar(df, cat_col_x, cat_col_hue, top_n=8):
    try:
        top_x   = df[cat_col_x].value_counts().head(top_n).index
        top_hue = df[cat_col_hue].value_counts().head(6).index
        sub     = df[df[cat_col_x].isin(top_x) & df[cat_col_hue].isin(top_hue)]
        pivot   = pd.crosstab(sub[cat_col_x], sub[cat_col_hue], normalize="index") * 100
        fig = go.Figure()
        for i, col in enumerate(pivot.columns):
            fig.add_trace(go.Bar(name=str(col), x=pivot.index, y=pivot[col],
                                  marker_color=PALETTE[i % len(PALETTE)]))
        fig.update_layout(barmode="stack",
                          title=f"{cat_col_hue} by {cat_col_x} (%)",
                          yaxis_title="Percentage (%)", **LAYOUT)
        return fig, _meta("stacked", "Stacked Bar",
            f"{cat_col_hue} composition by {cat_col_x}",
            cat_col_x, cat_col_hue,
            "Percentage composition showing how two categorical variables relate.")
    except Exception:
        return None, None

# ── 13. Histogram grid ────────────────────────────────────────────────────────
def chart_histogram_grid(df, numeric_cols, max_cols=6):
    try:
        cols  = [c for c in numeric_cols[:max_cols] if c in df.columns]
        if not cols:
            return None, None
        ncols = min(3, len(cols))
        nrows = (len(cols) + ncols - 1) // ncols
        fig   = make_subplots(rows=nrows, cols=ncols,
                              subplot_titles=cols, vertical_spacing=0.12)
        for i, col in enumerate(cols):
            r, c_ = divmod(i, ncols)
            fig.add_trace(go.Histogram(x=df[col].dropna(), nbinsx=40,
                                        marker_color=PALETTE[i % len(PALETTE)],
                                        showlegend=False), row=r+1, col=c_+1)
        fig.update_layout(title="Numeric Distributions Overview", **LAYOUT)
        return fig, _meta("hist_grid", "Histogram Grid",
            "Distribution overview of numeric columns", "value", "frequency",
            "Side-by-side histograms for all numeric features.")
    except Exception:
        return None, None

# ── 14. Funnel chart ──────────────────────────────────────────────────────────
def chart_funnel(df, cat_col):
    try:
        vc = df[cat_col].value_counts().reset_index()
        vc.columns = [cat_col, "count"]
        fig = go.Figure(go.Funnel(
            y=vc[cat_col], x=vc["count"],
            textinfo="value+percent initial",
            marker=dict(color=PALETTE[:len(vc)])
        ))
        fig.update_layout(title=f"Funnel — {cat_col}", **LAYOUT)
        return fig, _meta("funnel", "Funnel Chart", f"Stage breakdown of {cat_col}",
            cat_col, "count", "Volume at each stage showing drop-off rates.")
    except Exception:
        return None, None

# ── 15. Word cloud ────────────────────────────────────────────────────────────
def chart_wordcloud(df, text_col):
    if not _HAS_WORDCLOUD:
        return None, None
    try:
        import matplotlib.pyplot as plt
        text = " ".join(df[text_col].dropna().astype(str).tolist())
        if len(text.strip()) < 20:
            return None, None
        wc = WordCloud(width=900, height=450, background_color="#FAFAF8",
                       colormap="YlOrBr", max_words=120,
                       collocations=False).generate(text)
        fig_mpl, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_facecolor(BG)
        fig_mpl.patch.set_facecolor(BG)
        plt.tight_layout(pad=0)
        buf = io.BytesIO()
        fig_mpl.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=BG)
        plt.close(fig_mpl)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        return b64, _meta("wordcloud", "Word Cloud",
            f"Most frequent words in {text_col}", text_col, "frequency",
            "Visual frequency map of text content.")
    except Exception:
        return None, None

# ── 16. Geospatial scatter map ────────────────────────────────────────────────
def chart_geo_scatter(df, lat_col, lng_col, value_col=None, sample=5000):
    try:
        cols = [lat_col, lng_col] + ([value_col] if value_col else [])
        sub  = df[cols].dropna()
        sub  = sub.sample(min(sample, len(sub)), random_state=42)
        kwargs = dict(lat=lat_col, lon=lng_col, opacity=0.5,
                      zoom=2, mapbox_style="carto-positron",
                      title="Geospatial Distribution")
        if value_col:
            kwargs["color"] = value_col
            kwargs["color_continuous_scale"] = [[0,"#D4C9B0"],[1,GOLD]]
        fig = px.scatter_mapbox(sub, **kwargs)
        fig.update_layout(paper_bgcolor=BG, margin=dict(t=50,b=0,l=0,r=0))
        return fig, _meta("geo", "Scatter Map", "Geographic distribution",
            lng_col, lat_col, "Spatial distribution of records on a map.")
    except Exception:
        return None, None

# ── Master chart builder ──────────────────────────────────────────────────────
def build_all_charts(df, profile, corr_df):
    charts = []

    def add(fig, meta):
        if fig is not None and meta is not None:
            charts.append({"fig": fig, "meta": meta, "insight": "", "img_b64": None})

    # Numeric distributions (top 3)
    for col in profile.numeric_cols[:3]:
        if col in df.columns:
            add(*chart_distribution(df, col))

    # Histogram grid
    add(*chart_histogram_grid(df, profile.numeric_cols))

    # Correlation heatmap
    add(*chart_correlation(corr_df))

    # Scatter (top numeric pairs)
    nums = [c for c in profile.numeric_cols[:4] if c in df.columns]
    if len(nums) >= 2:
        add(*chart_scatter(df, nums[0], nums[1]))
        if len(nums) >= 3:
            add(*chart_scatter(df, nums[0], nums[2]))

    # Pair plot
    add(*chart_pairplot(df, profile.numeric_cols))

    # Categorical bar + pie
    for col in profile.categorical_cols[:3]:
        if col in df.columns and df[col].nunique() <= 50:
            add(*chart_top_categories(df, col, profile.target_col))
            add(*chart_pie(df, col))

    # Box and violin
    if profile.numeric_cols and profile.categorical_cols:
        num = profile.numeric_cols[0]
        cat = next((c for c in profile.categorical_cols
                    if c in df.columns and df[c].nunique() <= 12), None)
        if cat:
            add(*chart_box(df, num, cat))
            add(*chart_violin(df, num, cat))

    # Treemap
    if profile.categorical_cols:
        col = profile.categorical_cols[0]
        if col in df.columns:
            add(*chart_treemap(df, col, profile.target_col))

    # Stacked bar
    cats = [c for c in profile.categorical_cols
            if c in df.columns and 2 <= df[c].nunique() <= 20]
    if len(cats) >= 2:
        add(*chart_stacked_bar(df, cats[0], cats[1]))

    # Funnel
    stage_cols = [c for c in profile.categorical_cols
                  if any(kw in c.lower() for kw in
                         ["status","stage","state","type","phase"])
                  and c in df.columns and df[c].nunique() <= 12]
    if stage_cols:
        add(*chart_funnel(df, stage_cols[0]))

    # Time series
    if profile.has_timeseries and profile.target_col:
        dt_col = profile.datetime_cols[0]
        if pd.api.types.is_datetime64_any_dtype(df[dt_col]):
            add(*chart_timeseries(df, dt_col, profile.target_col))
            add(*chart_time_heatmap(df, dt_col))

    # Geospatial
    if profile.has_geospatial:
        add(*chart_geo_scatter(df, profile.geo_lat_col,
                                profile.geo_lng_col, profile.target_col))

    # Word cloud
    if profile.has_text and _HAS_WORDCLOUD:
        for col in profile.text_cols[:1]:
            b64, meta = chart_wordcloud(df, col)
            if b64 and meta:
                charts.append({"fig": None, "img_b64": b64,
                                "meta": meta, "insight": ""})

    return charts
