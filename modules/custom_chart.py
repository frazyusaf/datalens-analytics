"""
custom_chart.py — Interactive Custom Chart Builder
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Lets users pick chart type + axes from valid column options.
Shows only columns that make sense for each axis role.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
SLATE    = "#4A4A4A"
BG       = "#FAFAF8"
GRID     = "#E8E0D0"
PALETTE  = ["#B8963E","#4A4A4A","#7D9B76","#C17B4E","#6B7FA3",
            "#A67C52","#8E7BB5","#5B8A6E","#D4956A","#3D6B5E"]
LAYOUT   = dict(template="plotly_white",
                font=dict(family="Georgia, serif", color=SLATE),
                title_font=dict(family="Georgia, serif", size=15, color=CHARCOAL),
                paper_bgcolor=BG, plot_bgcolor=BG,
                margin=dict(t=60, b=50, l=60, r=30),
                colorway=PALETTE)

# ── Chart catalogue ───────────────────────────────────────────────────────────
# Each entry defines what column types are valid for X, Y, Color axes
CHART_CATALOGUE = {
    "Bar Chart": {
        "icon": "📊",
        "description": "Compare values across categories",
        "x":     {"label": "Category (X axis)",  "types": ["categorical","boolean"]},
        "y":     {"label": "Value (Y axis)",      "types": ["numeric"], "optional": False},
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean"], "optional": True},
        "extra": []
    },
    "Horizontal Bar": {
        "icon": "📊",
        "description": "Same as bar chart but horizontal — better for long labels",
        "x":     {"label": "Value (X axis)",      "types": ["numeric"]},
        "y":     {"label": "Category (Y axis)",   "types": ["categorical","boolean"]},
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean"], "optional": True},
        "extra": []
    },
    "Scatter Plot": {
        "icon": "🔵",
        "description": "Relationship between two numeric columns",
        "x":     {"label": "X axis (numeric)",    "types": ["numeric"]},
        "y":     {"label": "Y axis (numeric)",    "types": ["numeric"]},
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean","numeric"], "optional": True},
        "extra": ["trendline", "size_col"]
    },
    "Line Chart": {
        "icon": "📈",
        "description": "Trend over time or ordered sequence",
        "x":     {"label": "X axis (datetime or numeric)", "types": ["datetime","numeric"]},
        "y":     {"label": "Y axis (numeric)",             "types": ["numeric"]},
        "color": {"label": "Group by (optional)",          "types": ["categorical"], "optional": True},
        "extra": []
    },
    "Box Plot": {
        "icon": "📦",
        "description": "Distribution and outliers of a numeric column",
        "x":     {"label": "Group by (optional categorical)", "types": ["categorical","boolean"], "optional": True},
        "y":     {"label": "Value (numeric)",                 "types": ["numeric"]},
        "color": {"label": "Color by (optional)",             "types": ["categorical","boolean"], "optional": True},
        "extra": []
    },
    "Violin Plot": {
        "icon": "🎻",
        "description": "Full distribution shape by group",
        "x":     {"label": "Group by (optional categorical)", "types": ["categorical","boolean"], "optional": True},
        "y":     {"label": "Value (numeric)",                 "types": ["numeric"]},
        "color": {"label": "Color by (optional)",             "types": ["categorical","boolean"], "optional": True},
        "extra": []
    },
    "Histogram": {
        "icon": "📉",
        "description": "Frequency distribution of a numeric column",
        "x":     {"label": "Column (numeric)",    "types": ["numeric"]},
        "y":     None,
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean"], "optional": True},
        "extra": ["bins", "marginal"]
    },
    "Pie Chart": {
        "icon": "🥧",
        "description": "Part-to-whole composition",
        "x":     {"label": "Category",           "types": ["categorical","boolean"]},
        "y":     {"label": "Value (optional)",   "types": ["numeric"], "optional": True},
        "color": None,
        "extra": ["top_n"]
    },
    "Heatmap": {
        "icon": "🌡️",
        "description": "Matrix of values between two categorical columns",
        "x":     {"label": "X axis (categorical)", "types": ["categorical","boolean"]},
        "y":     {"label": "Y axis (categorical)", "types": ["categorical","boolean"]},
        "color": {"label": "Value (numeric)",      "types": ["numeric"], "optional": False},
        "extra": []
    },
    "Bubble Chart": {
        "icon": "🫧",
        "description": "Scatter plot with bubble size as a third dimension",
        "x":     {"label": "X axis (numeric)",    "types": ["numeric"]},
        "y":     {"label": "Y axis (numeric)",    "types": ["numeric"]},
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean","numeric"], "optional": True},
        "extra": ["size_col"]
    },
    "Strip Plot": {
        "icon": "🎯",
        "description": "Individual data points by category — like a scatter + box hybrid",
        "x":     {"label": "Category (X axis)",   "types": ["categorical","boolean"]},
        "y":     {"label": "Value (numeric)",      "types": ["numeric"]},
        "color": {"label": "Color by (optional)", "types": ["categorical","boolean"], "optional": True},
        "extra": []
    },
    "Area Chart": {
        "icon": "🏔️",
        "description": "Filled line chart — great for cumulative trends",
        "x":     {"label": "X axis (datetime or numeric)", "types": ["datetime","numeric"]},
        "y":     {"label": "Y axis (numeric)",             "types": ["numeric"]},
        "color": {"label": "Group by (optional)",          "types": ["categorical"], "optional": True},
        "extra": []
    },
    "Treemap": {
        "icon": "🗺️",
        "description": "Proportional area by category",
        "x":     {"label": "Category",          "types": ["categorical","boolean"]},
        "y":     {"label": "Value (numeric)",   "types": ["numeric"], "optional": True},
        "color": None,
        "extra": ["top_n"]
    },
    "Funnel Chart": {
        "icon": "🔻",
        "description": "Stage-by-stage drop-off visualization",
        "x":     {"label": "Stage / Category",  "types": ["categorical","boolean"]},
        "y":     {"label": "Value (optional)",  "types": ["numeric"], "optional": True},
        "color": None,
        "extra": []
    },
}


# ── Column classifier ─────────────────────────────────────────────────────────
def get_columns_by_type(df: pd.DataFrame, profile) -> dict:
    """Return dict of column lists by role."""
    return {
        "numeric":     [c for c in profile.numeric_cols     if c in df.columns],
        "categorical": [c for c in profile.categorical_cols if c in df.columns
                        and df[c].nunique() <= 100],
        "datetime":    [c for c in profile.datetime_cols    if c in df.columns],
        "boolean":     [c for c in profile.boolean_cols     if c in df.columns],
        "all":         list(df.columns),
    }

def valid_cols_for_role(col_types: dict, allowed_types: list) -> list:
    """Return columns valid for a given axis role."""
    result = []
    for t in allowed_types:
        result.extend(col_types.get(t, []))
    return list(dict.fromkeys(result))  # deduplicate, preserve order


# ── Chart renderer ────────────────────────────────────────────────────────────
def build_custom_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str | None,
    y_col: str | None,
    color_col: str | None,
    extra_opts: dict,
) -> tuple[go.Figure | None, str]:
    """
    Build the requested chart. Returns (fig, error_message).
    error_message is empty string on success.
    """
    try:
        sample_size = extra_opts.get("sample_size", 5000)
        df_plot = df.sample(min(sample_size, len(df)), random_state=42) \
                  if len(df) > sample_size else df.copy()

        color_arg   = color_col if color_col and color_col != "— None —" else None
        title       = f"{chart_type}  |  " + \
                      (f"{y_col} by {x_col}" if x_col and y_col else
                       x_col or y_col or chart_type)

        fig = None

        # ── Bar Chart ─────────────────────────────────────────────────────────
        if chart_type == "Bar Chart":
            agg = extra_opts.get("aggregation", "sum")
            if y_col:
                data = getattr(df.groupby(x_col)[y_col], agg)().reset_index()
            else:
                data = df[x_col].value_counts().reset_index()
                data.columns = [x_col, "count"]
                y_col = "count"
            top_n = extra_opts.get("top_n", 20)
            data  = data.nlargest(top_n, data.columns[1])
            fig   = px.bar(data, x=x_col, y=data.columns[1],
                           color=color_arg or data.columns[1],
                           color_discrete_sequence=PALETTE,
                           title=title)
            if not color_arg:
                fig.update_coloraxes(showscale=False)

        # ── Horizontal Bar ────────────────────────────────────────────────────
        elif chart_type == "Horizontal Bar":
            agg  = extra_opts.get("aggregation", "sum")
            top_n = extra_opts.get("top_n", 20)
            data = getattr(df.groupby(y_col)[x_col], agg)().nlargest(top_n).reset_index()
            fig  = px.bar(data, x=x_col, y=y_col, orientation="h",
                          color=color_arg,
                          color_discrete_sequence=PALETTE,
                          title=title)

        # ── Scatter Plot ──────────────────────────────────────────────────────
        elif chart_type == "Scatter Plot":
            trendline = extra_opts.get("trendline", "none")
            size_col  = extra_opts.get("size_col")
            size_col  = size_col if size_col and size_col != "— None —" else None
            tl_arg    = trendline if trendline != "none" else None
            fig = px.scatter(df_plot.dropna(subset=[x_col, y_col]),
                             x=x_col, y=y_col,
                             color=color_arg, size=size_col,
                             opacity=0.6, trendline=tl_arg,
                             color_discrete_sequence=PALETTE,
                             title=title)
            fig.update_traces(marker=dict(size=6 if not size_col else None))

        # ── Line Chart ────────────────────────────────────────────────────────
        elif chart_type == "Line Chart":
            grp = extra_opts.get("aggregation", "sum")
            if color_arg:
                data = df.groupby([x_col, color_arg])[y_col].agg(grp).reset_index()
                fig  = px.line(data, x=x_col, y=y_col, color=color_arg,
                               color_discrete_sequence=PALETTE, title=title,
                               markers=True)
            else:
                data = df.groupby(x_col)[y_col].agg(grp).reset_index()
                fig  = px.line(data, x=x_col, y=y_col,
                               color_discrete_sequence=[GOLD], title=title,
                               markers=True)

        # ── Box Plot ──────────────────────────────────────────────────────────
        elif chart_type == "Box Plot":
            fig = px.box(df_plot.dropna(subset=[y_col]),
                         x=x_col, y=y_col, color=color_arg,
                         color_discrete_sequence=PALETTE, title=title)

        # ── Violin Plot ───────────────────────────────────────────────────────
        elif chart_type == "Violin Plot":
            fig = px.violin(df_plot.dropna(subset=[y_col]),
                            x=x_col, y=y_col, color=color_arg, box=True,
                            color_discrete_sequence=PALETTE, title=title)

        # ── Histogram ─────────────────────────────────────────────────────────
        elif chart_type == "Histogram":
            bins     = extra_opts.get("bins", 40)
            marginal = extra_opts.get("marginal", "none")
            mg_arg   = marginal if marginal != "none" else None
            fig = px.histogram(df_plot.dropna(subset=[x_col]),
                               x=x_col, color=color_arg,
                               nbins=bins, marginal=mg_arg,
                               opacity=0.75,
                               color_discrete_sequence=PALETTE, title=title)

        # ── Pie Chart ─────────────────────────────────────────────────────────
        elif chart_type == "Pie Chart":
            top_n = extra_opts.get("top_n", 8)
            if y_col and y_col != "— None —":
                data = df.groupby(x_col)[y_col].sum().nlargest(top_n).reset_index()
                vals = data[y_col]
                labs = data[x_col]
            else:
                vc   = df[x_col].value_counts().head(top_n)
                labs, vals = vc.index, vc.values
            fig = go.Figure(go.Pie(
                labels=labs, values=vals, hole=0.38,
                marker=dict(colors=PALETTE[:top_n],
                            line=dict(color=BG, width=2)),
                textinfo="label+percent",
            ))
            fig.update_layout(title=title)

        # ── Heatmap ───────────────────────────────────────────────────────────
        elif chart_type == "Heatmap":
            if color_col and color_col != "— None —":
                pivot = df.pivot_table(index=y_col, columns=x_col,
                                       values=color_col, aggfunc="mean")
            else:
                pivot = pd.crosstab(df[y_col], df[x_col])
            fig = go.Figure(go.Heatmap(
                z=pivot.values,
                x=[str(c) for c in pivot.columns],
                y=[str(i) for i in pivot.index],
                colorscale=[[0, BG],[0.5,"#D4C9B0"],[1, GOLD]],
            ))
            fig.update_layout(title=title)

        # ── Bubble Chart ──────────────────────────────────────────────────────
        elif chart_type == "Bubble Chart":
            size_col = extra_opts.get("size_col")
            size_col = size_col if size_col and size_col != "— None —" else None
            fig = px.scatter(df_plot.dropna(subset=[x_col, y_col]),
                             x=x_col, y=y_col, color=color_arg,
                             size=size_col, opacity=0.6,
                             color_discrete_sequence=PALETTE, title=title)

        # ── Strip Plot ────────────────────────────────────────────────────────
        elif chart_type == "Strip Plot":
            fig = px.strip(df_plot.dropna(subset=[y_col]),
                           x=x_col, y=y_col, color=color_arg,
                           color_discrete_sequence=PALETTE, title=title)

        # ── Area Chart ────────────────────────────────────────────────────────
        elif chart_type == "Area Chart":
            grp  = extra_opts.get("aggregation", "sum")
            if color_arg:
                data = df.groupby([x_col, color_arg])[y_col].agg(grp).reset_index()
                fig  = px.area(data, x=x_col, y=y_col, color=color_arg,
                               color_discrete_sequence=PALETTE, title=title)
            else:
                data = df.groupby(x_col)[y_col].agg(grp).reset_index()
                fig  = px.area(data, x=x_col, y=y_col,
                               color_discrete_sequence=[GOLD], title=title)

        # ── Treemap ───────────────────────────────────────────────────────────
        elif chart_type == "Treemap":
            top_n = extra_opts.get("top_n", 25)
            if y_col and y_col != "— None —":
                data  = df.groupby(x_col)[y_col].sum().nlargest(top_n).reset_index()
                v_col = y_col
            else:
                data  = df[x_col].value_counts().head(top_n).reset_index()
                data.columns = [x_col, "count"]
                v_col = "count"
            fig = px.treemap(data, path=[x_col], values=v_col,
                             color=v_col,
                             color_continuous_scale=[[0,"#D4C9B0"],[1,GOLD]],
                             title=title)
            fig.update_layout(coloraxis_showscale=False)

        # ── Funnel Chart ──────────────────────────────────────────────────────
        elif chart_type == "Funnel Chart":
            if y_col and y_col != "— None —":
                data = df.groupby(x_col)[y_col].sum().reset_index()
                data = data.sort_values(y_col, ascending=False)
                x_vals, y_vals = data[x_col], data[y_col]
            else:
                vc     = df[x_col].value_counts()
                x_vals = vc.index
                y_vals = vc.values
            fig = go.Figure(go.Funnel(
                y=x_vals, x=y_vals,
                textinfo="value+percent initial",
                marker=dict(color=PALETTE[:len(x_vals)])
            ))
            fig.update_layout(title=title)

        if fig is None:
            return None, f"Chart type '{chart_type}' could not be rendered."

        # Apply theme
        fig.update_layout(**LAYOUT)
        fig.update_xaxes(gridcolor=GRID, linecolor=GRID)
        fig.update_yaxes(gridcolor=GRID, linecolor=GRID)
        return fig, ""

    except Exception as e:
        return None, f"Error building chart: {str(e)}"


# ── Aggregation options ───────────────────────────────────────────────────────
AGG_OPTIONS   = ["sum", "mean", "count", "median", "max", "min"]
MARGINAL_OPTS = ["none", "box", "violin", "rug"]
TRENDLINE_OPTS = ["none", "lowess", "expanding", "rolling"]
