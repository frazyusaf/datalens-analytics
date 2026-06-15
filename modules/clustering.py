"""
clustering.py — Unsupervised Learning Module
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Features:
  - Auto K-Means with Elbow + Silhouette validation
  - PCA 2D/3D projection for cluster visualization
  - Cluster profiling (mean stats per cluster)
  - RFM detection & segmentation (if applicable columns found)
"""

import re
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from dataclasses import dataclass, field

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
BG       = "#FAFAF8"
GRID     = "#E8E0D0"
PALETTE  = ["#B8963E","#4A4A4A","#7D9B76","#C17B4E","#6B7FA3",
            "#A67C52","#8E7BB5","#5B8A6E","#D4956A","#3D6B5E"]
LAYOUT   = dict(template="plotly_white",
                font=dict(family="Georgia, serif", color="#4A4A4A"),
                title_font=dict(family="Georgia, serif", size=15, color=CHARCOAL),
                paper_bgcolor=BG, plot_bgcolor=BG,
                margin=dict(t=55, b=45, l=55, r=25))


# ── Data prep ─────────────────────────────────────────────────────────────────
def prepare_cluster_data(df: pd.DataFrame,
                          numeric_cols: list[str],
                          max_cols: int = 8) -> tuple[np.ndarray, list[str], StandardScaler]:
    cols   = [c for c in numeric_cols[:max_cols] if c in df.columns]
    subset = df[cols].dropna()
    scaler = StandardScaler()
    X      = scaler.fit_transform(subset)
    return X, cols, scaler, subset.index


# ── Elbow + Silhouette ────────────────────────────────────────────────────────
def find_optimal_k(X: np.ndarray, k_range: range = range(2, 11)) -> dict:
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, km.labels_))

    best_k_sil = list(k_range)[int(np.argmax(sil_scores))]

    # Elbow via second derivative
    d2 = np.diff(np.diff(inertias))
    best_k_elbow = list(k_range)[int(np.argmax(d2)) + 1]

    return {
        "k_range":     list(k_range),
        "inertias":    inertias,
        "sil_scores":  sil_scores,
        "best_k_sil":  best_k_sil,
        "best_k_elbow":best_k_elbow,
        "recommended": best_k_sil,
    }


def plot_elbow_silhouette(results: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Elbow Method — Inertia",
                                        "Silhouette Score by K"))
    k = results["k_range"]

    fig.add_trace(go.Scatter(x=k, y=results["inertias"],
                              mode="lines+markers",
                              line=dict(color=GOLD, width=2.5),
                              marker=dict(size=7, color=CHARCOAL),
                              name="Inertia"), row=1, col=1)

    fig.add_trace(go.Scatter(x=k, y=results["sil_scores"],
                              mode="lines+markers",
                              line=dict(color=CHARCOAL, width=2.5),
                              marker=dict(size=7, color=GOLD),
                              name="Silhouette"), row=1, col=2)

    # Mark best K
    best = results["recommended"]
    best_idx = k.index(best)
    fig.add_vline(x=best, line_dash="dash", line_color=GOLD,
                  annotation_text=f"Best K={best}", row=1, col=1)
    fig.add_vline(x=best, line_dash="dash", line_color=GOLD,
                  annotation_text=f"Best K={best}", row=1, col=2)

    fig.update_layout(title="K-Means Cluster Count Validation", **LAYOUT)
    return fig


# ── K-Means fit ───────────────────────────────────────────────────────────────
def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    return km


# ── PCA projection ────────────────────────────────────────────────────────────
def pca_projection(X: np.ndarray, n_components: int = 2):
    pca     = PCA(n_components=n_components, random_state=42)
    coords  = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_
    return coords, var_exp


def plot_clusters_2d(coords, labels, var_exp) -> go.Figure:
    df_plot = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "Cluster": labels.astype(str)
    })
    fig = px.scatter(df_plot, x="PC1", y="PC2", color="Cluster",
                     opacity=0.65,
                     color_discrete_sequence=PALETTE,
                     title=f"K-Means Clusters — PCA 2D "
                           f"({var_exp[0]*100:.1f}% + {var_exp[1]*100:.1f}% variance explained)")
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(**LAYOUT)
    return fig


def plot_clusters_3d(coords, labels, var_exp) -> go.Figure:
    df_plot = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1], "PC3": coords[:, 2],
        "Cluster": labels.astype(str)
    })
    fig = px.scatter_3d(df_plot, x="PC1", y="PC2", z="PC3",
                         color="Cluster", opacity=0.55,
                         color_discrete_sequence=PALETTE,
                         title="K-Means Clusters — PCA 3D Projection")
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(**LAYOUT)
    return fig


# ── Cluster profile ───────────────────────────────────────────────────────────
def cluster_profile(df: pd.DataFrame, feature_cols: list[str],
                    labels: np.ndarray, valid_idx) -> pd.DataFrame:
    sub = df.loc[valid_idx, feature_cols].copy()
    sub["Cluster"] = labels
    profile = sub.groupby("Cluster").agg(["mean", "std", "count"]).round(2)
    profile.columns = ["__".join(c) for c in profile.columns]
    profile.index = [f"Cluster {i}" for i in profile.index]
    return profile


def plot_cluster_radar(profile_df: pd.DataFrame,
                        feature_cols: list[str]) -> go.Figure:
    mean_cols = [f"{c}__mean" for c in feature_cols if f"{c}__mean" in profile_df.columns]
    if not mean_cols:
        return None
    categories = [c.replace("__mean", "") for c in mean_cols]
    fig = go.Figure()
    for cluster in profile_df.index:
        values = profile_df.loc[cluster, mean_cols].tolist()
        values += values[:1]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill="toself",
            name=cluster,
            line=dict(width=2),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title="Cluster Feature Radar",
        **LAYOUT
    )
    return fig


# ── RFM detection ─────────────────────────────────────────────────────────────
_R_PAT = re.compile(r"(recency|recent|last_purchase|days_since|last_order)", re.I)
_F_PAT = re.compile(r"(frequency|freq|count|orders|purchases|transactions)", re.I)
_M_PAT = re.compile(r"(monetary|revenue|spend|amount|value|total|sales|price)", re.I)


def detect_rfm_columns(df: pd.DataFrame,
                        numeric_cols: list[str]) -> dict | None:
    r_col = next((c for c in numeric_cols if _R_PAT.search(c)), None)
    f_col = next((c for c in numeric_cols if _F_PAT.search(c)), None)
    m_col = next((c for c in numeric_cols if _M_PAT.search(c)), None)
    if sum(x is not None for x in [r_col, f_col, m_col]) >= 2:
        return {"R": r_col, "F": f_col, "M": m_col}
    return None


def build_rfm(df: pd.DataFrame, rfm_cols: dict,
              dt_col: str | None = None,
              customer_col: str | None = None) -> pd.DataFrame | None:
    """
    Build RFM table from raw transaction data if datetime + customer cols exist.
    Falls back to using pre-computed RFM columns if detected.
    """
    if all(rfm_cols.values()):
        rfm = df[[rfm_cols["R"], rfm_cols["F"], rfm_cols["M"]]].dropna().copy()
        rfm.columns = ["Recency", "Frequency", "Monetary"]
    elif dt_col and customer_col:
        snap = df[dt_col].max() + pd.Timedelta(days=1)
        rfm  = df.groupby(customer_col).agg(
            Recency   = (dt_col,   lambda x: (snap - x.max()).days),
            Frequency = (customer_col, "count"),
            Monetary  = (rfm_cols.get("M") or df.select_dtypes("number").columns[0],
                         "sum"),
        ).reset_index(drop=True)
    else:
        return None

    # Score 1–5
    rfm["R_score"] = pd.qcut(rfm["Recency"],   5, labels=[5,4,3,2,1], duplicates="drop").astype(float)
    rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"),
                              5, labels=[1,2,3,4,5], duplicates="drop").astype(float)
    rfm["M_score"] = pd.qcut(rfm["Monetary"],  5, labels=[1,2,3,4,5], duplicates="drop").astype(float)
    rfm["RFM"]     = rfm[["R_score","F_score","M_score"]].sum(axis=1)

    def segment(s):
        if s >= 13: return "Champions"
        if s >= 10: return "Loyal"
        if s >= 7:  return "Potential"
        if s >= 5:  return "At Risk"
        return "Lost"

    rfm["Segment"] = rfm["RFM"].apply(segment)
    return rfm


def plot_rfm_segments(rfm: pd.DataFrame) -> go.Figure:
    seg_colors = {
        "Champions": "#B8963E", "Loyal": "#7D9B76",
        "Potential": "#6B7FA3", "At Risk": "#C17B4E", "Lost": "#4A4A4A"
    }
    counts = rfm["Segment"].value_counts()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=[seg_colors.get(s, GOLD) for s in counts.index],
        text=counts.values, textposition="outside"
    ))
    fig.update_layout(title="RFM Customer Segments", **LAYOUT)
    return fig


def plot_rfm_3d(rfm: pd.DataFrame) -> go.Figure:
    sample = rfm.sample(min(3000, len(rfm)), random_state=42)
    seg_colors = {
        "Champions": "#B8963E", "Loyal": "#7D9B76",
        "Potential": "#6B7FA3", "At Risk": "#C17B4E", "Lost": "#4A4A4A"
    }
    fig = px.scatter_3d(sample, x="Recency", y="Frequency", z="Monetary",
                         color="Segment",
                         color_discrete_map=seg_colors,
                         opacity=0.6,
                         title="RFM Customer Space — 3D")
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(**LAYOUT)
    return fig
