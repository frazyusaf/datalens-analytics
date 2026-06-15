"""
smart_pairs.py — Intelligent X/Y Pair Suggestion
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Uses lowess trendline (no statsmodels needed).
"""

import re
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, spearmanr
from itertools import combinations
from dataclasses import dataclass

CHARCOAL = "#1C1C1E"
GOLD     = "#B8963E"
BG       = "#FAFAF8"
SLATE    = "#4A4A4A"
PALETTE  = ["#B8963E","#4A4A4A","#7D9B76","#C17B4E","#6B7FA3"]
LAYOUT   = dict(template="plotly_white",
                font=dict(family="Georgia, serif", color=SLATE),
                title_font=dict(family="Georgia, serif", size=15, color=CHARCOAL),
                paper_bgcolor=BG, plot_bgcolor=BG,
                margin=dict(t=55, b=45, l=55, r=25))

_SEMANTIC_PAIRS = [
    (re.compile(r"(price|cost|fee|amount|value|revenue|sales|spend)", re.I),
     re.compile(r"(quantity|qty|count|volume|units|orders|frequency)", re.I),
     "Commerce pair: price × quantity"),
    (re.compile(r"(age|tenure|years|experience|seniority)", re.I),
     re.compile(r"(salary|income|pay|wage|compensation|earnings)", re.I),
     "HR pair: age/experience × compensation"),
    (re.compile(r"(marketing|ad|advertising|promo|campaign|spend)", re.I),
     re.compile(r"(sales|revenue|conversions|clicks|roi|return)", re.I),
     "Marketing pair: spend × outcome"),
    (re.compile(r"(delivery|shipping|transit|lead_time|days)", re.I),
     re.compile(r"(satisfaction|score|rating|review|nps)", re.I),
     "Ops pair: delivery time × satisfaction"),
    (re.compile(r"(weight|size|dimension|length|height|area)", re.I),
     re.compile(r"(price|cost|freight|shipping|rate)", re.I),
     "Physical pair: size × cost"),
    (re.compile(r"(temperature|temp|weather|humidity)", re.I),
     re.compile(r"(sales|demand|consumption|usage|power)", re.I),
     "Environmental pair: condition × demand"),
]

def _semantic_score(col_a, col_b):
    for pat_a, pat_b, label in _SEMANTIC_PAIRS:
        if (pat_a.search(col_a) and pat_b.search(col_b)) or \
           (pat_a.search(col_b) and pat_b.search(col_a)):
            return 1.0, label
    return 0.0, ""

@dataclass
class PairScore:
    col_x:      str
    col_y:      str
    pearson_r:  float
    spearman_r: float
    nonlinear:  float
    info_score: float
    semantic:   float
    total:      float
    reason:     str
    tag:        str

def score_pair(df, col_a, col_b, sample=2000):
    try:
        sub = df[[col_a, col_b]].dropna()
        if len(sub) < 20:
            return None
        sub = sub.sample(min(sample, len(sub)), random_state=42)
        x, y = sub[col_a].values, sub[col_b].values
        pr, _ = pearsonr(x, y)
        sr, _ = spearmanr(x, y)
        abs_pr  = abs(pr)
        nonlin  = abs(abs(pr) - abs(sr))
        corr_score = (1.0 if 0.4 <= abs_pr <= 0.75 else
                      0.7 if 0.25 <= abs_pr < 0.4 or 0.75 < abs_pr <= 0.9 else
                      0.3 if abs_pr > 0.9 else 0.1)
        nonlin_score = min(nonlin * 3, 1.0)
        cv_x = np.std(x) / (np.mean(np.abs(x)) + 1e-9)
        cv_y = np.std(y) / (np.mean(np.abs(y)) + 1e-9)
        info_score = min((cv_x + cv_y) / 4, 1.0)
        sem_score, sem_label = _semantic_score(col_a, col_b)
        total = (0.35*corr_score + 0.25*nonlin_score +
                 0.20*info_score + 0.20*sem_score)
        if sem_score > 0:
            tag    = "semantic"
            reason = f"{sem_label} — r={pr:.2f}"
        elif nonlin > 0.15:
            tag    = "nonlinear"
            reason = f"Non-linear relationship (Pearson={pr:.2f} vs Spearman={sr:.2f})"
        elif 0.5 <= abs_pr <= 0.85:
            tag    = "strong_linear"
            reason = f"Strong linear relationship (r={pr:.2f})"
        elif 0.25 <= abs_pr < 0.5:
            tag    = "moderate"
            reason = f"Moderate correlation (r={pr:.2f})"
        else:
            tag    = "weak"
            reason = f"Weak correlation (r={pr:.2f})"
        return PairScore(col_x=col_a, col_y=col_b,
                         pearson_r=round(pr,3), spearman_r=round(sr,3),
                         nonlinear=round(nonlin,3), info_score=round(info_score,3),
                         semantic=sem_score, total=round(total,3),
                         reason=reason, tag=tag)
    except Exception:
        return None

def recommend_pairs(df, numeric_cols, top_n=6):
    cols   = [c for c in numeric_cols if c in df.columns]
    scores = []
    for col_a, col_b in combinations(cols, 2):
        ps = score_pair(df, col_a, col_b)
        if ps:
            scores.append(ps)
    scores.sort(key=lambda s: (-s.semantic, -s.total))
    return scores[:top_n]

def pairs_to_df(pairs):
    return pd.DataFrame([{
        "X Column":   p.col_x, "Y Column": p.col_y,
        "Pearson r":  p.pearson_r, "Spearman r": p.spearman_r,
        "Non-linear": p.nonlinear, "Score": p.total,
        "Tag": p.tag, "Reason": p.reason,
    } for p in pairs])

def plot_smart_scatter(df, pair, color_col=None):
    try:
        cols = [pair.col_x, pair.col_y]
        if color_col and color_col in df.columns:
            cols.append(color_col)
        sub = df[cols].dropna()
        sub = sub.sample(min(3000, len(sub)), random_state=42)

        kwargs = dict(x=pair.col_x, y=pair.col_y, opacity=0.5,
                      trendline="lowess",   # no statsmodels needed
                      title=f"{pair.col_x} vs {pair.col_y}  |  {pair.reason}")
        if color_col and color_col in sub.columns:
            kwargs["color"] = color_col
            kwargs["color_discrete_sequence"] = PALETTE
        else:
            kwargs["color_discrete_sequence"] = [GOLD]

        fig = px.scatter(sub, **kwargs)
        fig.update_traces(marker=dict(size=5))
        tag_colors = {"semantic":"#B8963E","strong_linear":"#27AE60",
                      "nonlinear":"#8E7BB5","moderate":"#6B7FA3","weak":"#888888"}
        fig.add_annotation(
            x=0.02, y=0.97, xref="paper", yref="paper",
            text=f"🏷 {pair.tag.replace('_',' ').title()}",
            showarrow=False,
            font=dict(size=11, color=tag_colors.get(pair.tag, CHARCOAL)),
            bgcolor="rgba(250,250,248,0.85)",
            bordercolor=tag_colors.get(pair.tag, CHARCOAL),
            borderwidth=1, borderpad=4,
        )
        fig.update_layout(**LAYOUT)
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"Could not render: {pair.col_x} vs {pair.col_y}",
                          **LAYOUT)
        return fig

TAG_ICONS = {"semantic":"🔗","strong_linear":"📈",
             "nonlinear":"〰️","moderate":"🔍","weak":"💤"}

def pair_card_html(pair):
    icon = TAG_ICONS.get(pair.tag, "📊")
    return (
        f'<div style="border:1px solid #E8E0D0;border-top:3px solid #B8963E;'
        f'border-radius:6px;padding:0.8rem 1rem;margin-bottom:0.6rem;background:#FFFFFF;">'
        f'<div style="font-size:0.95rem;font-weight:700;color:#1C1C1E;">'
        f'{icon} {pair.col_x} × {pair.col_y}</div>'
        f'<div style="font-size:0.78rem;color:#888;margin:0.2rem 0;">{pair.reason}</div>'
        f'<div style="font-size:0.78rem;color:#B8963E;font-weight:600;">'
        f'Score: {pair.total:.2f} &nbsp;|&nbsp; r={pair.pearson_r}</div></div>'
    )
