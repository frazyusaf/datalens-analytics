"""
app.py — DataLens Analytics Platform v2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Upload any CSV → Full automated analytics pipeline
Multi-provider AI insights (Claude / OpenAI / Gemini)
PDF + Word export  ·  Smart pair detection  ·  Clustering  ·  Stats tests
"""

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="DataLens Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pathlib import Path
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

from modules.security         import (validate_upload, validate_dataframe, scan_for_pii,
                                       sanitize_for_api)
from modules.loader           import load_dataframe, profile_dataset, build_column_summary
from modules.preprocessor     import preprocess, missing_report_df, outlier_report_df
from modules.feature_engineer import engineer_features, feature_log_df
from modules.eda              import (numeric_summary, categorical_summary, correlation_matrix,
                                       top_correlations, generate_eda_narrative,
                                       health_score, distribution_flags)
from modules.visualizer       import build_all_charts
from modules.insights         import rule_based_insight, build_insight_table
from modules.ai_providers     import (PROVIDERS, store_provider_key, get_provider_key,
                                       clear_provider_key, mask_key, validate_key_format,
                                       ai_insight, global_narrative, any_key_configured,
                                       active_provider)
from modules.clustering       import (find_optimal_k, fit_kmeans, pca_projection,
                                       plot_elbow_silhouette, plot_clusters_2d,
                                       plot_clusters_3d, cluster_profile, plot_cluster_radar,
                                       prepare_cluster_data, detect_rfm_columns,
                                       build_rfm, plot_rfm_segments, plot_rfm_3d)
from modules.stats_tests      import (test_normality, test_chi_square, test_group_comparison,
                                       test_correlation_significance, results_to_df,
                                       plot_qq, plot_distribution_fit, plot_group_comparison)
from modules.timeseries       import (build_timeseries, add_rolling, add_trend,
                                       detect_anomalies, forecast_linear, seasonal_decompose_simple,
                                       plot_timeseries_full, plot_decomposition,
                                       plot_anomalies_table)
from modules.smart_pairs      import recommend_pairs, pairs_to_df, plot_smart_scatter, pair_card_html
from modules.exporter         import export_word, export_pdf, export_csv

# ── Session init ──────────────────────────────────────────────────────────────
for key in ["df","profile","rpt","fe_log","charts","corr_df","df_summary",
            "eda_narr","health","stats_all","ts_data","cluster_done","rfm_df"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sidebar-title">⚙ Configuration</div>', unsafe_allow_html=True)
    st.markdown("---")

    # ── AI Providers ─────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-title">🤖 AI Insight Provider</div>', unsafe_allow_html=True)
    provider_options = ["⚡ Rule-Based (Free)"] + [
        f"{v['icon']} {v['name']}" for v in PROVIDERS.values()
    ]
    selected_label = st.radio("provider", provider_options, label_visibility="collapsed")
    use_ai         = selected_label != "⚡ Rule-Based (Free)"
    sel_provider   = None

    if use_ai:
        for pid, pdata in PROVIDERS.items():
            if pdata["icon"] in selected_label:
                sel_provider = pid
                break

        st.markdown("---")
        if sel_provider:
            pdata      = PROVIDERS[sel_provider]
            st.markdown(f'<div class="sidebar-title">🔑 {pdata["name"]} Key</div>',
                        unsafe_allow_html=True)
            existing   = get_provider_key(sel_provider)
            if existing:
                st.success(f"Active: `{mask_key(existing)}`")
                if st.button("🗑 Clear Key", key=f"clear_{sel_provider}",
                              use_container_width=True):
                    clear_provider_key(sel_provider)
                    st.rerun()
            else:
                raw = st.text_input("API Key", type="password",
                                    placeholder=pdata["key_hint"],
                                    label_visibility="collapsed",
                                    key=f"input_{sel_provider}")
                if st.button("Save Key", key=f"save_{sel_provider}",
                              use_container_width=True):
                    if raw:
                        ok, msg = validate_key_format(sel_provider, raw)
                        if ok:
                            store_provider_key(sel_provider, raw)
                            st.success("Key saved for this session.")
                            st.rerun()
                        else:
                            st.error(msg)
            st.markdown(
                '<div style="font-size:0.7rem;color:#888;margin-top:0.3rem;">'
                '🔒 Session-only · Never stored or logged<br>'
                'Only column names + stats sent to AI</div>',
                unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="sidebar-title">🔧 Preprocessing</div>', unsafe_allow_html=True)
    opt_dupes      = st.toggle("Remove duplicates",       value=True)
    opt_missing    = st.toggle("Handle missing values",    value=True)
    opt_drop_null  = st.toggle("Drop >60% null columns",   value=True)
    opt_feat_eng   = st.toggle("Feature engineering",      value=True)

    st.markdown("---")
    st.markdown('<div class="sidebar-title">📐 Analytics Modules</div>', unsafe_allow_html=True)
    opt_clustering = st.toggle("Clustering + RFM",        value=True)
    opt_stats      = st.toggle("Statistical Tests",        value=True)
    opt_timeseries = st.toggle("Time Series Analysis",     value=True)
    opt_smartpairs = st.toggle("Smart Pair Suggestions",   value=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.7rem;color:#888;text-align:center;">'
        'DataLens Analytics · AIN-375L OEL<br>'
        'All data stays in your browser session.</div>',
        unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<div class="app-header">
  <h1>📊 DataLens Analytics</h1>
  <div class="subtitle">Automated Data Visualization & Insight Platform · AIN-375L OEL</div>
</div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# UPLOAD
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">1 · Upload Dataset</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Drop CSV", type=["csv","tsv"], label_visibility="collapsed")

if not uploaded:
    st.markdown("""
    <div class="upload-zone">
      <div style="font-size:2.5rem;">📂</div>
      <div style="font-size:1rem;color:#4A4A4A;margin-top:0.5rem;">Drop a CSV file above to begin</div>
      <div style="font-size:0.8rem;color:#888;margin-top:0.4rem;">
        Full pipeline: Preprocessing → EDA → 16+ Charts → Clustering → Stats → Export
      </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

# ── Validate & load ───────────────────────────────────────────────────────────
ok, err = validate_upload(uploaded)
if not ok:
    st.error(f"❌ {err}"); st.stop()

with st.spinner("Loading file…"):
    try:
        df_raw, load_info = load_dataframe(uploaded)
    except ValueError as e:
        st.error(f"❌ {e}"); st.stop()

ok2, err2 = validate_dataframe(df_raw)
if not ok2:
    st.error(f"❌ {err2}"); st.stop()

st.success(f"✅ {load_info}")

pii = scan_for_pii(df_raw)
if pii:
    pii_cols = ", ".join(f"`{c}`" for cols in pii.values() for c in cols)
    st.markdown(
        f'<div class="pii-warning">⚠️ <strong>Possible PII detected</strong> in: {pii_cols}. '
        'Processed in-session only. AI mode sends only summary stats — never raw values.</div>',
        unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PREPROCESSING
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">2 · Preprocessing & Cleaning</div>', unsafe_allow_html=True)

with st.spinner("Cleaning data…"):
    profile  = profile_dataset(df_raw.copy())
    df_clean, rpt = preprocess(df_raw.copy(), profile,
                                remove_duplicates=opt_dupes,
                                handle_missing=opt_missing,
                                drop_high_null_cols=opt_drop_null)

c1,c2,c3,c4,c5 = st.columns(5)
for col_, (val,lbl) in zip([c1,c2,c3,c4,c5],[
    (f"{df_clean.shape[0]:,}","Rows"),
    (str(df_clean.shape[1]),"Columns"),
    (str(rpt.duplicates_removed),"Dupes Removed"),
    (str(len(rpt.missing_summary)),"Null Columns"),
    (str(len(rpt.outlier_summary)),"Outlier Cols"),
]):
    col_.markdown(
        f'<div class="metric-card"><div class="metric-value">{val}</div>'
        f'<div class="metric-label">{lbl}</div></div>', unsafe_allow_html=True)

with st.expander("📋 Column Profile"):
    st.dataframe(build_column_summary(df_clean, profile), use_container_width=True, hide_index=True)

miss_df = missing_report_df(rpt)
if not miss_df.empty:
    with st.expander(f"🩹 Missing Values ({len(miss_df)} cols)"):
        st.dataframe(miss_df, use_container_width=True, hide_index=True)

out_df = outlier_report_df(rpt)
if not out_df.empty:
    with st.expander(f"⚠️ Outliers ({len(out_df)} cols)"):
        st.dataframe(out_df, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════
if opt_feat_eng:
    st.markdown('<div class="section-title">3 · Feature Engineering</div>', unsafe_allow_html=True)
    with st.spinner("Engineering features…"):
        df_work, fe_log, profile = engineer_features(df_clean.copy(), profile)
    fe_df = feature_log_df(fe_log)
    if not fe_df.empty:
        st.success(f"✅ {len(fe_df)} new features created.")
        with st.expander("📐 Feature Log"):
            st.dataframe(fe_df, use_container_width=True, hide_index=True)
    else:
        st.info("No additional features derived.")
else:
    df_work = df_clean

# ═══════════════════════════════════════════════════════════════
# EDA
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">4 · Exploratory Data Analysis</div>', unsafe_allow_html=True)

health    = health_score(df_work, profile)
eda_narr  = generate_eda_narrative(df_work, profile)
corr_df   = correlation_matrix(df_work, profile.numeric_cols)
df_summary = sanitize_for_api(df_work)

# Health metrics
hc = st.columns(5)
for col_, (lbl, val) in zip(hc, list(health.items())[:5]):
    col_.markdown(
        f'<div class="metric-card"><div class="metric-value">{val}</div>'
        f'<div class="metric-label">{lbl}</div></div>', unsafe_allow_html=True)

with st.expander("📝 Dataset Narrative", expanded=True):
    for pt in eda_narr:
        st.markdown(f"• {pt}")

t1,t2,t3,t4 = st.tabs(["📊 Numeric","🏷 Categorical","🔗 Correlations","📐 Distributions"])
with t1:
    ns = numeric_summary(df_work, profile.numeric_cols)
    st.dataframe(ns.style.format("{:.3f}", na_rep="—") if not ns.empty else ns,
                 use_container_width=True)
with t2:
    cs = categorical_summary(df_work, profile.categorical_cols[:6])
    if cs:
        for i in range(0, len(cs), 3):
            cols_ = st.columns(3)
            for j,(cname,freq) in enumerate(list(cs.items())[i:i+3]):
                with cols_[j]:
                    st.caption(f"**{cname}**")
                    st.dataframe(freq, use_container_width=True, hide_index=True, height=180)
    else:
        st.info("No categorical columns.")
with t3:
    tc = top_correlations(corr_df)
    st.dataframe(tc.style.format({"Correlation":"{:.3f}"}) if not tc.empty else tc,
                 use_container_width=True, hide_index=True)
with t4:
    df_ = distribution_flags(df_work, profile.numeric_cols)
    st.dataframe(df_, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════
# SMART PAIR SUGGESTIONS
# ═══════════════════════════════════════════════════════════════
if opt_smartpairs and len(profile.numeric_cols) >= 2:
    st.markdown('<div class="section-title">5 · Smart X/Y Pair Suggestions</div>', unsafe_allow_html=True)

    with st.spinner("Scoring column pairs…"):
        pairs = recommend_pairs(df_work, profile.numeric_cols, top_n=6)

    if pairs:
        st.markdown("These pairs were selected by scoring **correlation strength, non-linearity, "
                    "semantic name matching, and information content.**")

        pair_tbl = pairs_to_df(pairs)
        with st.expander("📊 Pair Scoring Table"):
            st.dataframe(pair_tbl, use_container_width=True, hide_index=True)

        color_hint = next((c for c in profile.categorical_cols
                           if c in df_work.columns and df_work[c].nunique() <= 10), None)

        # Show top 4 pairs as scatter plots
        st.markdown("**Top Recommended Scatter Plots:**")
        for i in range(0, min(4, len(pairs)), 2):
            row_pairs = pairs[i:i+2]
            cols_ = st.columns(len(row_pairs))
            for j, pair in enumerate(row_pairs):
                with cols_[j]:
                    st.markdown(pair_card_html(pair), unsafe_allow_html=True)
                    fig = plot_smart_scatter(df_work, pair, color_hint)
                    st.plotly_chart(fig, use_container_width=True,
                                    config={"displaylogo": False})
    else:
        st.info("Need at least 2 numeric columns for pair analysis.")

# ═══════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">6 · Visualizations & Insights</div>', unsafe_allow_html=True)

if use_ai and sel_provider and get_provider_key(sel_provider):
    mode_badge = f'<span class="badge badge-info">{PROVIDERS[sel_provider]["icon"]} {PROVIDERS[sel_provider]["name"]}</span>'
else:
    mode_badge = '<span class="badge badge-success">⚡ Rule-Based</span>'
st.markdown(f'Insight mode: {mode_badge} — Click <strong>💡 Generate Insight</strong> under any chart.',
            unsafe_allow_html=True)

with st.spinner("Generating charts…"):
    charts = build_all_charts(df_work, profile, corr_df)

st.success(f"✅ {len(charts)} charts generated.")

# Bulk generate button
if st.button("⚡ Generate ALL Insights", use_container_width=False):
    prog = st.progress(0, text="Generating…")
    for idx, chart in enumerate(charts):
        if not chart.get("insight"):
            if use_ai and sel_provider and get_provider_key(sel_provider):
                chart["insight"], _ = ai_insight(chart["meta"], df_summary, sel_provider)
            else:
                chart["insight"] = rule_based_insight(chart["meta"], df_summary)
        prog.progress((idx+1)/len(charts), text=f"Chart {idx+1}/{len(charts)}")
    prog.empty()
    st.success("✅ All insights generated!")
    st.rerun()

# Render charts
for i in range(0, len(charts), 2):
    row = charts[i:i+2]
    cols_ = st.columns(len(row))
    for j, chart in enumerate(row):
        with cols_[j]:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.markdown(f"**{chart['meta']['title']}**")

            if chart.get("fig") is not None:
                st.plotly_chart(chart["fig"], use_container_width=True,
                                config={"displayModeBar":True,
                                        "modeBarButtonsToRemove":["select2d","lasso2d"],
                                        "displaylogo":False})
            elif chart.get("img_b64"):
                st.markdown(
                    f'<img src="data:image/png;base64,{chart["img_b64"]}" '
                    'style="width:100%;border-radius:4px;">', unsafe_allow_html=True)

            if st.button("💡 Generate Insight", key=f"ins_{i}_{j}", use_container_width=True):
                with st.spinner("Generating…"):
                    if use_ai and sel_provider and get_provider_key(sel_provider):
                        txt, used = ai_insight(chart["meta"], df_summary, sel_provider)
                    else:
                        txt  = rule_based_insight(chart["meta"], df_summary)
                        used = "rule-based"
                    chart["insight"] = txt

            if chart.get("insight"):
                badge_cls  = "badge-ai"   if use_ai else "badge-rule"
                badge_text = (f'{PROVIDERS[sel_provider]["icon"]} {PROVIDERS[sel_provider]["name"]}'
                               if use_ai and sel_provider else "⚡ Rule-Based")
                st.markdown(
                    f'<div class="insight-box">'
                    f'<span class="insight-mode-badge {badge_cls}">{badge_text}</span><br>'
                    f'{chart["insight"]}</div>',
                    unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# CLUSTERING + RFM
# ═══════════════════════════════════════════════════════════════
if opt_clustering and len(profile.numeric_cols) >= 2:
    st.markdown('<div class="section-title">7 · Clustering & Customer Segmentation</div>',
                unsafe_allow_html=True)

    cluster_tabs = st.tabs(["🔬 K-Means", "🏅 RFM Segmentation"])

    with cluster_tabs[0]:
        with st.spinner("Running K-Means validation…"):
            X, feat_cols, scaler, valid_idx = prepare_cluster_data(df_work, profile.numeric_cols)
            k_results = find_optimal_k(X)

        st.plotly_chart(plot_elbow_silhouette(k_results), use_container_width=True,
                        config={"displaylogo":False})

        best_k = k_results["recommended"]
        chosen_k = st.slider("Select K", min_value=2, max_value=10, value=best_k)
        st.caption(f"Recommended by Silhouette Score: **K={best_k}**  |  "
                   f"Elbow suggestion: **K={k_results['best_k_elbow']}**")

        if st.button("▶ Run Clustering", use_container_width=False):
            with st.spinner(f"Fitting K-Means (K={chosen_k})…"):
                km     = fit_kmeans(X, chosen_k)
                labels = km.labels_

                coords2, var2 = pca_projection(X, 2)
                coords3, var3 = pca_projection(X, 3)

            st.plotly_chart(plot_clusters_2d(coords2, labels, var2),
                            use_container_width=True, config={"displaylogo":False})
            st.plotly_chart(plot_clusters_3d(coords3, labels, var3),
                            use_container_width=True, config={"displaylogo":False})

            prof_df = cluster_profile(df_work, feat_cols, labels, valid_idx)
            with st.expander("📋 Cluster Profiles"):
                st.dataframe(prof_df, use_container_width=True)

            radar = plot_cluster_radar(prof_df, feat_cols)
            if radar:
                st.plotly_chart(radar, use_container_width=True, config={"displaylogo":False})

    with cluster_tabs[1]:
        rfm_cols = detect_rfm_columns(df_work, profile.numeric_cols)
        dt_col   = profile.datetime_cols[0] if profile.datetime_cols else None

        if rfm_cols or dt_col:
            with st.spinner("Building RFM segments…"):
                rfm = build_rfm(df_work, rfm_cols or {}, dt_col)

            if rfm is not None:
                st.success(f"✅ RFM built for {len(rfm):,} records.")
                st.plotly_chart(plot_rfm_segments(rfm), use_container_width=True,
                                config={"displaylogo":False})
                st.plotly_chart(plot_rfm_3d(rfm), use_container_width=True,
                                config={"displaylogo":False})
                with st.expander("📋 RFM Table (sample)"):
                    st.dataframe(rfm.head(50), use_container_width=True, hide_index=True)
            else:
                st.info("Could not build RFM — need customer ID + datetime + monetary column.")
        else:
            st.info("No RFM-compatible columns detected (need recency/frequency/monetary fields).")

# ═══════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════
if opt_stats:
    st.markdown('<div class="section-title">8 · Statistical Analysis</div>', unsafe_allow_html=True)

    with st.spinner("Running statistical tests…"):
        norm_results  = test_normality(df_work, profile.numeric_cols)
        chi_results   = test_chi_square(df_work, profile.categorical_cols)
        grp_results   = test_group_comparison(df_work, profile.numeric_cols, profile.categorical_cols)
        corr_sig      = test_correlation_significance(df_work, profile.numeric_cols)
        all_results   = norm_results + chi_results + grp_results

    stat_tabs = st.tabs(["🔬 All Tests", "Q-Q Plots", "Distribution Fit", "Correlation Sig."])

    with stat_tabs[0]:
        res_df = results_to_df(all_results)
        if not res_df.empty:
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            sig_count = res_df["Significant"].str.contains("Yes").sum()
            st.info(f"**{sig_count}** of **{len(res_df)}** tests returned significant results (α=0.05).")
        else:
            st.info("Not enough data for statistical tests.")

    with stat_tabs[1]:
        qq_fig = plot_qq(df_work, profile.numeric_cols)
        if qq_fig:
            st.plotly_chart(qq_fig, use_container_width=True, config={"displaylogo":False})

    with stat_tabs[2]:
        if profile.numeric_cols:
            sel_col = st.selectbox("Select column for distribution fitting",
                                    profile.numeric_cols, key="dist_fit_col")
            fit_fig = plot_distribution_fit(df_work, sel_col)
            if fit_fig:
                st.plotly_chart(fit_fig, use_container_width=True, config={"displaylogo":False})

    with stat_tabs[3]:
        if not corr_sig.empty:
            st.dataframe(corr_sig.style.format({"r":"{:.3f}","p-value":"{:.6f}"}),
                          use_container_width=True, hide_index=True)
        else:
            st.info("Need at least 2 numeric columns.")

# ═══════════════════════════════════════════════════════════════
# TIME SERIES
# ═══════════════════════════════════════════════════════════════
if opt_timeseries and profile.has_timeseries and profile.target_col:
    st.markdown('<div class="section-title">9 · Time Series Analysis</div>', unsafe_allow_html=True)

    dt_col  = profile.datetime_cols[0]
    val_col = profile.target_col

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        freq_choice = st.selectbox("Frequency", ["D","W","M","Q"],
                                    index=2, key="ts_freq")
    with col_b:
        agg_choice = st.selectbox("Aggregation", ["sum","mean","count","max"],
                                   index=0, key="ts_agg")
    with col_c:
        forecast_periods = st.slider("Forecast periods", 0, 12, 6, key="ts_fcast")

    with st.spinner("Building time series…"):
        ts_df, used_freq = build_timeseries(df_work, dt_col, val_col,
                                             agg=agg_choice, freq=freq_choice)
        ts_df = add_rolling(ts_df)
        ts_df, trend_info = add_trend(ts_df)
        ts_df = detect_anomalies(ts_df)
        forecast_df = forecast_linear(ts_df, forecast_periods, used_freq) if forecast_periods else None

    ts_tabs = st.tabs(["📈 Full Chart","🔍 Decomposition","⚠️ Anomalies","📊 Stats"])

    with ts_tabs[0]:
        st.plotly_chart(plot_timeseries_full(ts_df, val_col, trend_info, forecast_df),
                        use_container_width=True, config={"displaylogo":False})
        if trend_info:
            t1c,t2c,t3c,t4c = st.columns(4)
            t1c.metric("Direction",  trend_info.get("direction","—"))
            t2c.metric("R² (Trend)", trend_info.get("r_squared","—"))
            t3c.metric("% Change",   f"{trend_info.get('pct_change',0):+.1f}%")
            t4c.metric("Anomalies",  int(ts_df["is_anomaly"].sum()))

    with ts_tabs[1]:
        components = seasonal_decompose_simple(ts_df)
        dec_fig = plot_decomposition(components)
        if dec_fig:
            st.plotly_chart(dec_fig, use_container_width=True, config={"displaylogo":False})

    with ts_tabs[2]:
        anom_df = plot_anomalies_table(ts_df)
        if not anom_df.empty:
            st.warning(f"**{len(anom_df)} anomalies detected** in the time series.")
            st.dataframe(anom_df, use_container_width=True, hide_index=True)
        else:
            st.success("No anomalies detected in the time series.")

    with ts_tabs[3]:
        st.dataframe(ts_df[["date","value","rolling_mean","rolling_std","trend"]].tail(20),
                      use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════
# GLOBAL NARRATIVE
# ═══════════════════════════════════════════════════════════════
charts_with_insights = [c for c in charts if c.get("insight")]
if charts_with_insights:
    st.markdown('<div class="section-title">10 · Executive Narrative</div>', unsafe_allow_html=True)

    narr_col1, narr_col2 = st.columns([3,1])
    with narr_col2:
        if st.button("✨ Generate Executive Summary",
                     help="Synthesise all insights into one narrative",
                     use_container_width=True):
            with st.spinner("Synthesising narrative…"):
                narr = global_narrative(charts, df_summary, sel_provider if use_ai else None)
            st.session_state["global_narr"] = narr
    with narr_col1:
        narr = st.session_state.get("global_narr","")
        if narr:
            st.markdown(
                f'<div class="insight-box" style="font-size:0.92rem;">{narr}</div>',
                unsafe_allow_html=True)
        else:
            st.info("Click **Generate Executive Summary** to synthesise all chart insights.")
else:
    narr = ""

# ═══════════════════════════════════════════════════════════════
# INSIGHT TABLE
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">11 · Insight Summary Table</div>', unsafe_allow_html=True)
if charts_with_insights:
    st.dataframe(build_insight_table(charts_with_insights),
                  use_container_width=True, hide_index=True)
else:
    st.info("Generate insights above — they will appear here automatically.")

# ═══════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════
# CUSTOM CHART BUILDER
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">12 · Custom Chart Builder</div>',
            unsafe_allow_html=True)

from modules.custom_chart import (CHART_CATALOGUE, get_columns_by_type,
                                   valid_cols_for_role, build_custom_chart,
                                   AGG_OPTIONS, MARGINAL_OPTS, TRENDLINE_OPTS)

st.markdown(
    "Build any chart with your own axis choices. "
    "Only **valid columns** are shown for each axis based on the chart type.",
    unsafe_allow_html=True
)

col_types = get_columns_by_type(df_work, profile)

# ── Chart type picker ─────────────────────────────────────────────────────────
chart_names = list(CHART_CATALOGUE.keys())
chart_icons = [f"{CHART_CATALOGUE[c]['icon']} {c}" for c in chart_names]

selected_label = st.selectbox(
    "Chart Type",
    chart_icons,
    key="custom_chart_type",
    help="Choose the chart type — axis options update automatically"
)
selected_type = chart_names[chart_icons.index(selected_label)]
spec = CHART_CATALOGUE[selected_type]

st.markdown(
    f'<div style="font-size:0.83rem;color:#B8963E;margin:-0.4rem 0 0.8rem 0;">'
    f'ℹ️ {spec["description"]}</div>',
    unsafe_allow_html=True
)

# ── Axis selectors ────────────────────────────────────────────────────────────
cb1, cb2, cb3 = st.columns(3)

# X axis
with cb1:
    x_spec  = spec.get("x")
    x_col   = None
    if x_spec:
        x_valid = valid_cols_for_role(col_types, x_spec["types"])
        x_label = x_spec["label"]
        is_opt  = x_spec.get("optional", False)
        if not x_valid:
            st.warning(f"No {'/'.join(x_spec['types'])} columns available for X axis.")
        else:
            options = (["— None —"] + x_valid) if is_opt else x_valid
            x_col = st.selectbox(x_label, options, key="custom_x",
                                  help=f"Valid types: {', '.join(x_spec['types'])}")
            if x_col == "— None —":
                x_col = None
            # Show column info badge
            if x_col and x_col in df_work.columns:
                nuniq = df_work[x_col].nunique()
                dtype = str(df_work[x_col].dtype)
                st.markdown(
                    f'<div style="font-size:0.72rem;color:#888;">'
                    f'dtype: <code>{dtype}</code> · {nuniq:,} unique values</div>',
                    unsafe_allow_html=True)

# Y axis
with cb2:
    y_spec = spec.get("y")
    y_col  = None
    if y_spec:
        y_valid = valid_cols_for_role(col_types, y_spec["types"])
        y_label = y_spec["label"]
        is_opt  = y_spec.get("optional", False)
        if not y_valid:
            st.warning(f"No {'/'.join(y_spec['types'])} columns available for Y axis.")
        else:
            options = (["— None —"] + y_valid) if is_opt else y_valid
            y_col = st.selectbox(y_label, options, key="custom_y",
                                  help=f"Valid types: {', '.join(y_spec['types'])}")
            if y_col == "— None —":
                y_col = None
            if y_col and y_col in df_work.columns:
                nuniq = df_work[y_col].nunique()
                dtype = str(df_work[y_col].dtype)
                st.markdown(
                    f'<div style="font-size:0.72rem;color:#888;">'
                    f'dtype: <code>{dtype}</code> · {nuniq:,} unique values</div>',
                    unsafe_allow_html=True)

# Color axis
with cb3:
    color_spec = spec.get("color")
    color_col  = None
    if color_spec:
        color_valid = valid_cols_for_role(col_types, color_spec["types"])
        color_label = color_spec["label"]
        if color_valid:
            color_col = st.selectbox(color_label,
                                      ["— None —"] + color_valid,
                                      key="custom_color",
                                      help=f"Valid types: {', '.join(color_spec['types'])}")
            if color_col == "— None —":
                color_col = None
            if color_col and color_col in df_work.columns:
                nuniq = df_work[color_col].nunique()
                dtype = str(df_work[color_col].dtype)
                st.markdown(
                    f'<div style="font-size:0.72rem;color:#888;">'
                    f'dtype: <code>{dtype}</code> · {nuniq:,} unique values</div>',
                    unsafe_allow_html=True)

# ── Extra options ─────────────────────────────────────────────────────────────
extra_opts = {}
extras = spec.get("extra", [])

if extras:
    with st.expander("⚙️ Chart Options", expanded=False):
        eo1, eo2, eo3 = st.columns(3)
        with eo1:
            if "aggregation" in extras or selected_type in [
                "Bar Chart","Horizontal Bar","Line Chart","Area Chart"]:
                extra_opts["aggregation"] = st.selectbox(
                    "Aggregation", AGG_OPTIONS, key="custom_agg")
            if "top_n" in extras or selected_type in [
                "Bar Chart","Pie Chart","Treemap","Funnel Chart","Horizontal Bar"]:
                extra_opts["top_n"] = st.slider(
                    "Top N items", 5, 50, 15, key="custom_topn")
        with eo2:
            if "trendline" in extras:
                extra_opts["trendline"] = st.selectbox(
                    "Trendline", TRENDLINE_OPTS, key="custom_tl")
            if "bins" in extras:
                extra_opts["bins"] = st.slider(
                    "Number of bins", 10, 200, 40, key="custom_bins")
        with eo3:
            if "marginal" in extras:
                extra_opts["marginal"] = st.selectbox(
                    "Marginal plot", MARGINAL_OPTS, key="custom_mg")
            if "size_col" in extras:
                size_valid = col_types.get("numeric", [])
                extra_opts["size_col"] = st.selectbox(
                    "Bubble size column",
                    ["— None —"] + size_valid, key="custom_size")

# Always add aggregation for charts that group data
if "aggregation" not in extra_opts and selected_type in [
    "Bar Chart","Horizontal Bar","Line Chart","Area Chart"]:
    extra_opts["aggregation"] = "sum"
if "top_n" not in extra_opts:
    extra_opts["top_n"] = 15

# ── Sample size ───────────────────────────────────────────────────────────────
extra_opts["sample_size"] = st.slider(
    "Max data points to plot", 500, 50000, 5000, step=500,
    key="custom_sample",
    help="Reduce for faster rendering with large datasets"
)

# ── Available columns reference ───────────────────────────────────────────────
with st.expander("📋 Available Columns Reference", expanded=False):
    ref_cols = st.columns(4)
    type_labels = {
        "numeric":     "🔢 Numeric",
        "categorical": "🏷 Categorical",
        "datetime":    "📅 Datetime",
        "boolean":     "☑️ Boolean",
    }
    for i, (t, label) in enumerate(type_labels.items()):
        with ref_cols[i]:
            cols_list = col_types.get(t, [])
            st.markdown(f"**{label}** ({len(cols_list)})")
            if cols_list:
                for c in cols_list:
                    nuniq = df_work[c].nunique() if c in df_work.columns else "?"
                    st.markdown(
                        f'<div style="font-size:0.75rem;padding:2px 6px;'
                        f'background:#F5F0E8;border-radius:3px;margin:2px 0;">'
                        f'{c} <span style="color:#B8963E;">({nuniq})</span></div>',
                        unsafe_allow_html=True)
            else:
                st.caption("None detected")

# ── Build button ──────────────────────────────────────────────────────────────
st.markdown("")
build_col, _ = st.columns([1, 3])
with build_col:
    build_clicked = st.button("🎨 Build Chart", use_container_width=True,
                               key="custom_build_btn",
                               type="primary")

if build_clicked:
    # Validate minimum required selections
    x_required = spec.get("x") and not spec["x"].get("optional", False)
    y_required = spec.get("y") and not spec["y"].get("optional", False)

    if x_required and not x_col:
        st.error(f"⚠️ Please select a column for: {spec['x']['label']}")
    elif y_required and not y_col:
        st.error(f"⚠️ Please select a column for: {spec['y']['label']}")
    else:
        with st.spinner("Building your chart…"):
            fig, err = build_custom_chart(
                df_work, selected_type,
                x_col, y_col, color_col, extra_opts
            )
        if err:
            st.error(f"❌ {err}")
        elif fig:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": True,
                                    "modeBarButtonsToRemove": ["select2d","lasso2d"],
                                    "toImageButtonOptions": {
                                        "format": "png", "scale": 2,
                                        "filename": f"custom_{selected_type.lower().replace(' ','_')}"
                                    },
                                    "displaylogo": False})
            st.markdown('</div>', unsafe_allow_html=True)

            # Insight for custom chart
            st.markdown("**💡 Get Insight for this chart:**")
            if st.button("Generate Insight", key="custom_insight_btn"):
                custom_meta = {
                    "type":        selected_type,
                    "title":       f"Custom {selected_type}",
                    "x_col":       x_col or "",
                    "y_col":       y_col or "",
                    "description": f"User-built {selected_type} with x={x_col}, y={y_col}, color={color_col}",
                }
                with st.spinner("Generating insight…"):
                    if use_ai and sel_provider and get_provider_key(sel_provider):
                        txt, _ = ai_insight(custom_meta, df_summary, sel_provider)
                    else:
                        txt = rule_based_insight(custom_meta, df_summary)
                st.markdown(
                    f'<div class="insight-box">{txt}</div>',
                    unsafe_allow_html=True)

# EXPORT
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">13 · Export Report</div>', unsafe_allow_html=True)

exp1, exp2, exp3 = st.columns(3)

with exp1:
    st.markdown("**📄 Word Report (.docx)**")
    if st.button("Generate Word Report", use_container_width=True):
        with st.spinner("Building Word report…"):
            word_bytes = export_word(
                dataset_name = uploaded.name,
                df           = df_work,
                profile      = profile,
                eda_narrative= eda_narr,
                health       = health,
                charts       = charts,
                stats_results= all_results if opt_stats else [],
                global_narr  = st.session_state.get("global_narr",""),
            )
        st.download_button(
            label="⬇ Download .docx",
            data=word_bytes,
            file_name=f"DataLens_Report_{uploaded.name.split('.')[0]}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )

with exp2:
    st.markdown("**📑 PDF Report (.pdf)**")
    if st.button("Generate PDF Report", use_container_width=True):
        with st.spinner("Building PDF report…"):
            pdf_bytes = export_pdf(
                dataset_name = uploaded.name,
                df           = df_work,
                profile      = profile,
                eda_narrative= eda_narr,
                health       = health,
                charts       = charts,
                stats_results= all_results if opt_stats else [],
                global_narr  = st.session_state.get("global_narr",""),
            )
        if pdf_bytes:
            st.download_button(
                label="⬇ Download .pdf",
                data=pdf_bytes,
                file_name=f"DataLens_Report_{uploaded.name.split('.')[0]}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.error("PDF generation requires reportlab: pip install reportlab")

with exp3:
    st.markdown("**🗂 Cleaned Dataset (.csv)**")
    csv_bytes = export_csv(df_work)
    st.download_button(
        label="⬇ Download Cleaned CSV",
        data=csv_bytes,
        file_name=f"cleaned_{uploaded.name}",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown(
    '<div class="app-footer">DataLens Analytics · AIN-375L · Iqra University 2026 · '
    'Session-only processing · No data stored</div>',
    unsafe_allow_html=True)
