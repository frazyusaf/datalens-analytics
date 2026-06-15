"""
insights.py — Dual Insight Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Mode A: Rule-based templates (instant, free)
Mode B: Claude API (deep, contextual)
"""

import json
import re
import time
import anthropic
import pandas as pd
from modules.security import get_api_key, check_rate_limit, sanitize_for_api


# ── Rule-based engine ─────────────────────────────────────────────────────────
_RULE_TEMPLATES = {
    "Histogram + Box": lambda m, _: (
        f"**Distribution of `{m['x_col']}`** — "
        "The histogram reveals the frequency spread and central tendency. "
        "The overlaid box plot highlights quartiles (Q1, median, Q3) and any outlier points beyond the whiskers. "
        "If the distribution is right-skewed, the mean exceeds the median; log-transformation may be beneficial for modelling.\n\n"
        f"💡 **Decision:** Use the median as a robust central tendency estimate. "
        "Investigate extreme outliers — they may represent data entry errors or genuinely exceptional records."
    ),
    "Bar Chart": lambda m, _: (
        f"**Top categories in `{m['x_col']}`** — "
        "This bar chart ranks categories by their frequency or aggregated value. "
        "The leading category dominates, which may indicate market concentration or sampling bias. "
        "Trailing categories contribute marginally and could be grouped into an 'Other' bucket for cleaner reporting.\n\n"
        f"💡 **Decision:** Focus resources on the top-performing categories. "
        "Investigate whether the long tail represents genuine low-demand items or under-counted records."
    ),
    "Heatmap": lambda m, _: (
        "**Correlation Matrix** — "
        "Cells near +1 indicate strong positive relationships; near -1 indicate strong negative ones. "
        "High correlations (|r| > 0.8) may suggest redundant features — consider dropping one. "
        "Moderate correlations (0.4–0.7) can be useful predictive signals.\n\n"
        "💡 **Decision:** Use high-correlation pairs for feature selection and multicollinearity checks. "
        "Investigate unexpected correlations — they often reveal hidden business relationships."
    ),
    "Scatter + Trendline": lambda m, _: (
        f"**`{m['x_col']}` vs `{m['y_col']}`** — "
        "The OLS trendline shows the linear direction of the relationship. "
        "A positive slope means both variables increase together; negative slope means they move inversely. "
        "Points scattered widely around the line suggest a weak relationship with other influencing factors.\n\n"
        f"💡 **Decision:** If the relationship is strong (r² > 0.5), `{m['x_col']}` can be used to predict `{m['y_col']}`. "
        "Investigate clusters or outliers that deviate from the trendline."
    ),
    "Box Plot": lambda m, _: (
        f"**Box plot of `{m['y_col']}`** — "
        "The box spans Q1 to Q3 (interquartile range); the line inside is the median. "
        "Whiskers extend to 1.5× IQR; points beyond are statistical outliers. "
        "A high number of outliers may signal data quality issues or genuine extreme values.\n\n"
        "💡 **Decision:** Determine whether outliers should be capped, removed, or kept based on domain knowledge. "
        "Compare distributions across categories to identify performance gaps."
    ),
    "Donut Chart": lambda m, _: (
        f"**Composition of `{m['x_col']}`** — "
        "The donut chart reveals the proportional share of each category. "
        "If one slice dominates (>50%), the dataset may be imbalanced, which affects modelling and reporting. "
        "'Other' represents categories outside the top N.\n\n"
        "💡 **Decision:** For modelling tasks, apply oversampling (SMOTE) or class-weighting if imbalance is severe. "
        "For reporting, ensure minority categories are not overlooked in strategy."
    ),
    "Line + Bar": lambda m, _: (
        f"**Time series of `{m['y_col']}`** — "
        "Bars show the raw periodic value; the rolling average smooths short-term noise to reveal the true trend. "
        "Rising trend indicates growth; declining trend warrants investigation. "
        "Spikes may correspond to seasonal events, promotions, or anomalies.\n\n"
        "💡 **Decision:** Use the rolling average for executive KPI reporting to avoid misleading short-term variance. "
        "Investigate spike periods to replicate successful conditions or address recurring issues."
    ),
    "Activity Heatmap": lambda m, _: (
        "**Activity Heatmap (Day × Hour)** — "
        "Darker cells represent higher activity volumes. "
        "Peak hours and days are immediately visible from the color gradient. "
        "Low-activity periods indicate potential for promotional campaigns or reduced staffing.\n\n"
        "💡 **Decision:** Schedule automated campaigns, ad spend, and staffing to align with peak activity windows. "
        "Use low-activity slots for system maintenance or targeted re-engagement campaigns."
    ),
    "Violin Plot": lambda m, _: (
        f"**Violin plot of `{m['y_col']}`** — "
        "The violin shape shows the full probability density of the distribution — wider sections indicate more data. "
        "Unlike a box plot, it reveals multimodality (multiple peaks) which suggests distinct sub-populations.\n\n"
        "💡 **Decision:** If multiple modes are visible, consider segmenting the analysis by an additional categorical variable. "
        "Asymmetric violins suggest that different groups have fundamentally different behaviours."
    ),
    "Treemap": lambda m, _: (
        f"**Treemap of `{m['x_col']}`** — "
        "Area is proportional to value — visually the most impactful way to compare category sizes at a glance. "
        "Large tiles dominate the dataset; small tiles are niche segments.\n\n"
        "💡 **Decision:** Prioritise large-tile categories for investment and optimisation. "
        "Consider bundling small-tile categories into a managed long-tail strategy."
    ),
    "Scatter Matrix": lambda m, _: (
        "**Pair Plot — Numeric Features** — "
        "Each off-diagonal cell shows the scatter between two features; diagonal shows each feature's distribution. "
        "Linear patterns indicate correlation; curved patterns suggest non-linear relationships; clusters suggest groupings.\n\n"
        "💡 **Decision:** Use strongly correlated pairs for feature engineering (ratios, interactions). "
        "Visible clusters may indicate natural customer or product segments worth exploring with clustering algorithms."
    ),
    "Stacked Bar": lambda m, _: (
        f"**`{m['y_col']}` composition by `{m['x_col']}`** — "
        "Each bar sums to 100%, showing how the mix of a second category changes across groups. "
        "Stable proportions across bars suggest consistent behaviour; varying proportions indicate segment-specific patterns.\n\n"
        "💡 **Decision:** Identify segments where one sub-category dominates unexpectedly. "
        "These asymmetries often represent the highest-leverage opportunities for targeted interventions."
    ),
    "Histogram Grid": lambda m, _: (
        "**Distribution overview of all numeric features** — "
        "Each histogram shows the value spread for one feature. "
        "Symmetric bell curves suggest normal distributions; skewed shapes suggest log-normal or exponential patterns. "
        "Narrow spikes may indicate categorical data incorrectly stored as numeric.\n\n"
        "💡 **Decision:** Apply appropriate transformations per feature before modelling. "
        "Features with near-zero variance or a single dominant value can be dropped as uninformative."
    ),
    "Funnel Chart": lambda m, _: (
        f"**Funnel — `{m['x_col']}`** — "
        "Each stage shows the count and percentage remaining from the initial stage. "
        "Large drop-offs between consecutive stages identify the biggest bottlenecks in the pipeline.\n\n"
        "💡 **Decision:** Prioritise improving the stage with the largest absolute drop-off. "
        "Even small percentage improvements at early stages have compounding positive effects downstream."
    ),
    "Word Cloud": lambda m, _: (
        f"**Word Cloud — `{m['x_col']}`** — "
        "Word size represents frequency. "
        "Dominant words reveal recurring themes in the text data. "
        "Stopwords (common words like 'the', 'and') are filtered to surface meaningful terms.\n\n"
        "💡 **Decision:** Use frequent negative-sentiment words to identify product or service pain points. "
        "Frequent positive words can be amplified in marketing messaging."
    ),
    "Scatter Map": lambda m, _: (
        "**Geographic Distribution Map** — "
        "Points represent individual records plotted by latitude/longitude. "
        "Dense clusters indicate geographic hotspots of activity. "
        "Sparse regions represent underserved areas or low-penetration markets.\n\n"
        "💡 **Decision:** Prioritise resources (logistics, marketing, support) in high-density zones. "
        "Evaluate whether sparse regions represent low demand or low supply — the strategy differs significantly."
    ),
}

def rule_based_insight(chart_meta: dict, df_summary: dict = None) -> str:
    """Generate a rule-based insight string for a given chart."""
    chart_type = chart_meta.get("type", "")
    # Try exact match, then partial
    for key, fn in _RULE_TEMPLATES.items():
        if key.lower() in chart_type.lower() or chart_type.lower() in key.lower():
            return fn(chart_meta, df_summary)
    return (
        f"**{chart_meta.get('title', 'Chart')}** — "
        "This visualization reveals patterns in the data that can inform decision-making. "
        "Examine outliers, dominant values, and trends to extract actionable insights.\n\n"
        "💡 **Decision:** Compare this chart against business benchmarks and investigate any unexpected patterns."
    )


# ── Claude API engine ─────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are a senior data analyst producing concise, professional chart insights.
For each chart provided, write a 3–5 sentence analysis followed by one clear Decision recommendation.

Format:
**[Chart title]** — [2-3 sentences describing what the chart shows and the key pattern]

💡 **Decision:** [One concrete, specific, actionable recommendation]

Rules:
- Be specific to the data summary provided — do not be generic
- Never mention code, Python, or technical implementation
- Focus on business implications
- Keep total response under 120 words
- Do not use bullet points beyond the Decision line
"""

def claude_insight(chart_meta: dict, df_summary: dict) -> str:
    """
    Generate an AI insight using the Claude API.
    Returns insight string or falls back to rule-based on failure.
    """
    api_key = get_api_key()
    if not api_key:
        return rule_based_insight(chart_meta, df_summary)

    allowed, msg = check_rate_limit()
    if not allowed:
        return f"⏳ {msg}\n\n" + rule_based_insight(chart_meta, df_summary)

    prompt = f"""Chart type: {chart_meta['type']}
Chart title: {chart_meta['title']}
X-axis: {chart_meta['x_col']}
Y-axis: {chart_meta['y_col']}
Description: {chart_meta['description']}

Dataset summary:
{json.dumps(df_summary, indent=2)[:1500]}

Please provide your analysis and decision recommendation."""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=300,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text
    except anthropic.AuthenticationError:
        return "❌ Invalid API key. Please check your key in the sidebar.\n\n" + rule_based_insight(chart_meta, df_summary)
    except anthropic.RateLimitError:
        return "⚠️ Claude API rate limit reached. Showing rule-based insight.\n\n" + rule_based_insight(chart_meta, df_summary)
    except Exception as e:
        return f"⚠️ API error: {str(e)[:80]}. Showing rule-based insight.\n\n" + rule_based_insight(chart_meta, df_summary)


# ── Insight table builder ─────────────────────────────────────────────────────
def build_insight_table(charts: list[dict]) -> pd.DataFrame:
    """Build a summary table of all chart insights."""
    rows = []
    for i, chart in enumerate(charts, 1):
        insight = chart.get("insight", "")
        # Extract decision line
        decision = ""
        for line in insight.split("\n"):
            if "decision:" in line.lower():
                decision = re.sub(r"\*+|💡", "", line).replace("Decision:", "").strip()
                break
        rows.append({
            "#":         i,
            "Chart":     chart["meta"].get("title", ""),
            "Type":      chart["meta"].get("type", ""),
            "Decision":  decision or "See full insight above.",
        })
    return pd.DataFrame(rows)
