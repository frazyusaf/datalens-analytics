"""
ai_providers.py — Unified Multi-Provider AI Insight Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Supported providers:
  - Anthropic Claude (claude-sonnet-4-6)
  - OpenAI GPT-4o / GPT-4o-mini
  - Google Gemini 1.5 Flash / Pro

Security:
  - All keys stored session-only
  - Only column names + stats sent (never raw data)
  - Per-provider rate limiting
  - Graceful fallback to rule-based on any failure
"""

import json
import time
import re
import streamlit as st
from modules.security import check_rate_limit
from modules.insights import rule_based_insight

# ── Provider registry ─────────────────────────────────────────────────────────
PROVIDERS = {
    "claude":  {
        "name":        "Anthropic Claude",
        "icon":        "🟠",
        "model":       "claude-sonnet-4-6",
        "key_prefix":  "sk-ant-",
        "key_hint":    "sk-ant-api03-...",
        "session_key": "_key_claude",
    },
    "openai": {
        "name":        "OpenAI GPT-4o",
        "icon":        "🟢",
        "model":       "gpt-4o-mini",
        "key_prefix":  "sk-",
        "key_hint":    "sk-proj-...",
        "session_key": "_key_openai",
    },
    "gemini": {
        "name":        "Google Gemini",
        "icon":        "🔵",
        "model":       "gemini-1.5-flash",
        "key_prefix":  "AI",
        "key_hint":    "AIza...",
        "session_key": "_key_gemini",
    },
}

_SYSTEM_PROMPT = """You are a senior data analyst writing concise, professional chart insights.
Analyse the chart described and write 2-3 sentences describing the key pattern, followed by one Decision.

Format exactly:
**[Chart title]** — [2-3 sentence analysis of key patterns and what they mean]

💡 **Decision:** [One specific, actionable business recommendation]

Rules:
- Be specific using the data statistics provided
- Never mention code, Python, or tools
- Focus on business implications
- Keep total response under 120 words
- No extra bullet points"""


# ── Key management ────────────────────────────────────────────────────────────
def store_provider_key(provider: str, key: str):
    sk = PROVIDERS[provider]["session_key"]
    st.session_state[sk] = key.strip()

def get_provider_key(provider: str) -> str | None:
    sk = PROVIDERS[provider]["session_key"]
    return st.session_state.get(sk)

def clear_provider_key(provider: str):
    sk = PROVIDERS[provider]["session_key"]
    if sk in st.session_state:
        del st.session_state[sk]

def mask_key(key: str) -> str:
    if not key or len(key) < 10:
        return "••••••••"
    return key[:8] + "••••••••" + key[-3:]

def validate_key_format(provider: str, key: str) -> tuple[bool, str]:
    key = key.strip()
    if not key:
        return False, "Key is empty."
    prefix = PROVIDERS[provider]["key_prefix"]
    if not key.startswith(prefix):
        return False, f"{PROVIDERS[provider]['name']} keys start with '{prefix}'"
    if len(key) < 20:
        return False, "Key appears too short."
    return True, "Format looks valid."

def any_key_configured() -> bool:
    return any(get_provider_key(p) for p in PROVIDERS)

def active_provider() -> str | None:
    """Return the first provider that has a key configured."""
    for p in PROVIDERS:
        if get_provider_key(p):
            return p
    return None


# ── Claude ────────────────────────────────────────────────────────────────────
def _claude_insight(chart_meta: dict, df_summary: dict, key: str) -> str:
    import anthropic
    prompt = _build_prompt(chart_meta, df_summary)
    client = anthropic.Anthropic(api_key=key)
    msg = client.messages.create(
        model=PROVIDERS["claude"]["model"],
        max_tokens=250,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text


# ── OpenAI ────────────────────────────────────────────────────────────────────
def _openai_insight(chart_meta: dict, df_summary: dict, key: str) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        return "⚠️ openai package not installed. Run: pip install openai"
    prompt = _build_prompt(chart_meta, df_summary)
    client = OpenAI(api_key=key)
    resp = client.chat.completions.create(
        model=PROVIDERS["openai"]["model"],
        max_tokens=250,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": prompt}
        ]
    )
    return resp.choices[0].message.content


# ── Gemini ────────────────────────────────────────────────────────────────────
def _gemini_insight(chart_meta: dict, df_summary: dict, key: str) -> str:
    try:
        import google.generativeai as genai
    except ImportError:
        return "⚠️ google-generativeai package not installed. Run: pip install google-generativeai"
    genai.configure(api_key=key)
    prompt = _SYSTEM_PROMPT + "\n\n" + _build_prompt(chart_meta, df_summary)
    model  = genai.GenerativeModel(PROVIDERS["gemini"]["model"])
    resp   = model.generate_content(prompt)
    return resp.text


# ── Prompt builder ────────────────────────────────────────────────────────────
def _build_prompt(chart_meta: dict, df_summary: dict) -> str:
    return f"""Chart type: {chart_meta['type']}
Chart title: {chart_meta['title']}
X-axis: {chart_meta['x_col']}
Y-axis: {chart_meta['y_col']}
Description: {chart_meta['description']}

Dataset summary (column stats only — no raw data):
{json.dumps(df_summary, indent=2)[:1500]}

Provide your analysis and decision."""


# ── Unified dispatcher ────────────────────────────────────────────────────────
def ai_insight(chart_meta: dict, df_summary: dict,
                provider: str | None = None) -> tuple[str, str]:
    """
    Generate insight using the specified (or auto-detected) provider.
    Returns (insight_text, provider_name_used).
    Falls back to rule-based on any error.
    """
    # Rate limit check
    allowed, msg = check_rate_limit()
    if not allowed:
        fallback = rule_based_insight(chart_meta, df_summary)
        return f"⏳ {msg}\n\n{fallback}", "rule-based"

    # Determine provider
    if provider is None:
        provider = active_provider()
    if provider is None:
        return rule_based_insight(chart_meta, df_summary), "rule-based"

    key = get_provider_key(provider)
    if not key:
        return rule_based_insight(chart_meta, df_summary), "rule-based"

    dispatchers = {
        "claude": _claude_insight,
        "openai": _openai_insight,
        "gemini": _gemini_insight,
    }
    fn = dispatchers.get(provider)
    if not fn:
        return rule_based_insight(chart_meta, df_summary), "rule-based"

    try:
        text = fn(chart_meta, df_summary, key)
        return text, PROVIDERS[provider]["name"]
    except Exception as e:
        err_msg = str(e)
        # Friendly error parsing
        if "auth" in err_msg.lower() or "401" in err_msg or "invalid" in err_msg.lower():
            err_disp = f"❌ Invalid API key for {PROVIDERS[provider]['name']}."
        elif "rate" in err_msg.lower() or "429" in err_msg:
            err_disp = f"⏳ Rate limit reached on {PROVIDERS[provider]['name']}."
        elif "quota" in err_msg.lower():
            err_disp = f"💳 Quota exceeded on {PROVIDERS[provider]['name']}."
        else:
            err_disp = f"⚠️ {PROVIDERS[provider]['name']} error: {err_msg[:80]}"
        fallback = rule_based_insight(chart_meta, df_summary)
        return f"{err_disp} Showing rule-based insight.\n\n{fallback}", "rule-based (fallback)"


# ── Global narrative ──────────────────────────────────────────────────────────
def global_narrative(charts: list[dict], df_summary: dict,
                      provider: str | None = None) -> str:
    """
    Send ALL chart titles + insights to the AI for a synthesised executive narrative.
    Only titles and existing insights are sent — no raw data.
    """
    if provider is None:
        provider = active_provider()
    if provider is None:
        return _rule_based_narrative(charts)

    key = get_provider_key(provider)
    if not key:
        return _rule_based_narrative(charts)

    chart_list = "\n".join(
        f"{i+1}. [{c['meta']['type']}] {c['meta']['title']}"
        + (f" — {c['insight'][:80]}…" if c.get("insight") else "")
        for i, c in enumerate(charts)
    )

    prompt = f"""I have run a full data analytics pipeline on a dataset with the following properties:

Dataset: {df_summary.get('shape', {})}
Columns: {list(df_summary.get('columns', {}).keys())[:15]}

Charts generated:
{chart_list}

Write a concise 3-paragraph executive summary:
1. Dataset overview and key characteristics
2. Top 3 most important findings across all charts
3. Top 3 strategic recommendations for decision-makers

Keep it under 200 words. Professional, direct, no bullet points."""

    try:
        dispatchers = {
            "claude": lambda: _claude_raw(prompt, key),
            "openai": lambda: _openai_raw(prompt, key),
            "gemini": lambda: _gemini_raw(prompt, key),
        }
        return dispatchers[provider]()
    except Exception:
        return _rule_based_narrative(charts)


def _claude_raw(prompt: str, key: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    msg = client.messages.create(
        model=PROVIDERS["claude"]["model"], max_tokens=400,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text


def _openai_raw(prompt: str, key: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=key)
    resp = client.chat.completions.create(
        model=PROVIDERS["openai"]["model"], max_tokens=400,
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content


def _gemini_raw(prompt: str, key: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=key)
    model = genai.GenerativeModel(PROVIDERS["gemini"]["model"])
    return model.generate_content(prompt).text


def _rule_based_narrative(charts: list[dict]) -> str:
    n    = len(charts)
    with_insights = [c for c in charts if c.get("insight")]
    decisions = []
    for c in with_insights[:3]:
        for line in c["insight"].split("\n"):
            if "decision:" in line.lower():
                d = re.sub(r"\*+|💡", "", line).replace("Decision:", "").strip()
                if d:
                    decisions.append(d)
                break
    narrative  = f"**Analytics Summary** — A total of {n} visualizations were generated "
    narrative += "covering distributions, correlations, categorical breakdowns, and temporal patterns. "
    narrative += "The dataset was automatically cleaned, profiled, and enriched with engineered features.\n\n"
    if decisions:
        narrative += "**Key Recommendations:** " + " | ".join(decisions[:3])
    return narrative
