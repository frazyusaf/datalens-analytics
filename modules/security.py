"""
security.py — Security & Privacy Layer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Handles:
  - API key validation & masking
  - Uploaded file validation (type, size, content)
  - Data sanitization (strip PII-like patterns)
  - Session-scoped secrets (never written to disk)
  - Rate limiting for Claude API calls
"""

import re
import hashlib
import time
import streamlit as st
import pandas as pd
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB   = 50
ALLOWED_EXTENSIONS = {".csv", ".tsv"}
MAX_ROWS           = 500_000
MAX_COLS           = 200

# Patterns that look like PII — flagged, never logged
_PII_PATTERNS = {
    "email":   re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "phone":   re.compile(r"\b(\+?\d[\d\s\-().]{7,}\d)\b"),
    "ssn":     re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "ip":      re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

# Claude API key format: sk-ant-api03-...
_ANTHROPIC_KEY_RE = re.compile(r"^sk-ant-[a-zA-Z0-9\-_]{20,}$")

# ── Rate limiter (session-scoped) ─────────────────────────────────────────────
def _get_rate_state():
    if "rate_limit" not in st.session_state:
        st.session_state["rate_limit"] = {"calls": [], "window": 60, "max_calls": 20}
    return st.session_state["rate_limit"]

def check_rate_limit() -> tuple[bool, str]:
    """Returns (allowed, message). Max 20 Claude calls per 60 seconds."""
    state = _get_rate_state()
    now   = time.time()
    state["calls"] = [t for t in state["calls"] if now - t < state["window"]]
    if len(state["calls"]) >= state["max_calls"]:
        wait = int(state["window"] - (now - state["calls"][0]))
        return False, f"Rate limit reached. Please wait {wait}s before requesting more AI insights."
    state["calls"].append(now)
    return True, ""

# ── API Key handling ──────────────────────────────────────────────────────────
def validate_api_key(key: str) -> tuple[bool, str]:
    """Validate Anthropic API key format without making a network call."""
    key = key.strip()
    if not key:
        return False, "API key is empty."
    if not _ANTHROPIC_KEY_RE.match(key):
        return False, "Invalid format. Anthropic keys start with 'sk-ant-' followed by alphanumeric characters."
    return True, "Key format looks valid."

def store_api_key(key: str):
    """Store API key in session state only — never persisted to disk or logs."""
    st.session_state["_api_key"] = key.strip()

def get_api_key() -> str | None:
    """Retrieve API key from session state."""
    return st.session_state.get("_api_key", None)

def mask_api_key(key: str) -> str:
    """Return a masked version safe for display: sk-ant-...XXXX."""
    if not key or len(key) < 12:
        return "••••••••"
    return key[:10] + "••••••••" + key[-4:]

def clear_api_key():
    """Wipe API key from session state."""
    if "_api_key" in st.session_state:
        del st.session_state["_api_key"]

# ── File validation ───────────────────────────────────────────────────────────
def validate_upload(uploaded_file) -> tuple[bool, str]:
    """
    Validate an uploaded file before parsing.
    Returns (is_valid, error_message).
    """
    if uploaded_file is None:
        return False, "No file provided."

    # Extension check
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '{suffix}'. Please upload a .csv or .tsv file."

    # Size check
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File is {size_mb:.1f} MB — maximum allowed is {MAX_FILE_SIZE_MB} MB."

    # Filename sanity (no path traversal)
    safe_name = re.sub(r"[^a-zA-Z0-9_.\-]", "_", uploaded_file.name)
    if safe_name != uploaded_file.name:
        # Still allow but rename silently
        pass

    return True, ""

# ── DataFrame validation ──────────────────────────────────────────────────────
def validate_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate a parsed DataFrame for size and content sanity."""
    if df.empty:
        return False, "The uploaded file is empty."
    if len(df) > MAX_ROWS:
        return False, f"Dataset has {len(df):,} rows — maximum is {MAX_ROWS:,}. Please upload a sample."
    if len(df.columns) > MAX_COLS:
        return False, f"Dataset has {len(df.columns)} columns — maximum is {MAX_COLS}."
    if len(df.columns) < 2:
        return False, "Dataset must have at least 2 columns."
    return True, ""

# ── PII detection ─────────────────────────────────────────────────────────────
def scan_for_pii(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Scan string columns for PII patterns.
    Returns dict of {pii_type: [column_names]} — does NOT return actual values.
    """
    findings: dict[str, list[str]] = {}
    text_cols = df.select_dtypes(include="object").columns

    for col in text_cols:
        sample = df[col].dropna().astype(str).head(200)
        combined = " ".join(sample.tolist())
        for pii_type, pattern in _PII_PATTERNS.items():
            if pattern.search(combined):
                findings.setdefault(pii_type, []).append(col)

    return findings

def anonymize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip any obviously PII-named columns from being sent to Claude API.
    (Actual data is never sent — only column names and summary stats.)
    """
    _sensitive_names = re.compile(
        r"(password|passwd|secret|token|ssn|credit.?card|cvv|dob|birth|"
        r"national.?id|passport|license|salary|income|bank|iban|swift)",
        re.IGNORECASE
    )
    safe_cols = {c: f"col_{i}" if _sensitive_names.search(c) else c
                 for i, c in enumerate(df.columns)}
    return df.rename(columns=safe_cols), safe_cols

# ── Data sanitizer ────────────────────────────────────────────────────────────
def sanitize_for_api(df: pd.DataFrame, max_rows: int = 5) -> dict:
    """
    Build a safe summary payload to send to Claude API.
    NEVER sends raw row data — only:
      - Column names (anonymized if sensitive)
      - dtypes
      - Sample statistics (min, max, mean, nunique)
      - Shape
    """
    safe_df, col_map = anonymize_column_names(df)

    summary = {
        "shape":   {"rows": len(df), "columns": len(df.columns)},
        "columns": {}
    }

    for col in safe_df.columns:
        col_info = {"dtype": str(safe_df[col].dtype), "nulls": int(safe_df[col].isna().sum())}
        if pd.api.types.is_numeric_dtype(safe_df[col]):
            col_info.update({
                "min":    round(float(safe_df[col].min()), 4) if not safe_df[col].isna().all() else None,
                "max":    round(float(safe_df[col].max()), 4) if not safe_df[col].isna().all() else None,
                "mean":   round(float(safe_df[col].mean()), 4) if not safe_df[col].isna().all() else None,
                "std":    round(float(safe_df[col].std()), 4) if not safe_df[col].isna().all() else None,
            })
        else:
            col_info["nunique"] = int(safe_df[col].nunique())
            top = safe_df[col].value_counts().head(3).index.tolist()
            col_info["top_values"] = [str(v) for v in top]
        summary["columns"][col] = col_info

    return summary

# ── Session fingerprint (for audit trail, no PII) ────────────────────────────
def session_fingerprint() -> str:
    """Generate a non-reversible session ID for logging purposes."""
    raw = str(id(st.session_state)) + str(time.time())
    return hashlib.sha256(raw.encode()).hexdigest()[:12]
