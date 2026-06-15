"""
loader.py — Data Loading & Column Intelligence
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Handles:
  - CSV / TSV parsing with encoding detection
  - Intelligent column type classification
  - Dataset fingerprinting (what modules to activate)
"""

import io
import re
import chardet
import pandas as pd
import numpy as np
from dataclasses import dataclass, field

# ── Column type taxonomy ──────────────────────────────────────────────────────
@dataclass
class ColumnProfile:
    name:        str
    dtype:       str          # pandas dtype string
    role:        str          # numeric | categorical | datetime | text | geo_lat | geo_lng | id | boolean
    n_unique:    int
    null_pct:    float
    sample:      list         # up to 5 non-null samples


@dataclass
class DatasetProfile:
    shape:           tuple
    numeric_cols:    list[str] = field(default_factory=list)
    categorical_cols:list[str] = field(default_factory=list)
    datetime_cols:   list[str] = field(default_factory=list)
    text_cols:       list[str] = field(default_factory=list)
    geo_lat_col:     str | None = None
    geo_lng_col:     str | None = None
    id_cols:         list[str] = field(default_factory=list)
    boolean_cols:    list[str] = field(default_factory=list)
    target_col:      str | None = None   # best candidate for a "value" column

    # Module activation flags
    has_timeseries:  bool = False
    has_geospatial:  bool = False
    has_text:        bool = False
    has_categorical: bool = False


# ── Encoding detection ────────────────────────────────────────────────────────
def _detect_encoding(raw_bytes: bytes) -> str:
    result = chardet.detect(raw_bytes[:50_000])
    enc = result.get("encoding") or "utf-8"
    # Normalise common aliases
    return enc.lower().replace("iso-8859-1", "latin-1").replace("windows-1252", "latin-1")


# ── CSV parsing ───────────────────────────────────────────────────────────────
def load_dataframe(uploaded_file) -> tuple[pd.DataFrame, str]:
    """
    Parse an uploaded Streamlit file object into a DataFrame.
    Returns (df, info_message).
    Raises ValueError on unrecoverable parse errors.
    """
    raw = uploaded_file.read()
    encoding = _detect_encoding(raw)

    # Detect separator
    head = raw[:4096].decode(encoding, errors="replace")
    sep = "\t" if head.count("\t") > head.count(",") else ","

    try:
        df = pd.read_csv(
            io.BytesIO(raw),
            sep=sep,
            encoding=encoding,
            low_memory=False,
            on_bad_lines="skip",
        )
    except Exception as e:
        raise ValueError(f"Could not parse file: {e}")

    # Strip whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    # Drop fully empty rows and columns
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    info = (
        f"Loaded **{len(df):,} rows × {len(df.columns)} columns** "
        f"(encoding: {encoding}, separator: {'TAB' if sep == chr(9) else 'comma'})"
    )
    return df, info


# ── Column role detection ─────────────────────────────────────────────────────
_GEO_LAT_RE = re.compile(r"^(lat|latitude|lat_|_lat)$", re.I)
_GEO_LNG_RE = re.compile(r"^(lon|lng|long|longitude|lon_|_lon|lng_|_lng)$", re.I)
_ID_RE       = re.compile(r"(^id$|_id$|^id_|_uuid$|^uuid$|^key$|_key$|^index$)", re.I)
_DT_RE       = re.compile(r"(date|time|timestamp|created|updated|purchased|ordered)", re.I)

def _classify_column(series: pd.Series, col_name: str) -> str:
    """Classify a single column into a semantic role."""
    n = len(series)
    n_unique = series.nunique()
    null_pct = series.isna().mean()

    # Boolean
    non_null = series.dropna()
    if set(non_null.unique()).issubset({0, 1, True, False, "True", "False", "true", "false", "yes", "no", "YES", "NO"}):
        if n_unique <= 2:
            return "boolean"

    # ID columns (skip from analysis)
    if _ID_RE.search(col_name) and n_unique / max(n, 1) > 0.8:
        return "id"

    # Geo
    if _GEO_LAT_RE.match(col_name) and pd.api.types.is_numeric_dtype(series):
        return "geo_lat"
    if _GEO_LNG_RE.match(col_name) and pd.api.types.is_numeric_dtype(series):
        return "geo_lng"

    # Datetime — by name hint or actual parsing
    if _DT_RE.search(col_name):
        try:
            pd.to_datetime(series.dropna().head(50), infer_datetime_format=True)
            return "datetime"
        except Exception:
            pass

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Numeric
    if pd.api.types.is_numeric_dtype(series):
        # High-cardinality numerics with ID name → id
        if _ID_RE.search(col_name):
            return "id"
        return "numeric"

    # Text vs categorical
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        avg_len = non_null.astype(str).str.len().mean() if not non_null.empty else 0
        if avg_len > 40 and n_unique / max(n, 1) > 0.3:
            return "text"
        return "categorical"

    return "categorical"


# ── Dataset profiler ──────────────────────────────────────────────────────────
def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """
    Analyse a DataFrame and return a DatasetProfile describing
    all column roles and which analytical modules to activate.
    """
    profile = DatasetProfile(shape=df.shape)

    for col in df.columns:
        series = df[col]
        role = _classify_column(series, col)
        n_unique = int(series.nunique())
        null_pct = round(float(series.isna().mean()) * 100, 1)

        if role == "numeric":
            profile.numeric_cols.append(col)
        elif role == "categorical":
            profile.categorical_cols.append(col)
        elif role == "datetime":
            profile.datetime_cols.append(col)
            # Try to coerce
            try:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True)
            except Exception:
                pass
        elif role == "text":
            profile.text_cols.append(col)
        elif role == "geo_lat":
            profile.geo_lat_col = col
        elif role == "geo_lng":
            profile.geo_lng_col = col
        elif role == "id":
            profile.id_cols.append(col)
        elif role == "boolean":
            profile.boolean_cols.append(col)

    # Module flags
    profile.has_timeseries  = len(profile.datetime_cols) > 0
    profile.has_geospatial  = profile.geo_lat_col is not None and profile.geo_lng_col is not None
    profile.has_text        = len(profile.text_cols) > 0
    profile.has_categorical = len(profile.categorical_cols) > 0

    # Best target column: highest-variance numeric that is not an ID
    if profile.numeric_cols:
        variances = df[profile.numeric_cols].var().sort_values(ascending=False)
        profile.target_col = variances.index[0] if not variances.empty else None

    return profile


# ── Column summary for display ────────────────────────────────────────────────
def build_column_summary(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """
    Return a display-ready DataFrame summarising every column.
    """
    rows = []
    role_map = {}
    for role_name, cols in [
        ("numeric",     profile.numeric_cols),
        ("categorical", profile.categorical_cols),
        ("datetime",    profile.datetime_cols),
        ("text",        profile.text_cols),
        ("id",          profile.id_cols),
        ("boolean",     profile.boolean_cols),
    ]:
        for c in cols:
            role_map[c] = role_name
    if profile.geo_lat_col: role_map[profile.geo_lat_col] = "geo_lat"
    if profile.geo_lng_col: role_map[profile.geo_lng_col] = "geo_lng"

    for col in df.columns:
        s = df[col]
        row = {
            "Column":    col,
            "Role":      role_map.get(col, "unknown"),
            "Dtype":     str(s.dtype),
            "Non-Null":  f"{s.notna().sum():,}",
            "Null %":    f"{s.isna().mean()*100:.1f}%",
            "Unique":    f"{s.nunique():,}",
        }
        if pd.api.types.is_numeric_dtype(s):
            row["Min"] = f"{s.min():.2f}" if s.notna().any() else "—"
            row["Max"] = f"{s.max():.2f}" if s.notna().any() else "—"
            row["Mean"] = f"{s.mean():.2f}" if s.notna().any() else "—"
        else:
            row["Min"] = "—"
            row["Max"] = "—"
            row["Mean"] = "—"
        rows.append(row)

    return pd.DataFrame(rows)
