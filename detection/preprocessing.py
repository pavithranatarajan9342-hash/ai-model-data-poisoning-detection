"""Dataset loading, profiling, invalid-type detection, and preprocessing."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import Config

ALLOWED_MISSING_STRATEGIES = ("median_mode", "zero_unknown", "drop_missing")


def safe_read_csv(file_path: Path) -> pd.DataFrame:
    """Safely load a CSV file trying UTF-8 first, then latin-1."""
    path = Path(file_path)
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            if df.empty or len(df.columns) == 0:
                raise ValueError("The uploaded CSV file contains no rows or columns.")
            if len(df) > Config.MAX_ROWS_ALLOWED:
                raise ValueError(
                    f"Dataset exceeds the maximum allowed limit of {Config.MAX_ROWS_ALLOWED:,} rows."
                )
            if len(df.columns) > Config.MAX_COLUMNS_ALLOWED:
                raise ValueError(
                    f"Dataset exceeds the maximum allowed limit of {Config.MAX_COLUMNS_ALLOWED} columns."
                )
            # Clean column names safely while preserving uniqueness
            cleaned_cols: List[str] = []
            seen: Dict[str, int] = {}
            for idx, col in enumerate(df.columns):
                base = str(col).strip() or f"column_{idx + 1}"
                if base in seen:
                    seen[base] += 1
                    cleaned_cols.append(f"{base}_{seen[base]}")
                else:
                    seen[base] = 0
                    cleaned_cols.append(base)
            df.columns = cleaned_cols
            return df
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse CSV structure: {exc}") from exc
    raise ValueError(f"Unable to decode CSV file encoding: {last_err}")


def detect_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Identify numeric, categorical columns and detect invalid mixed-type values."""
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    type_issues: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        if len(non_null) == 0:
            categorical_cols.append(col)
            type_issues.append(
                {
                    "column": col,
                    "issue": "All values are missing",
                    "invalid_count": int(len(series)),
                    "samples": [],
                }
            )
            continue

        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
            continue

        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
            # Check infinities
            inf_mask = np.isinf(series.astype(float))
            if inf_mask.any():
                type_issues.append(
                    {
                        "column": col,
                        "issue": "Contains infinite values",
                        "invalid_count": int(inf_mask.sum()),
                        "samples": [str(v) for v in series[inf_mask].head(3).tolist()],
                    }
                )
            continue

        # Attempt numeric coercion to spot mostly-numeric columns polluted with bad strings
        coerced = pd.to_numeric(non_null.astype(str).str.strip(), errors="coerce")
        valid_ratio = float(coerced.notna().mean())
        if valid_ratio >= 0.80:
            numeric_cols.append(col)
            bad_mask = coerced.isna()
            if bad_mask.any():
                bad_vals = non_null[bad_mask].astype(str).unique().tolist()[:5]
                type_issues.append(
                    {
                        "column": col,
                        "issue": "Mixed non-numeric values inside numeric column",
                        "invalid_count": int(bad_mask.sum()),
                        "samples": bad_vals,
                    }
                )
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols, type_issues


def suggest_target_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically suggest a likely target/label column if present."""
    preferred = {
        "label",
        "target",
        "class",
        "y",
        "is_fraud",
        "fraud",
        "attack",
        "malicious",
        "outcome",
        "status",
        "category",
    }
    for col in df.columns:
        if col.lower() in preferred and 2 <= df[col].nunique(dropna=True) <= 20:
            return col
    for col in reversed(df.columns):
        if 2 <= df[col].nunique(dropna=True) <= 10:
            return col
    return None


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Build complete dataset schema and quality summary for preview/analysis."""
    numeric_cols, categorical_cols, type_issues = detect_column_types(df)
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated(keep="first").sum())

    columns_meta: List[Dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        miss = int(series.isna().sum())
        uniq = int(series.nunique(dropna=True))
        col_type = "numeric" if col in numeric_cols else "categorical"
        info: Dict[str, Any] = {
            "name": col,
            "type": col_type,
            "dtype": str(series.dtype),
            "missing": miss,
            "missing_pct": round((miss / total_rows * 100.0) if total_rows else 0.0, 2),
            "unique": uniq,
        }
        if col_type == "numeric":
            num_s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(num_s) > 0:
                info["min"] = round(float(num_s.min()), 4)
                info["max"] = round(float(num_s.max()), 4)
                info["mean"] = round(float(num_s.mean()), 4)
                info["std"] = round(float(num_s.std(ddof=0)), 4)
        else:
            top_vals = series.astype(str).value_counts().head(3).to_dict()
            info["top_values"] = {str(k): int(v) for k, v in top_vals.items()}
        columns_meta.append(info)

    return {
        "row_count": total_rows,
        "col_count": total_cols,
        "missing_count": missing_total,
        "missing_pct": round((missing_total / (total_rows * total_cols) * 100.0) if (total_rows and total_cols) else 0.0, 2),
        "duplicate_count": duplicate_total,
        "duplicate_pct": round((duplicate_total / total_rows * 100.0) if total_rows else 0.0, 2),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "type_issues": type_issues,
        "columns": columns_meta,
        "suggested_target": suggest_target_column(df),
    }


def preprocess_dataset(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    missing_strategy: str = "median_mode",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Preprocess dataframe safely while preserving original row index tracking.

    Returns:
        work_df: cleaned feature+target dataframe (indexed by original row index)
        raw_df: copy of original dataframe aligned to work_df.index
        summary: preprocessing report dict
    """
    if missing_strategy not in ALLOWED_MISSING_STRATEGIES:
        missing_strategy = "median_mode"

    raw_df = df.copy()
    raw_df.index = pd.RangeIndex(start=0, stop=len(raw_df), step=1)

    numeric_cols, categorical_cols, type_issues = detect_column_types(raw_df)
    target_col = target_column if (target_column and target_column in raw_df.columns) else None

    feature_numeric = [c for c in numeric_cols if c != target_col]
    feature_categorical = [c for c in categorical_cols if c != target_col]

    work_df = raw_df.copy()
    coerced_invalid_count = 0

    # Coerce numeric feature columns cleanly, turning invalid text or inf into NaN
    for col in feature_numeric:
        before_na = int(work_df[col].isna().sum())
        coerced = pd.to_numeric(work_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        after_na = int(coerced.isna().sum())
        coerced_invalid_count += max(0, after_na - before_na)
        work_df[col] = coerced

    # Normalize categorical feature strings
    for col in feature_categorical:
        work_df[col] = work_df[col].where(work_df[col].isna(), work_df[col].astype(str).str.strip())

    missing_before = int(work_df.isna().sum().sum())
    dropped_rows = 0

    if missing_strategy == "drop_missing":
        kept_mask = ~work_df.isna().any(axis=1)
        if kept_mask.sum() >= 10:
            dropped_rows = int((~kept_mask).sum())
            work_df = work_df.loc[kept_mask].copy()
            raw_df = raw_df.loc[kept_mask].copy()
        else:
            # Fallback to median/mode if dropping would leave too few records
            missing_strategy = "median_mode"

    imputed_cells = 0
    if missing_strategy == "median_mode":
        for col in feature_numeric:
            n_miss = int(work_df[col].isna().sum())
            if n_miss > 0:
                med = work_df[col].median()
                fill_val = float(med) if pd.notna(med) else 0.0
                work_df[col] = work_df[col].fillna(fill_val)
                imputed_cells += n_miss
        for col in feature_categorical:
            n_miss = int(work_df[col].isna().sum())
            if n_miss > 0:
                modes = work_df[col].dropna().mode()
                fill_val = str(modes.iloc[0]) if len(modes) > 0 else "Unknown"
                work_df[col] = work_df[col].fillna(fill_val)
                imputed_cells += n_miss
    elif missing_strategy == "zero_unknown":
        for col in feature_numeric:
            n_miss = int(work_df[col].isna().sum())
            if n_miss > 0:
                work_df[col] = work_df[col].fillna(0.0)
                imputed_cells += n_miss
        for col in feature_categorical:
            n_miss = int(work_df[col].isna().sum())
            if n_miss > 0:
                work_df[col] = work_df[col].fillna("Unknown")
                imputed_cells += n_miss

    if target_col and work_df[target_col].isna().any():
        # Fill missing target temporarily for feature-level checks; label analysis handles missing targets explicitly
        pass

    duplicate_rows = int(raw_df.duplicated(keep=False).sum())
    exact_extra_duplicates = int(raw_df.duplicated(keep="first").sum())

    summary = {
        "strategy_applied": missing_strategy,
        "original_rows": int(len(df)),
        "processed_rows": int(len(work_df)),
        "dropped_rows": dropped_rows,
        "missing_before": missing_before,
        "imputed_cells": imputed_cells,
        "coerced_invalid_values": coerced_invalid_count,
        "duplicate_extra_rows": exact_extra_duplicates,
        "duplicate_involved_rows": duplicate_rows,
        "numeric_features": feature_numeric,
        "categorical_features": feature_categorical,
        "target_column": target_col,
        "type_issues": type_issues,
    }
    return work_df, raw_df, summary


def build_feature_matrix(
    work_df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    max_ohe_cardinality: int = 20,
) -> np.ndarray:
    """Build scaled numeric + encoded categorical matrix for ML anomaly detectors."""
    parts: List[np.ndarray] = []

    if numeric_cols:
        num_arr = work_df[numeric_cols].astype(float).fillna(0.0).to_numpy()
        means = np.mean(num_arr, axis=0)
        stds = np.std(num_arr, axis=0)
        stds = np.where(stds < 1e-12, 1.0, stds)
        scaled = (num_arr - means) / stds
        parts.append(np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0))

    for col in categorical_cols:
        series = work_df[col].fillna("Unknown").astype(str)
        nunique = series.nunique()
        if 2 <= nunique <= max_ohe_cardinality:
            dummies = pd.get_dummies(series, dtype=float).to_numpy()
            # Scale down one-hot slightly so dense numeric distances remain balanced
            parts.append(dummies * 0.5)
        elif nunique > max_ohe_cardinality:
            # Frequency encoding for high-cardinality columns
            freqs = series.value_counts(normalize=True)
            encoded = series.map(freqs).fillna(0.0).to_numpy().reshape(-1, 1)
            parts.append(encoded)

    if not parts:
        return np.zeros((len(work_df), 1), dtype=float)
    return np.hstack(parts)


def serialize_row(row_series: pd.Series) -> Dict[str, Any]:
    """Convert a pandas row safely to JSON-serializable dict."""
    out: Dict[str, Any] = {}
    for k, v in row_series.items():
        if pd.isna(v):
            out[str(k)] = None
        elif isinstance(v, (np.integer,)):
            out[str(k)] = int(v)
        elif isinstance(v, (np.floating, float)):
            if np.isinf(v) or np.isnan(v):
                out[str(k)] = str(v)
            else:
                out[str(k)] = round(float(v), 4)
        else:
            out[str(k)] = str(v)[:120]
    return out
