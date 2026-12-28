"""Multi-technique anomaly detection: Statistical, Isolation Forest, LOF, Duplicates, Feature Distributions."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from config import Config


def _normalize_scores(raw: np.ndarray) -> np.ndarray:
    """Normalize arbitrary non-negative anomaly magnitudes into [0, 1]."""
    arr = np.nan_to_num(raw.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) == 0:
        return arr
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if max_v - min_v < 1e-12:
        return np.zeros_like(arr)
    return np.clip((arr - min_v) / (max_v - min_v), 0.0, 1.0)


def run_statistical_detection(
    work_df: pd.DataFrame,
    numeric_cols: List[str],
    z_threshold: float = Config.Z_SCORE_THRESHOLD,
    iqr_multiplier: float = Config.IQR_MULTIPLIER,
) -> Dict[str, Any]:
    """Detect outliers per record using Z-score and IQR rules with exact feature-level reasons."""
    n = len(work_df)
    scores = np.zeros(n, dtype=float)
    flags = np.zeros(n, dtype=bool)
    reasons: List[List[str]] = [[] for _ in range(n)]

    if not numeric_cols or n < 5:
        return {"scores": scores, "flags": flags, "reasons": reasons, "flagged_count": 0}

    max_z_per_row = np.zeros(n, dtype=float)
    outlier_feature_count = np.zeros(n, dtype=int)

    for col in numeric_cols:
        vals = work_df[col].astype(float).to_numpy()
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        q1 = float(np.percentile(vals, 25))
        q3 = float(np.percentile(vals, 75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr

        z_scores = np.abs((vals - mean) / std) if std > 1e-12 else np.zeros(n)
        iqr_out = (vals < lower) | (vals > upper) if iqr > 1e-12 else np.zeros(n, dtype=bool)
        z_out = z_scores > z_threshold

        max_z_per_row = np.maximum(max_z_per_row, z_scores)

        combined = z_out | iqr_out
        outlier_feature_count += combined.astype(int)

        for i in np.where(combined)[0]:
            v = vals[i]
            if z_out[i] and iqr_out[i]:
                bound_msg = f"outside IQR [{lower:.2f}, {upper:.2f}]"
                reasons[i].append(f"{col}={v:.2f} (Z-score {z_scores[i]:.2f}, {bound_msg})")
            elif z_out[i]:
                reasons[i].append(f"{col}={v:.2f} (Z-score {z_scores[i]:.2f} > {z_threshold:.1f})")
            else:
                bound_dir = f"< {lower:.2f}" if v < lower else f"> {upper:.2f}"
                reasons[i].append(f"{col}={v:.2f} (IQR outlier {bound_dir})")

    # Smooth score combining max Z severity and count of outlying features
    z_component = np.clip((max_z_per_row - 1.5) / 4.0, 0.0, 1.0)
    feat_component = np.clip(outlier_feature_count / max(1.0, min(3.0, len(numeric_cols))), 0.0, 1.0)
    scores = np.clip(0.65 * z_component + 0.35 * feat_component, 0.0, 1.0)
    flags = outlier_feature_count > 0

    return {
        "scores": scores,
        "flags": flags,
        "reasons": reasons,
        "flagged_count": int(flags.sum()),
    }


def run_isolation_forest(X: np.ndarray, contamination: str | float = "auto") -> Dict[str, Any]:
    """Run Scikit-learn Isolation Forest and convert anomaly margins to [0, 1] scores."""
    n = len(X)
    if n < 15 or X.shape[1] == 0:
        return {
            "scores": np.zeros(n, dtype=float),
            "flags": np.zeros(n, dtype=bool),
            "reasons": [[] for _ in range(n)],
            "flagged_count": 0,
        }

    # Moderate contamination cap keeps clean datasets low-risk while flagging true anomalies
    contam = 0.08 if contamination == "auto" else float(contamination)
    model = IsolationForest(
        n_estimators=150,
        contamination=contam,
        random_state=42,
        n_jobs=1,
    )
    preds = model.fit_predict(X)
    raw_anomaly = -model.decision_function(X)  # higher = more anomalous
    scores = _normalize_scores(raw_anomaly)
    flags = preds == -1

    reasons: List[List[str]] = [[] for _ in range(n)]
    for i in np.where(flags)[0]:
        reasons[i].append(f"Isolation Forest flagged global anomaly (score {scores[i]:.2f})")

    return {
        "scores": scores,
        "flags": flags,
        "reasons": reasons,
        "flagged_count": int(flags.sum()),
    }


def run_lof_detection(X: np.ndarray) -> Dict[str, Any]:
    """Run Local Outlier Factor to detect local-density anomalies."""
    n = len(X)
    if n < 15 or X.shape[1] == 0:
        return {
            "scores": np.zeros(n, dtype=float),
            "flags": np.zeros(n, dtype=bool),
            "reasons": [[] for _ in range(n)],
            "flagged_count": 0,
        }

    n_neighbors = min(20, max(5, n // 10))
    n_neighbors = min(n_neighbors, n - 1)
    model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=0.07)
    preds = model.fit_predict(X)
    raw_lof = -model.negative_outlier_factor_  # 1.0 normal, >1.5 outlier
    # Softly clip extreme LOF spikes before scaling
    clipped = np.clip(raw_lof - 1.0, 0.0, 5.0)
    scores = np.clip(clipped / 2.0, 0.0, 1.0)
    flags = preds == -1

    reasons: List[List[str]] = [[] for _ in range(n)]
    for i in np.where(flags)[0]:
        reasons[i].append(f"Local Outlier Factor density deviation (LOF {raw_lof[i]:.2f})")

    return {
        "scores": scores,
        "flags": flags,
        "reasons": reasons,
        "flagged_count": int(flags.sum()),
    }


def run_duplicate_and_unusual_detection(
    raw_df: pd.DataFrame,
    work_df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    target_col: str | None = None,
    rare_threshold: float = Config.RARE_CATEGORY_THRESHOLD,
) -> Dict[str, Any]:
    """Detect exact duplicates, invalid coerced values, missingness bursts, and rare categories."""
    n = len(raw_df)
    scores = np.zeros(n, dtype=float)
    flags = np.zeros(n, dtype=bool)
    reasons: List[List[str]] = [[] for _ in range(n)]

    # 1. Exact duplicate rows (all columns)
    dup_counts = raw_df.groupby(list(raw_df.columns), dropna=False).transform("size")
    dup_mask = dup_counts > 1
    for i in np.where(dup_mask.to_numpy())[0]:
        cnt = int(dup_counts.iloc[i])
        scores[i] = max(scores[i], min(1.0, 0.65 + 0.08 * min(cnt - 2, 4)))
        flags[i] = True
        reasons[i].append(f"Exact duplicate record (appears {cnt} times)")

    # 2. Rare categorical values (excluding target)
    feat_cats = [c for c in categorical_cols if c != target_col]
    for col in feat_cats:
        series = work_df[col].astype(str)
        freqs = series.value_counts(normalize=True)
        rare_vals = set(freqs[freqs < rare_threshold].index.tolist())
        if not rare_vals or len(freqs) > 50:
            continue
        rare_mask = series.isin(rare_vals).to_numpy()
        for i in np.where(rare_mask)[0]:
            val = series.iloc[i]
            pct = float(freqs[val]) * 100.0
            scores[i] = max(scores[i], 0.55)
            flags[i] = True
            reasons[i].append(f"Rare category in {col}: '{val}' ({pct:.2f}% frequency)")

    # 3. Rows with unusually high missingness or invalid coerced numeric values
    raw_missing_per_row = raw_df.isna().sum(axis=1).to_numpy()
    num_cols_total = max(1, len(raw_df.columns))
    bad_row_missing = raw_missing_per_row >= max(2, int(np.ceil(num_cols_total * 0.25)))
    for i in np.where(bad_row_missing)[0]:
        scores[i] = max(scores[i], 0.50)
        flags[i] = True
        reasons[i].append(f"High missing value count ({int(raw_missing_per_row[i])} empty fields)")

    # Invalid text inside numeric columns
    for col in numeric_cols:
        orig_non_null = raw_df[col].notna().to_numpy()
        coerced_na = pd.to_numeric(raw_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).isna().to_numpy()
        invalid_mask = orig_non_null & coerced_na
        for i in np.where(invalid_mask)[0]:
            val = str(raw_df[col].iloc[i])[:24]
            scores[i] = max(scores[i], 0.60)
            flags[i] = True
            reasons[i].append(f"Invalid numeric value in {col}: '{val}'")

    # 4. Exact feature-duplicate bursts (>= 3 copies ignoring target)
    feat_cols = [c for c in raw_df.columns if c != target_col]
    if feat_cols and n >= 10:
        feat_dup_counts = raw_df.groupby(feat_cols, dropna=False).transform("size")
        burst_mask = (feat_dup_counts >= 3) & (~dup_mask)
        for i in np.where(burst_mask.to_numpy())[0]:
            cnt = int(feat_dup_counts.iloc[i])
            scores[i] = max(scores[i], 0.70)
            flags[i] = True
            reasons[i].append(f"Repeated identical feature vector ({cnt} copies)")

    return {
        "scores": np.clip(scores, 0.0, 1.0),
        "flags": flags,
        "reasons": reasons,
        "flagged_count": int(flags.sum()),
    }


def analyze_feature_distributions(
    work_df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Dict[str, Any]:
    """Compute feature distribution diagnostics (skewness, kurtosis, tails, histograms)."""
    numeric_stats: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for col in numeric_cols:
        s = work_df[col].astype(float)
        if len(s) == 0:
            continue
        mean = float(s.mean())
        std = float(s.std(ddof=0))
        q1 = float(s.quantile(0.25))
        median = float(s.median())
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        skew = float(s.skew()) if len(s) > 2 and std > 1e-12 else 0.0
        kurt = float(s.kurt()) if len(s) > 3 and std > 1e-12 else 0.0
        outlier_mask = (s < (q1 - 1.5 * iqr)) | (s > (q3 + 1.5 * iqr)) if iqr > 1e-12 else pd.Series(False, index=s.index)
        outlier_pct = float(outlier_mask.mean() * 100.0)

        counts, edges = np.histogram(s.to_numpy(), bins=min(12, max(5, int(np.sqrt(len(s))))))
        bin_labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]

        col_status = "Normal"
        if std < 1e-12:
            col_status = "Constant"
            warnings.append(f"Feature '{col}' has zero variance (constant value).")
        elif abs(skew) > 2.5 or kurt > 10.0 or outlier_pct > 10.0:
            col_status = "Highly Skewed"
            warnings.append(
                f"Feature '{col}' shows heavy tails/skew (skew={skew:.2f}, kurtosis={kurt:.2f}, IQR outliers={outlier_pct:.1f}%)."
            )
        elif abs(skew) > 1.2 or outlier_pct > 5.0:
            col_status = "Moderate Skew"

        numeric_stats.append(
            {
                "column": col,
                "min": round(float(s.min()), 3),
                "max": round(float(s.max()), 3),
                "mean": round(mean, 3),
                "median": round(median, 3),
                "std": round(std, 3),
                "skewness": round(skew, 3),
                "kurtosis": round(kurt, 3),
                "iqr_outlier_pct": round(outlier_pct, 2),
                "status": col_status,
                "hist_labels": bin_labels,
                "hist_counts": [int(c) for c in counts],
            }
        )

    cat_stats: List[Dict[str, Any]] = []
    for col in categorical_cols[:10]:
        vc = work_df[col].astype(str).value_counts()
        if len(vc) == 0:
            continue
        rare_cnt = int((vc / len(work_df) < Config.RARE_CATEGORY_THRESHOLD).sum())
        if rare_cnt > 0:
            warnings.append(f"Categorical feature '{col}' has {rare_cnt} rare value(s) (<1% frequency).")
        cat_stats.append(
            {
                "column": col,
                "unique": int(len(vc)),
                "rare_categories": rare_cnt,
                "labels": [str(k)[:24] for k in vc.head(6).index.tolist()],
                "counts": [int(v) for v in vc.head(6).values.tolist()],
            }
        )

    return {
        "numeric": numeric_stats,
        "categorical": cat_stats,
        "warnings": warnings,
    }
