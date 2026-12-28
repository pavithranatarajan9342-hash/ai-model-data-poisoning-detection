"""Explainable multi-signal risk scoring and end-to-end detection orchestration."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import Config
from detection.anomaly_detection import (
    analyze_feature_distributions,
    run_duplicate_and_unusual_detection,
    run_isolation_forest,
    run_lof_detection,
    run_statistical_detection,
)
from detection.label_analysis import run_label_inconsistency_analysis
from detection.preprocessing import build_feature_matrix, preprocess_dataset, serialize_row


def _severity_label(score: float) -> str:
    if score >= 80.0:
        return "Critical"
    if score >= 65.0:
        return "High"
    if score >= Config.SUSPICIOUS_SCORE_THRESHOLD:
        return "Medium"
    return "Low"


def _dataset_risk_level(suspicious_pct: float, conflict_count: int, total_rows: int) -> str:
    conflict_pct = (conflict_count / total_rows * 100.0) if total_rows > 0 else 0.0
    if suspicious_pct >= Config.HIGH_RISK_PCT or conflict_pct >= 5.0:
        return "High Risk"
    if suspicious_pct >= Config.MEDIUM_RISK_PCT or conflict_count > 0:
        return "Medium Risk"
    return "Low Risk"


def run_full_detection(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    missing_strategy: str = "median_mode",
) -> Dict[str, Any]:
    """Execute complete preprocessing + 6-technique detection + explainable risk fusion."""
    work_df, raw_df, prep_summary = preprocess_dataset(
        df, target_column=target_column, missing_strategy=missing_strategy
    )
    numeric_cols = prep_summary["numeric_features"]
    categorical_cols = prep_summary["categorical_features"]
    target_col = prep_summary["target_column"]

    X = build_feature_matrix(work_df, numeric_cols, categorical_cols)

    # Run all detection modules
    stat_res = run_statistical_detection(work_df, numeric_cols)
    iso_res = run_isolation_forest(X)
    lof_res = run_lof_detection(X)
    dup_res = run_duplicate_and_unusual_detection(
        raw_df, work_df, numeric_cols, categorical_cols, target_col=target_col
    )
    lbl_res = run_label_inconsistency_analysis(work_df, raw_df, X, numeric_cols, target_col)
    dist_res = analyze_feature_distributions(work_df, numeric_cols, categorical_cols)

    use_target = bool(lbl_res.get("enabled", False))
    weights = Config.WEIGHTS_WITH_TARGET if use_target else Config.WEIGHTS_NO_TARGET

    n = len(work_df)
    flagged_rows: List[Dict[str, Any]] = []
    detector_hits = {
        "statistical": int(stat_res["flagged_count"]),
        "isolation_forest": int(iso_res["flagged_count"]),
        "lof": int(lof_res["flagged_count"]),
        "label_inconsistency": int(lbl_res["flagged_count"]),
        "duplicate_unusual": int(dup_res["flagged_count"]),
    }

    score_bins = [0] * 5  # 0-20, 20-40, 40-60, 60-80, 80-100
    all_scores: List[float] = []

    for i in range(n):
        active_detectors: List[str] = []
        row_reasons: List[str] = []

        if stat_res["flags"][i]:
            active_detectors.append("Statistical")
            row_reasons.extend(stat_res["reasons"][i][:3])
        if iso_res["flags"][i]:
            active_detectors.append("Isolation Forest")
            row_reasons.extend(iso_res["reasons"][i][:1])
        if lof_res["flags"][i]:
            active_detectors.append("LOF")
            row_reasons.extend(lof_res["reasons"][i][:1])
        if use_target and lbl_res["flags"][i]:
            active_detectors.append("Label Analysis")
            row_reasons.extend(lbl_res["reasons"][i][:2])
        if dup_res["flags"][i]:
            active_detectors.append("Duplicate/Unusual")
            row_reasons.extend(dup_res["reasons"][i][:2])

        consensus = min(1.0, max(0, len(active_detectors) - 1) / 3.0)

        fused = (
            weights["statistical"] * stat_res["scores"][i]
            + weights["isolation_forest"] * iso_res["scores"][i]
            + weights["lof"] * lof_res["scores"][i]
            + weights["duplicate_unusual"] * dup_res["scores"][i]
            + weights["consensus"] * consensus
        )
        if use_target:
            fused += weights["label_inconsistency"] * lbl_res["scores"][i]

        score_100 = round(float(np.clip(fused * 100.0, 0.0, 100.0)), 2)

        # Boost rule: direct high-confidence poisoning indicators must always stand out
        is_direct_conflict = use_target and lbl_res["scores"][i] >= 0.90
        is_multi_consensus = len(active_detectors) >= 2
        if is_direct_conflict:
            score_100 = max(score_100, 82.0)
        elif is_multi_consensus:
            score_100 = max(score_100, 50.0)
        elif dup_res["scores"][i] >= 0.65:
            score_100 = max(score_100, 48.0)

        all_scores.append(score_100)
        bin_idx = min(4, int(score_100 // 20))
        score_bins[bin_idx] += 1

        is_flagged = score_100 >= Config.SUSPICIOUS_SCORE_THRESHOLD or is_direct_conflict
        if is_flagged:
            if not row_reasons:
                row_reasons.append("Elevated combined anomaly score across multiple detectors.")
            orig_row_index = int(raw_df.index[i])
            flagged_rows.append(
                {
                    "row_index": orig_row_index,
                    "suspicious_score": score_100,
                    "severity": _severity_label(score_100),
                    "detectors": active_detectors,
                    "reasons_text": "; ".join(row_reasons),
                    "record": serialize_row(raw_df.iloc[i]),
                }
            )

    flagged_rows.sort(key=lambda r: (-r["suspicious_score"], r["row_index"]))
    suspicious_count = len(flagged_rows)
    normal_count = max(0, n - suspicious_count)
    suspicious_pct = (suspicious_count / n * 100.0) if n > 0 else 0.0
    overall_score = float(np.mean(all_scores)) if all_scores else 0.0
    risk_level = _dataset_risk_level(suspicious_pct, int(lbl_res.get("conflict_count", 0)), n)

    summary = {
        "preprocessing": prep_summary,
        "detector_hits": detector_hits,
        "label_analysis_enabled": use_target,
        "label_conflicts": int(lbl_res.get("conflict_count", 0)),
        "class_distribution": lbl_res.get("class_distribution", {}),
        "score_histogram": {
            "labels": ["0–20", "20–40", "40–60", "60–80", "80–100"],
            "counts": score_bins,
        },
        "weights_used": weights,
        "score_threshold": Config.SUSPICIOUS_SCORE_THRESHOLD,
        "disclaimer": Config.SCIENTIFIC_DISCLAIMER,
    }

    return {
        "total_records": n,
        "normal_records": normal_count,
        "suspicious_records": suspicious_count,
        "suspicious_pct": round(suspicious_pct, 2),
        "overall_score": round(overall_score, 2),
        "risk_level": risk_level,
        "summary": summary,
        "distribution": dist_res,
        "flagged_rows": flagged_rows,
        "target_column": target_col,
        "missing_strategy": prep_summary["strategy_applied"],
    }
