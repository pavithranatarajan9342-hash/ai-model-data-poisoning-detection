"""Label inconsistency analysis for labelled classification datasets."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def run_label_inconsistency_analysis(
    work_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    X: np.ndarray,
    numeric_cols: List[str],
    target_column: Optional[str],
) -> Dict[str, Any]:
    """
    Detect potential label-flipping or mislabelled records using:
    1. Exact feature-vector duplicates with conflicting labels
    2. k-NN neighborhood label disagreement
    3. Class-conditional extreme feature values (Z-score within assigned class)
    """
    n = len(work_df)
    scores = np.zeros(n, dtype=float)
    flags = np.zeros(n, dtype=bool)
    reasons: List[List[str]] = [[] for _ in range(n)]

    if not target_column or target_column not in work_df.columns or n < 10:
        return {
            "enabled": False,
            "scores": scores,
            "flags": flags,
            "reasons": reasons,
            "flagged_count": 0,
            "conflict_count": 0,
            "class_distribution": {},
        }

    labels_raw = raw_df[target_column]
    valid_mask = labels_raw.notna().to_numpy()
    labels = labels_raw.astype(str).str.strip().to_numpy()

    vc = labels_raw.dropna().astype(str).str.strip().value_counts()
    class_distribution = {str(k): int(v) for k, v in vc.items()}

    # If target looks continuous (too many unique values), skip classification label consistency
    if len(vc) < 2 or len(vc) > min(25, max(10, n // 4)):
        return {
            "enabled": False,
            "scores": scores,
            "flags": flags,
            "reasons": reasons,
            "flagged_count": 0,
            "conflict_count": 0,
            "class_distribution": class_distribution,
            "note": "Target column has too many unique values for classification label consistency analysis.",
        }

    # Missing target values themselves are flagged
    for i in np.where(~valid_mask)[0]:
        scores[i] = max(scores[i], 0.70)
        flags[i] = True
        reasons[i].append(f"Missing target label in '{target_column}'")

    # 1. Exact duplicate features carrying conflicting target labels
    feature_cols = [c for c in raw_df.columns if c != target_column]
    conflict_count = 0
    if feature_cols:
        conflict_idx_set = set()
        key_to_rows: Dict[tuple, List[int]] = {}
        for pos in np.where(valid_mask)[0]:
            k = tuple(str(v) for v in work_df.iloc[pos][feature_cols].tolist())
            key_to_rows.setdefault(k, []).append(int(pos))
        for _, row_positions in key_to_rows.items():
            if len(row_positions) > 1:
                uniq_labels = sorted({labels[p] for p in row_positions})
                if len(uniq_labels) > 1:
                    conflict_idx_set.update(row_positions)
                    lbl_str = ", ".join(uniq_labels[:4])
                    for p in row_positions:
                        scores[p] = max(scores[p], 0.95)
                        flags[p] = True
                        reasons[p].append(
                            f"Conflicting label duplicate: identical features assigned labels [{lbl_str}]"
                        )
        conflict_count = len(conflict_idx_set)

    # 2. k-NN neighborhood label disagreement
    valid_indices = np.where(valid_mask)[0]
    if X.shape[1] > 0 and len(valid_indices) >= 12:
        k = min(9, max(5, len(valid_indices) // 25))
        k = min(k, len(valid_indices) - 1)
        if k >= 3:
            nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
            nn.fit(X[valid_indices])
            _, neighbors = nn.kneighbors(X[valid_indices])
            for local_i, global_i in enumerate(valid_indices):
                nbr_local = neighbors[local_i][1:]  # exclude self
                nbr_labels = [labels[valid_indices[j]] for j in nbr_local]
                my_label = labels[global_i]
                agree_count = sum(1 for lbl in nbr_labels if lbl == my_label)
                disagree_ratio = 1.0 - (agree_count / len(nbr_labels))
                if disagree_ratio >= 0.75:
                    # Majority neighbor label
                    counts: Dict[str, int] = {}
                    for lbl in nbr_labels:
                        counts[lbl] = counts.get(lbl, 0) + 1
                    majority_lbl = max(counts, key=counts.get)
                    sub = min(1.0, 0.55 + 0.45 * ((disagree_ratio - 0.75) / 0.25))
                    scores[global_i] = max(scores[global_i], sub)
                    flags[global_i] = True
                    reasons[global_i].append(
                        f"Label inconsistency: '{my_label}' disagrees with {int(round(disagree_ratio * 100))}% of {len(nbr_labels)} nearest neighbors (majority '{majority_lbl}')"
                    )
                elif disagree_ratio >= 0.60:
                    scores[global_i] = max(scores[global_i], 0.30)

    # 3. Class-conditional numeric extreme values
    if numeric_cols and len(valid_indices) >= 20:
        for cls_name, cls_cnt in class_distribution.items():
            if cls_cnt < 10:
                continue
            cls_pos = np.where((labels == cls_name) & valid_mask)[0]
            for col in numeric_cols:
                vals = work_df.iloc[cls_pos][col].astype(float).to_numpy()
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=0))
                if std < 1e-12:
                    continue
                zs = np.abs((vals - mean) / std)
                extreme = np.where(zs > 3.5)[0]
                for idx_in_cls in extreme:
                    pos = cls_pos[idx_in_cls]
                    scores[pos] = max(scores[pos], min(0.75, 0.45 + 0.08 * (zs[idx_in_cls] - 3.5)))
                    flags[pos] = True
                    reasons[pos].append(
                        f"Class-conditional anomaly: {col}={vals[idx_in_cls]:.2f} unusual inside class '{cls_name}' (Z={zs[idx_in_cls]:.2f})"
                    )

    return {
        "enabled": True,
        "scores": np.clip(scores, 0.0, 1.0),
        "flags": flags,
        "reasons": reasons,
        "flagged_count": int(flags.sum()),
        "conflict_count": conflict_count,
        "class_distribution": class_distribution,
    }
