"""Leakage-free baseline vs. user-approved filtered ML model evaluation."""

from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from detection.preprocessing import detect_column_types


def _build_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
    model_name: str,
) -> Pipeline:
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)

    return Pipeline([("prep", preprocessor), ("clf", clf)])


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    avg_mode = "binary" if len(labels) == 2 else "weighted"
    pos_label = labels[1] if len(labels) == 2 else None
    kwargs: Dict[str, Any] = {"average": avg_mode, "zero_division": 0}
    if avg_mode == "binary":
        kwargs["pos_label"] = pos_label
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "precision": round(float(precision_score(y_true, y_pred, **kwargs)) * 100.0, 2),
        "recall": round(float(recall_score(y_true, y_pred, **kwargs)) * 100.0, 2),
        "f1_score": round(float(f1_score(y_true, y_pred, **kwargs)) * 100.0, 2),
    }


def evaluate_before_after(
    df: pd.DataFrame,
    target_column: str,
    approved_exclude_indices: Set[int],
    model_name: str = "random_forest",
    test_size: float = 0.25,
) -> Dict[str, Any]:
    """
    Compare baseline vs. filtered model using a strictly leakage-free holdout split:
    1. Split raw dataset into Train and Untouched Test sets FIRST.
    2. Train baseline pipeline strictly on Train; evaluate on Untouched Test.
    3. Remove user-approved flagged rows ONLY from Train (never from Test).
    4. Train identical fresh pipeline on Filtered Train; evaluate on the EXACT same Untouched Test.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in dataset.")

    raw_df = df.copy()
    raw_df.index = pd.RangeIndex(start=0, stop=len(raw_df), step=1)
    raw_df = raw_df.dropna(subset=[target_column]).copy()

    if len(raw_df) < 25:
        raise ValueError("At least 25 labelled records are required for reliable train/test evaluation.")

    numeric_cols, categorical_cols, _ = detect_column_types(raw_df)
    feat_numeric = [c for c in numeric_cols if c != target_column]
    feat_categorical = [c for c in categorical_cols if c != target_column]
    if not feat_numeric and not feat_categorical:
        raise ValueError("Dataset must contain at least one feature column besides the target.")

    # Coerce numeric columns cleanly (let pipeline imputer handle NaN strictly within train fold)
    X_all = raw_df[feat_numeric + feat_categorical].copy()
    for col in feat_numeric:
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in feat_categorical:
        X_all[col] = X_all[col].where(X_all[col].isna(), X_all[col].astype(str).str.strip())

    y_all = raw_df[target_column].astype(str).str.strip()
    class_counts = y_all.value_counts()
    if len(class_counts) < 2:
        raise ValueError("Target column must contain at least 2 distinct classes.")
    if len(class_counts) > 20:
        raise ValueError("Target column has more than 20 classes; classification evaluation is limited to <= 20 classes.")

    stratify_vec = y_all if int(class_counts.min()) >= 2 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=42, stratify=stratify_vec
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=42
        )

    labels = sorted(y_all.unique().tolist())

    # Step 1: Baseline model trained on full X_train
    base_pipe = _build_pipeline(feat_numeric, feat_categorical, model_name)
    base_pipe.fit(X_train, y_train)
    base_pred = base_pipe.predict(X_test)
    baseline_metrics = _compute_metrics(y_test.to_numpy(), base_pred, labels)
    baseline_cm = confusion_matrix(y_test.to_numpy(), base_pred, labels=labels).tolist()

    # Step 2: Filter ONLY approved rows that reside in X_train (protect holdout test set!)
    train_exclude_mask = X_train.index.isin(approved_exclude_indices)
    excluded_from_train = int(train_exclude_mask.sum())
    X_train_filtered = X_train.loc[~train_exclude_mask]
    y_train_filtered = y_train.loc[~train_exclude_mask]

    if len(X_train_filtered) < 10 or y_train_filtered.nunique() < 2:
        raise ValueError(
            "Excluding the selected records leaves too few training rows or fewer than 2 classes. "
            "Please keep more records before evaluating."
        )

    # Step 3: Filtered model trained on X_train_filtered, evaluated on IDENTICAL X_test
    filt_pipe = _build_pipeline(feat_numeric, feat_categorical, model_name)
    filt_pipe.fit(X_train_filtered, y_train_filtered)
    filt_pred = filt_pipe.predict(X_test)
    filtered_metrics = _compute_metrics(y_test.to_numpy(), filt_pred, labels)
    filtered_cm = confusion_matrix(y_test.to_numpy(), filt_pred, labels=labels).tolist()

    model_label = "Logistic Regression" if model_name == "logistic_regression" else "Random Forest"

    return {
        "model_name": model_label,
        "target_column": target_column,
        "test_size": test_size,
        "train_count": int(len(X_train)),
        "filtered_train_count": int(len(X_train_filtered)),
        "test_count": int(len(X_test)),
        "excluded_count": excluded_from_train,
        "baseline_metrics": baseline_metrics,
        "filtered_metrics": filtered_metrics,
        "baseline_cm": baseline_cm,
        "filtered_cm": filtered_cm,
        "labels": labels,
    }
