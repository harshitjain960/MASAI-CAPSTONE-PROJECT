"""Train churn models from the reconciled subscriber feature table.

All reported metrics are computed at runtime. Leakage-prone post-outcome fields
are excluded from the predictive feature set.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "churned"
LEAKAGE_COLUMNS = {"cancellation_reason", "retention_offer_declined"}


def _load_features():
    path = "outputs/subscriber_features.csv"
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} not found. Run generate_data.py, ingestion, build_db.py, and part_b_reconcile.py first."
        )
    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise ValueError(f"{path} must contain target column '{TARGET}'.")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame[frame[TARGET].isin([0, 1])].copy()
    if frame[TARGET].nunique() != 2:
        raise ValueError("Churn modeling requires both churned classes (0 and 1).")
    return frame


def _build_preprocessor(frame, feature_columns):
    numeric = [c for c in feature_columns if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in feature_columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers), numeric, categorical


def run_model_pipeline(seed=42):
    os.makedirs("outputs", exist_ok=True)
    frame = _load_features()
    excluded = {TARGET, "subscriber_id"} | LEAKAGE_COLUMNS
    feature_columns = [c for c in frame.columns if c not in excluded]
    if not feature_columns:
        raise ValueError("No usable predictive features remain after excluding target/leakage fields.")

    X = frame[feature_columns]
    y = frame[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    min_class = int(y_train.value_counts().min())
    folds = min(5, min_class)
    if folds < 2:
        raise ValueError("Not enough examples per class for stratified cross-validation.")

    preprocessor, numeric, categorical = _build_preprocessor(frame, feature_columns)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, class_weight="balanced",
            random_state=seed, n_jobs=-1
        ),
    }
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    comparison = []
    fitted = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        started = time.perf_counter()
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"},
            return_train_score=True, n_jobs=None
        )
        fit_seconds = time.perf_counter() - started
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        comparison.append({
            "model": name,
            "cv_f1_mean": float(scores["test_f1"].mean()),
            "cv_f1_std": float(scores["test_f1"].std(ddof=1)) if folds > 1 else 0.0,
            "cv_auc_mean": float(scores["test_auc"].mean()),
            "cv_auc_std": float(scores["test_auc"].std(ddof=1)) if folds > 1 else 0.0,
            "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            "train_accuracy_mean": float(scores["train_accuracy"].mean()),
            "fit_seconds_total": float(fit_seconds),
        })
    pd.DataFrame(comparison).to_csv("outputs/model_comparison.csv", index=False)

    best_name = max(comparison, key=lambda row: row["cv_auc_mean"])["model"]
    best = fitted[best_name]
    probabilities = best.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for threshold in np.arange(0.1, 0.71, 0.05):
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        threshold_rows.append({
            "threshold": round(float(threshold), 2), "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn), "precision": float(precision),
            "recall": float(recall), "f1": float(f1),
        })
    pd.DataFrame(threshold_rows).to_csv("outputs/threshold_table.csv", index=False)
    chosen = max(threshold_rows, key=lambda row: row["f1"])
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as handle:
        json.dump({"model": best_name, **chosen}, handle, indent=2)

    predictions = (probabilities >= chosen["threshold"]).astype(int)
    test_auc = float(roc_auc_score(y_test, probabilities))
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as handle:
        json.dump({
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
            "model": best_name, "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
            "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
            "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
            "test_roc_auc": test_auc, "threshold": chosen["threshold"],
            "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS.intersection(frame.columns)),
        }, handle, indent=2)

    scored = frame[["subscriber_id"]].copy() if "subscriber_id" in frame.columns else pd.DataFrame(index=frame.index)
    scored["churn_probability"] = best.predict_proba(X)[:, 1]
    scored["risk_band"] = pd.cut(
        scored["churn_probability"], bins=[-np.inf, 0.15, 0.30, np.inf],
        labels=["Low", "Medium", "High"]
    ).astype(str)
    scored.to_csv("outputs/churn_scores.csv", index=False)
    band_summary = scored.groupby("risk_band", observed=False)["churn_probability"].agg(["count", "mean"]).reset_index()
    band_summary.to_csv("outputs/churn_scores_summary.csv", index=False)

    print(f"Churn models trained from {len(frame)} rows. Best model: {best_name}; test ROC-AUC: {test_auc:.3f}")


if __name__ == "__main__":
    run_model_pipeline()
