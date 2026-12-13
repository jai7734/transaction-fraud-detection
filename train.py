from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from features import (
    RAW_FEATURE_COLUMNS,
    TARGET,
    apply_feature_schema,
    engineer_features,
    fit_feature_schema,
)


def load_dataset(data_file: Path) -> pd.DataFrame:
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {data_file}")
    data = pd.read_csv(data_file)
    required = set(RAW_FEATURE_COLUMNS + [TARGET])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data.loc[:, RAW_FEATURE_COLUMNS + [TARGET]].copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    if data[TARGET].isna().any() or not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only binary labels 0 and 1, with no missing values.")
    data[TARGET] = data[TARGET].astype("int8")
    return data


def temporal_split(data: pd.DataFrame, train_ratio: float = 0.70, valid_ratio: float = 0.15):
    """Split by elapsed transaction time; later rows remain unseen until evaluation."""
    ordered = data.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_ratio)
    valid_end = int(n_rows * (train_ratio + valid_ratio))
    train, valid, test = (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:valid_end].copy(),
        ordered.iloc[valid_end:].copy(),
    )

    for name, part in (("train", train), ("validation", valid), ("test", test)):
        if part[TARGET].nunique() < 2:
            raise ValueError(
                f"The {name} time split contains only one target class. "
                "Review the split boundaries before training."
            )
    return train, valid, test


def choose_threshold(y_true, probabilities, max_fpr: float) -> float:
    """Maximize validation recall under a hard false-positive-rate constraint."""
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    eligible = np.flatnonzero(fpr <= max_fpr)
    if eligible.size == 0:
        return 1.0
    best = eligible[np.argmax(tpr[eligible])]
    return float(min(thresholds[best], 1.0))


def calculate_metrics(y_true, probabilities, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(probabilities, dtype=float)
    predictions = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "average_precision_pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a temporal LightGBM fraud classifier.")
    parser.add_argument("--data-file", default="data/creditcard.csv")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--max-fpr", type=float, default=0.01)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    args = parser.parse_args()

    if not 0 < args.max_fpr < 1:
        parser.error("--max-fpr must be between 0 and 1.")

    data_file = Path(args.data_file)
    artifact_dir, report_dir = Path(args.artifact_dir), Path(args.report_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_file} ...")
    data = load_dataset(data_file)
    train_df, valid_df, test_df = temporal_split(data)

    y_train = train_df[TARGET]
    y_valid = valid_df[TARGET]
    y_test = test_df[TARGET]
    print(f"Rows: train={len(train_df):,}, validation={len(valid_df):,}, test={len(test_df):,}")
    print(
        "Fraud counts: "
        f"train={int(y_train.sum()):,}, validation={int(y_valid.sum()):,}, test={int(y_test.sum()):,}"
    )

    x_train_raw = engineer_features(train_df)
    x_valid_raw = engineer_features(valid_df)
    x_test_raw = engineer_features(test_df)
    schema = fit_feature_schema(x_train_raw)
    x_train = apply_feature_schema(x_train_raw, schema)
    x_valid = apply_feature_schema(x_valid_raw, schema)
    x_test = apply_feature_schema(x_test_raw, schema)

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    model = LGBMClassifier(
        objective="binary",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.90,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    print("Training LightGBM ...")
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(args.early_stopping_rounds, verbose=True),
            lgb.log_evaluation(100),
        ],
    )

    valid_prob = model.predict_proba(x_valid)[:, 1]
    threshold = choose_threshold(y_valid, valid_prob, args.max_fpr)
    test_prob = model.predict_proba(x_test)[:, 1]

    report = {
        "dataset": "ULB Credit Card Fraud Detection (Zenodo record 7395559)",
        "target": TARGET,
        "split_strategy": "chronological by Time; 70% train / 15% validation / 15% test",
        "threshold_selection": {
            "constraint": f"maximize recall subject to validation FPR <= {args.max_fpr}",
            "validation_metrics": calculate_metrics(y_valid, valid_prob, threshold),
        },
        "test_metrics_at_validation_selected_threshold": calculate_metrics(y_test, test_prob, threshold),
        "test_metrics_at_default_threshold_0_5": calculate_metrics(y_test, test_prob, 0.5),
        "rows": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        "fraud_counts": {
            "train": int(y_train.sum()),
            "validation": int(y_valid.sum()),
            "test": int(y_test.sum()),
        },
        "fraud_rates": {
            "train": float(y_train.mean()),
            "validation": float(y_valid.mean()),
            "test": float(y_test.mean()),
        },
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(model.best_iteration_ or args.n_estimators),
    }

    bundle = {
        "model": model,
        "schema": schema,
        "threshold": threshold,
        "metadata": {
            "model_name": "LightGBM ULB credit-card fraud classifier",
            "dataset": "ULB Credit Card Fraud Detection",
            "target": TARGET,
            "raw_input_columns": RAW_FEATURE_COLUMNS,
            "max_fpr": args.max_fpr,
            "random_state": 42,
        },
    }
    model_path = artifact_dir / "fraud_model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    precision, recall, _ = precision_recall_curve(y_test, test_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Test Precision-Recall Curve (AP={report['test_metrics_at_validation_selected_threshold']['average_precision_pr_auc']:.4f})")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(report_dir / "precision_recall_curve.png", dpi=160)
    plt.close()

    importance = pd.Series(model.feature_importances_, index=schema["feature_columns"])
    importance.nlargest(20).sort_values().plot(kind="barh", figsize=(8, 7))
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(report_dir / "feature_importance.png", dpi=160)
    plt.close()

    print("\nTEST METRICS (threshold selected on validation only)")
    print(json.dumps(report["test_metrics_at_validation_selected_threshold"], indent=2))
    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {report_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
