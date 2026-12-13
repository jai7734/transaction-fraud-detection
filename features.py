from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLUMNS = ["Time", *PCA_FEATURES, "Amount"]


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the same deterministic transformations during training and serving."""
    missing = [column for column in RAW_FEATURE_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    features = raw.loc[:, RAW_FEATURE_COLUMNS].copy()
    for column in RAW_FEATURE_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    # Amount is heavily right-skewed. Keep the original amount and add a
    # compressed representation; tree models do not require standardization.
    features["Amount_log1p"] = np.log1p(features["Amount"].clip(lower=0))

    # Time remains the original elapsed-seconds feature; it is not a wall-clock timestamp.

    return features.replace([np.inf, -np.inf], np.nan)


def fit_feature_schema(features: pd.DataFrame) -> dict[str, Any]:
    return {"feature_columns": list(features.columns), "raw_input_columns": RAW_FEATURE_COLUMNS}


def apply_feature_schema(features: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    columns = schema["feature_columns"]
    result = features.reindex(columns=columns)
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.replace([np.inf, -np.inf], np.nan)
