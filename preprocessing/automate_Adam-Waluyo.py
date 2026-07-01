# -*- coding: utf-8 -*-
"""Automated preprocessing for MSML final project.

Dataset: Customer Churn dataset created as data primer for experimentation.
Output: preprocessed train/test CSV files ready for machine learning training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"


def load_data(raw_path: str | Path) -> pd.DataFrame:
    """Load raw CSV dataset."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    return pd.read_csv(raw_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw dataset: remove duplicates, normalize labels, and drop invalid target rows."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    # Normalize text columns.
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned[col] = cleaned[col].replace({"nan": None, "": None})

    # Ensure target is valid.
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin(["Yes", "No"])].copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    return cleaned


def build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str]]:
    """Create preprocessing transformer for numeric and categorical features."""
    feature_df = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")

    numeric_features = feature_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = feature_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def preprocess_data(
    raw_path: str | Path,
    output_dir: str | Path,
    test_size: float = 0.2,
) -> dict:
    """Run complete preprocessing pipeline and save processed train/test data."""
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_data(raw_path)
    df_clean = clean_data(df_raw)

    X = df_clean.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    y = df_clean[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor, numeric_features, categorical_features = build_preprocessor(df_clean)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    train_df[TARGET_COLUMN] = y_train.reset_index(drop=True)

    test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    test_df[TARGET_COLUMN] = y_test.reset_index(drop=True)

    train_path = output_dir / "train_preprocessed.csv"
    test_path = output_dir / "test_preprocessed.csv"
    full_path = output_dir / "customer_churn_preprocessed.csv"
    preprocessor_path = output_dir / "preprocessor.joblib"
    metadata_path = output_dir / "preprocessing_metadata.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    pd.concat([train_df, test_df], ignore_index=True).to_csv(full_path, index=False)
    joblib.dump(preprocessor, preprocessor_path)

    metadata = {
        "raw_path": str(raw_path),
        "n_raw_rows": int(len(df_raw)),
        "n_clean_rows": int(len(df_clean)),
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "target_column": TARGET_COLUMN,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "output_files": {
            "train": str(train_path),
            "test": str(test_path),
            "full": str(full_path),
            "preprocessor": str(preprocessor_path),
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "namadataset_raw" / "customer_churn_raw.csv"
    OUTPUT_DIR = Path(__file__).resolve().parent / "namadataset_preprocessing"

    result = preprocess_data(RAW_DATA_PATH, OUTPUT_DIR)
    print("Preprocessing completed successfully.")
    print(json.dumps(result, indent=2))
