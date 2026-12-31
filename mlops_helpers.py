"""Provided utilities for Assignment 1. Do not modify for the assignment.

The helper constructs an UNFITTED pipeline. Calling pipeline.fit(X_train, y_train)
fits imputation and encoding on training rows only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    estimator: RegressorMixin,
) -> Pipeline:
    """Return an unfitted pipeline; inputs must be filing-time columns only.

    Categorical values (including ZIP codes) are cast to strings before calling
    this helper; missing values must be numpy.nan, not string 'nan' or None.
    Unknown categories are ignored at prediction time.
    """
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    if not numeric_features and not categorical_features:
        raise ValueError("Provide at least one feature")
    if len(set(numeric_features + categorical_features)) != len(numeric_features + categorical_features):
        raise ValueError("Each feature must appear in exactly one list")
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unspecified", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def configure_local_mlflow(root: str | Path = ".") -> str:
    """Configure one local SQLite store for both tracking and registry.

    Call this from BOTH train.py and register_model.py, from the repo root.
    The DB and artifacts stay local and must not be committed.
    """
    import mlflow
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    uri = (root / "mlflow.db").as_uri().replace("file://", "sqlite:///")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return uri


def log_fitted_pipeline(pipeline: Pipeline, *, artifact_path: str = "model") -> None:
    """Log a fitted scikit-learn pipeline using cloudpickle serialization.

    Only load models you or the course generated; pickle is unsafe for
    untrusted artifacts. MLflow's logged artifact can be registered by run URI.
    """
    import mlflow.sklearn
    mlflow.sklearn.log_model(pipeline, artifact_path=artifact_path, serialization_format="cloudpickle")
