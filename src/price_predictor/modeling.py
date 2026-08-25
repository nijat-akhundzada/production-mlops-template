"""Framework-independent model training and evaluation functions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from price_predictor.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, select_features


def split_features(data: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target and discard rows without a target."""
    usable = data.dropna(subset=[target_column]).copy()
    return select_features(usable), usable[target_column]


def build_model(
    features: pd.DataFrame,
    estimator_factory: Callable[[], RegressorMixin] = LinearRegression,
) -> TransformedTargetRegressor:
    """Build a raw-feature pipeline with a log target and original-scale predictions."""
    select_features(features)
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), list(NUMERIC_FEATURES)),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    feature_pipeline = Pipeline(
        [("preprocessor", preprocessor), ("regressor", estimator_factory())]
    )
    return TransformedTargetRegressor(
        regressor=feature_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=True,
    )


def regression_metrics(
    model: TransformedTargetRegressor, features: pd.DataFrame, target: pd.Series
) -> dict[str, float]:
    """Return metrics in original dollar units (except dimensionless R-squared)."""
    predictions = model.predict(select_features(features))
    return {
        "mae": float(mean_absolute_error(target, predictions)),
        "mse": float(mean_squared_error(target, predictions)),
        "r2": float(r2_score(target, predictions)),
    }


def model_parameters(model: TransformedTargetRegressor) -> dict[str, Any]:
    """Return stable, useful parameters for experiment tracking."""
    regressor = model.regressor_.named_steps["regressor"]
    return {
        "model_type": type(regressor).__name__,
        "target_transform": "log1p/expm1",
        **{
            key: value
            for key, value in regressor.get_params().items()
            if isinstance(value, str | int | float | bool | type(None))
        },
    }
