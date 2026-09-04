import pandas as pd
import pytest

from ml_project.modeling import evaluate_gates, improves_on, validate_target


def test_invalid_log_target_rejected() -> None:
    with pytest.raises(ValueError, match="greater than -1"):
        validate_target(pd.Series([1, -1]), "log1p")


def test_multiple_quality_gates_and_incumbent_policy(settings) -> None:
    assert evaluate_gates({"r2": 0.8, "mae": 2, "rmse": 3}, settings.quality_gates).passed
    assert not evaluate_gates({"r2": 0.1, "mae": 20, "rmse": 30}, settings.quality_gates).passed
    assert improves_on({"rmse": 4}, {"rmse": 5}, "rmse", 0.5)
