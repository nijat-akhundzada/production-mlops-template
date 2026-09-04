from pathlib import Path

import pandas as pd
import pytest

from ml_project.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "number": list(range(20)),
            "category": ["a", "b"] * 10,
            "target": [float(value * 3 + 2) for value in range(20)],
        }
    ).to_csv(path, index=False)
    return Settings.model_validate(
        {
            "project": {"name": "test", "version": "1"},
            "data": {"source": {"type": "local", "path": path}},
            "schema": {"version": "1", "numerical": ["number"], "categorical": ["category"]},
            "target": {"column": "target", "transform": "none"},
            "split": {"validation_size": 0.2, "test_size": 0.2, "random_seed": 1},
            "model": {"type": "linear_regression", "params": {}},
            "evaluation": {"metrics": ["mae", "rmse", "r2"], "primary_metric": "rmse"},
            "quality_gates": {"r2_min": 0.5, "mae_max": 10, "rmse_max": 10},
            "tracking": {"uri": "file:///tmp/mlruns-test", "experiment_name": "test"},
            "registry": {"model_name": "test-model"},
        }
    )
