"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Configuration shared by the CLI and pipeline steps."""

    data_path: Path = Path("data/archive.zip")
    target_column: str = "SalePrice"
    test_size: float = 0.2
    random_seed: int = 42
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "price-predictor-sample"
    mlflow_model_name: str = "ames-house-price-regressor"
    minimum_r2: float = 0.6

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables with local defaults."""
        return cls(
            data_path=Path(os.getenv("DATA_PATH", "data/archive.zip")),
            target_column=os.getenv("TARGET_COLUMN", "SalePrice"),
            test_size=float(os.getenv("TEST_SIZE", "0.2")),
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            mlflow_experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "price-predictor-sample"),
            mlflow_model_name=os.getenv("MLFLOW_MODEL_NAME", "ames-house-price-regressor"),
            minimum_r2=float(os.getenv("MINIMUM_R2", "0.6")),
        )
