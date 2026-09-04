"""Optional ZenML adapter. Core training remains importable without ZenML."""

from ml_project.config import Settings
from ml_project.training import train


def run_zenml_pipeline(settings: Settings):
    try:
        from zenml import pipeline, step
    except ImportError as error:
        raise RuntimeError("Install the orchestration extra to use ZenML") from error

    @step
    def train_step():
        return train(settings)

    @pipeline(name="tabular_regression_training")
    def training_pipeline():
        train_step()

    return training_pipeline()
