from pathlib import Path

import mlflow
import numpy as np

from ml_project.registry import alias_model_uri, promote_model, register_candidate, rollback_model
from ml_project.tracking import log_training_run
from ml_project.training import train


def test_mlflow_log_register_alias_load_promote_and_rollback(settings, tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    settings = settings.model_copy(
        update={"tracking": settings.tracking.model_copy(update={"uri": tracking_uri})}
    )
    mlflow.set_tracking_uri(tracking_uri)
    trained = train(settings)
    run_id = log_training_run(trained, settings)

    version = register_candidate(run_id, settings.registry.model_name, qualified=True)
    loaded = mlflow.sklearn.load_model(alias_model_uri(settings.registry.model_name, "candidate"))
    np.testing.assert_allclose(
        trained.model.predict(trained.splits.x_test), loaded.predict(trained.splits.x_test)
    )

    assert promote_model(settings.registry.model_name, version) is None
    rollback_model(settings.registry.model_name, version)
    champion = mlflow.MlflowClient().get_model_version_by_alias(
        settings.registry.model_name, "champion"
    )
    assert str(champion.version) == version
