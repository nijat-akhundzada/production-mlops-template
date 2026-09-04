import pickle

import numpy as np

from ml_project.training import train


def test_training_baseline_and_serialization_consistency(settings) -> None:
    result = train(settings)
    before = result.model.predict(result.splits.x_test)
    after = pickle.loads(pickle.dumps(result.model)).predict(result.splits.x_test)
    np.testing.assert_allclose(before, after)
    assert set(result.validation_metrics) == {"mae", "rmse", "r2"}
    assert set(result.baseline_metrics) == {"mae", "rmse", "r2"}
    assert result.gates.passed
