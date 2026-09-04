import pandas as pd
import pytest

from ml_project.config import Settings
from ml_project.schema import FeatureSchema, FeatureSchemaError


def test_example_configuration_loads() -> None:
    settings = Settings.from_yaml("configs/examples/ames.yaml")
    assert settings.target.transform == "log1p"
    assert settings.schema_config.numerical[0] == "Overall Qual"


def test_schema_validates_order_dtype_nullability_and_bounds(settings: Settings) -> None:
    schema = FeatureSchema.from_config(settings.schema_config)
    selected = schema.validate(pd.DataFrame({"category": ["a"], "number": [1]}))
    assert list(selected) == ["number", "category"]
    with pytest.raises(FeatureSchemaError, match="must be numeric"):
        schema.validate(pd.DataFrame({"number": ["x"], "category": ["a"]}))
    with pytest.raises(FeatureSchemaError, match="not nullable"):
        schema.validate(pd.DataFrame({"number": [None], "category": ["a"]}))
