import pandas as pd
import pytest

from price_predictor.schema import FEATURES, FeatureSchemaError, select_features


def test_feature_order_is_canonical() -> None:
    row = {feature: index for index, feature in enumerate(reversed(FEATURES))}
    selected = select_features(pd.DataFrame([row]))

    assert tuple(selected.columns) == FEATURES


def test_missing_feature_has_clear_error() -> None:
    with pytest.raises(FeatureSchemaError, match="Missing required features"):
        select_features(pd.DataFrame({"Overall Qual": [7]}))
