import pandas as pd

from price_predictor.modeling import build_model, regression_metrics, split_features


def test_model_handles_numeric_categorical_and_missing_values() -> None:
    data = pd.DataFrame(
        {
            "Overall Qual": [4, 5, 6, 7, 8, 9],
            "Gr Liv Area": [900.0, 1100.0, None, 1500.0, 1800.0, 2200.0],
            "Garage Cars": [1, 1, 2, 2, 2, 3],
            "Total Bsmt SF": [700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0],
            "1st Flr SF": [800, 900, 1000, 1100, 1200, 1300],
            "Year Built": [1950, 1960, 1970, 1980, 1990, 2000],
            "Full Bath": [1, 1, 1, 2, 2, 2],
            "Neighborhood": ["A", "A", "B", "B", None, "C"],
            "House Style": ["1Story", "1Story", "2Story", "2Story", "1Story", "2Story"],
            "Exter Qual": ["TA", "TA", "TA", "Gd", "Gd", "Ex"],
            "price": [100_000.0, 120_000.0, 140_000.0, 170_000.0, 210_000.0, 260_000.0],
        }
    )
    features, target = split_features(data, "price")
    model = build_model(features)
    model.fit(features, target)

    metrics = regression_metrics(model, features, target)

    assert set(metrics) == {"mae", "mse", "r2"}
    assert all(isinstance(value, float) for value in metrics.values())
    assert model.predict(features.head(1))[0] > 1_000


def test_unknown_category_is_supported() -> None:
    data = pd.read_json("examples/house.json", typ="series").to_frame().T
    data["price"] = 200_000.0
    features, target = split_features(data, "price")
    model = build_model(features)
    model.fit(features, target)
    unseen = features.copy()
    unseen["Neighborhood"] = "NeverSeen"

    assert model.predict(unseen)[0] > 0
