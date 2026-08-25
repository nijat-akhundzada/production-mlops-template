from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from price_predictor.data import load_dataset, validate_dataset


def test_load_dataset_from_zip(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"feature": [1, 2], "target": [3, 4]}).to_csv(csv_path, index=False)
    zip_path = tmp_path / "sample.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.write(csv_path, arcname="sample.csv")

    loaded = load_dataset(zip_path)

    assert loaded.to_dict(orient="list") == {"feature": [1, 2], "target": [3, 4]}


def test_validate_dataset_rejects_missing_target() -> None:
    with pytest.raises(ValueError, match="Target column not found"):
        validate_dataset(pd.DataFrame({"feature": [1]}), "target")
