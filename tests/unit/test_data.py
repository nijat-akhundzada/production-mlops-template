from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from ml_project.data import LocalDataSource, dataset_content_sha256


def test_csv_and_zip_have_same_content_hash(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": [1, 2]})
    csv = tmp_path / "data.csv"
    frame.to_csv(csv, index=False)
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.write(csv, "different-name.csv")
    assert dataset_content_sha256(LocalDataSource(csv).load()) == dataset_content_sha256(
        LocalDataSource(archive).load()
    )


@pytest.mark.parametrize("members", [[], ["one.csv", "two.csv"]])
def test_zip_requires_exactly_one_csv(tmp_path: Path, members: list[str]) -> None:
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as zipped:
        for member in members:
            zipped.writestr(member, "x\n1\n")
    with pytest.raises(ValueError, match="exactly one CSV"):
        LocalDataSource(archive).load()


def test_corrupt_zip_is_clear(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    archive.write_text("bad")
    with pytest.raises(ValueError, match="Invalid ZIP"):
        LocalDataSource(archive).load()
