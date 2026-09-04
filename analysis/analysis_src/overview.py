import pandas as pd


def inspect_dtypes(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dtype": data.dtypes.astype(str),
            "non_null": data.notna().sum(),
            "unique": data.nunique(dropna=True),
        }
    )


def summary_statistics(data: pd.DataFrame) -> pd.DataFrame:
    return data.describe(include="all").transpose()
