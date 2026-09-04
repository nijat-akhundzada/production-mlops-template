import pandas as pd


def analyze_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {"missing_count": data.isna().sum(), "missing_fraction": data.isna().mean()}
    )
    return result[result.missing_count > 0].sort_values("missing_fraction", ascending=False)
