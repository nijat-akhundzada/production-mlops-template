import pandas as pd
import seaborn as sns


def plot_correlation_matrix(data: pd.DataFrame):
    return sns.heatmap(data.select_dtypes(include="number").corr(), cmap="coolwarm", center=0)
