import pandas as pd
import seaborn as sns


def plot_numeric_vs_numeric(data: pd.DataFrame, x: str, y: str):
    return sns.scatterplot(data=data, x=x, y=y)


def plot_categorical_vs_numeric(data: pd.DataFrame, category: str, target: str):
    axis = sns.boxplot(data=data, x=category, y=target)
    axis.tick_params(axis="x", rotation=45)
    return axis
