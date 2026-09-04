import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_numeric_distribution(data: pd.DataFrame, column: str):
    axis = sns.histplot(data=data, x=column, kde=True)
    axis.set_title(f"Distribution of {column}")
    return axis


def plot_categorical_distribution(data: pd.DataFrame, column: str):
    axis = sns.countplot(data=data, x=column, order=data[column].value_counts().index)
    axis.tick_params(axis="x", rotation=45)
    axis.set_title(f"Distribution of {column}")
    plt.tight_layout()
    return axis
