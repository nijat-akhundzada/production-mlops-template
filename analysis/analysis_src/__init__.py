"""Small, notebook-friendly EDA helpers."""

from .bivariate import plot_categorical_vs_numeric, plot_numeric_vs_numeric
from .missing_values import analyze_missing_values
from .multivariate import plot_correlation_matrix
from .overview import inspect_dtypes, summary_statistics
from .univariate import plot_categorical_distribution, plot_numeric_distribution

__all__ = [
    "analyze_missing_values",
    "inspect_dtypes",
    "plot_categorical_distribution",
    "plot_categorical_vs_numeric",
    "plot_correlation_matrix",
    "plot_numeric_distribution",
    "plot_numeric_vs_numeric",
    "summary_statistics",
]
