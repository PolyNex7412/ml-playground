import pandas as pd
import numpy as np
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer,
    fetch_california_housing, load_diabetes,
)

SAMPLE_DATASETS = {
    "🌸 Iris（分類・3クラス）": "iris",
    "🍷 Wine（分類・3クラス）": "wine",
    "🔬 Breast Cancer（分類・2クラス）": "breast_cancer",
    "🏠 California Housing（回帰）": "california_housing",
    "💉 Diabetes（回帰）": "diabetes",
}


def load_sample(key: str):
    """Returns (X, y, task_type, target_names)"""
    if key == "iris":
        d = load_iris()
        task, names = "classification", list(d.target_names)
    elif key == "wine":
        d = load_wine()
        task, names = "classification", list(d.target_names)
    elif key == "breast_cancer":
        d = load_breast_cancer()
        task, names = "classification", list(d.target_names)
    elif key == "california_housing":
        d = fetch_california_housing()
        task, names = "regression", None
    elif key == "diabetes":
        d = load_diabetes()
        task, names = "regression", None
    else:
        raise ValueError(f"Unknown dataset key: {key}")

    X = pd.DataFrame(d.data, columns=d.feature_names)
    y = pd.Series(d.target, name="target")
    return X, y, task, names


def load_csv(file):
    """Returns (df, columns)"""
    df = pd.read_csv(file)
    return df, list(df.columns)
