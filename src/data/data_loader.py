"""
Data loading module — fetches and splits the California Housing dataset.
"""

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from src.utils.config import FEATURE_NAMES, TARGET_NAME, TEST_SIZE, RANDOM_STATE


def load_data() -> pd.DataFrame:
    """Load the California Housing dataset and return as a DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.columns = FEATURE_NAMES + [TARGET_NAME]
    return df


def get_train_test_split(df: pd.DataFrame):
    """Split the dataset into training and testing sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test
