"""
Feature engineering — builds a preprocessing pipeline for numerical features.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def build_preprocessor() -> Pipeline:
    """Return a preprocessing pipeline: impute missing values, then scale.

    Returns:
        sklearn.pipeline.Pipeline
    """
    preprocessor = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    return preprocessor
