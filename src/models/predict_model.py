"""
Prediction module — loads the saved model and returns a price prediction.
"""

import joblib
import numpy as np
import pandas as pd

from src.utils.config import MODEL_PATH, FEATURE_NAMES


def load_model():
    """Load the trained pipeline from disk."""
    return joblib.load(MODEL_PATH)


def predict(feature_values: list) -> float:
    """Predict the house price for a single input.

    Args:
        feature_values : list of 8 floats matching FEATURE_NAMES order

    Returns:
        Predicted median house value in USD (already multiplied by 100,000)
    """
    model   = load_model()
    input_df = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
    prediction = model.predict(input_df)[0]

    # Dataset target is in units of $100,000
    return round(float(prediction) * 100_000, 2)
