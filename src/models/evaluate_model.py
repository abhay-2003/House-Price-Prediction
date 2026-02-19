"""
Model evaluation — computes regression metrics (MAE, RMSE, R²).
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(pipeline, X_test, y_test) -> dict:
    """Evaluate a fitted pipeline and return performance metrics.

    Args:
        pipeline : fitted sklearn Pipeline
        X_test   : test features
        y_test   : test target

    Returns:
        dict with MAE, RMSE, R2
    """
    y_pred = pipeline.predict(X_test)

    return {
        "MAE":  round(float(mean_absolute_error(y_test, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "R2":   round(float(r2_score(y_test, y_pred)), 4),
    }
