"""
Model training — trains multiple regression models and returns the best one.
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

from src.features.feature_engineering import build_preprocessor
from src.models.evaluate_model import evaluate_model
from src.utils.config import RANDOM_STATE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_models() -> dict:
    """Return a dictionary of all models to train."""
    return {
        "Linear Regression":       LinearRegression(),
        "Ridge Regression":        Ridge(),
        "Decision Tree":           DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest":           RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting":       GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "XGBoost":                 XGBRegressor(n_estimators=100, random_state=RANDOM_STATE, verbosity=0),
    }


def train_all_models(X_train, X_test, y_train, y_test) -> tuple:
    """Train all models and return the best pipeline and all metrics.

    Returns:
        best_pipeline  : fitted sklearn Pipeline (preprocessor + best model)
        best_name      : name of the best model
        all_metrics    : dict of {model_name: metrics_dict}
    """
    preprocessor = build_preprocessor()
    models       = get_models()
    all_metrics  = {}
    best_rmse    = float("inf")
    best_pipeline = None
    best_name     = None

    for name, model in models.items():
        logger.info(f"Training: {name}")

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model",        model),
        ])
        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_test, y_test)
        all_metrics[name] = metrics

        logger.info(
            f"{name} → RMSE: {metrics['RMSE']:.4f} | "
            f"MAE: {metrics['MAE']:.4f} | R²: {metrics['R2']:.4f}"
        )

        if metrics["RMSE"] < best_rmse:
            best_rmse     = metrics["RMSE"]
            best_pipeline = pipeline
            best_name     = name

    logger.info(f"\n✅ Best Model: {best_name} (RMSE: {best_rmse:.4f})")
    return best_pipeline, best_name, all_metrics
