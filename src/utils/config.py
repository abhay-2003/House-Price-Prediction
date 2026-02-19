"""
Configuration constants for the California House Price Prediction project.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR   = os.path.join(BASE_DIR, "logs")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH       = os.path.join(MODELS_DIR, "best_model.pkl")
METRICS_PATH     = os.path.join(ARTIFACTS_DIR, "model_metrics.json")

# ── Model Training ─────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.2

# ── Feature Names ──────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "MedInc",      # Median income in block group
    "HouseAge",    # Median house age in block group
    "AveRooms",    # Average number of rooms per household
    "AveBedrms",   # Average number of bedrooms per household
    "Population",  # Block group population
    "AveOccup",    # Average number of household members
    "Latitude",    # Block group latitude
    "Longitude",   # Block group longitude
]

TARGET_NAME = "MedHouseVal"  # Median house value (in $100,000s)
